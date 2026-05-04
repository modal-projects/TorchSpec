# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import hashlib
import logging as _logging
import multiprocessing as mp
import os

import torch
from tqdm import tqdm

from torchspec.data.parse import create_parser, has_thinking_content
from torchspec.data.preprocessing import _normalize_conversation, preprocess_conversations
from torchspec.data.template import TEMPLATE_REGISTRY
from torchspec.data.utils import (
    estimate_row_count,
    extract_media_urls,
    flatten_multimodal_content,
    load_hf_dataset,
)
from torchspec.utils.logging import logger
from torchspec.utils.processing import load_tokenizer

_logging.getLogger("transformers_modules").setLevel(_logging.ERROR)

_worker_state = {}


def _init_tokenize_worker(
    tokenizer_path,
    trust_remote_code,
    chat_template_name,
    last_turn_loss_only=False,
    min_loss_tokens=0,
    vlm_geometry=None,
):
    """Initializer for each worker process — loads tokenizer once.

    For VLM training, we additionally load the model's `AutoProcessor` so the
    worker can run text+image preprocessing — this expands the literal
    `<|image_pad|>` placeholder into `grid_t * grid_h * grid_w` tokens (matching
    what sglang produces internally) and emits `image_grid_thw` so the trainer
    can build 3D mrope position_ids without re-reading PIL.
    """
    _logging.getLogger("transformers_modules").setLevel(_logging.ERROR)
    _worker_state["tokenizer"] = load_tokenizer(tokenizer_path, trust_remote_code=trust_remote_code)
    _worker_state["template"] = TEMPLATE_REGISTRY.get(chat_template_name)
    _worker_state["preprocess"] = preprocess_conversations
    _worker_state["last_turn_loss_only"] = last_turn_loss_only
    _worker_state["min_loss_tokens"] = min_loss_tokens
    _worker_state["vlm_geometry"] = vlm_geometry
    _worker_state["tokenizer_path"] = tokenizer_path
    _worker_state["trust_remote_code"] = trust_remote_code
    # Lazily loaded — only constructed when the first VLM sample arrives so
    # text-only workers stay slim. None until first use.
    _worker_state["processor"] = None
    _worker_state["parser"] = None


def _resolve_last_turn_loss_only(messages):
    ltlo = _worker_state.get("last_turn_loss_only", False)
    if ltlo == "auto":
        return has_thinking_content(messages)
    return bool(ltlo)


def _tokenize_vlm_single(messages, image_paths, max_length, train_with_decode):
    """Tokenize a VLM sample for the disaggregated TorchSpec path.

    The cached row holds **literal-placeholder** input_ids (one
    `<|image_pad|>` per image) — sglang's qwen_vl multimodal processor
    expects this and does its own expansion internally before the target
    forward (after which mooncake stores the EXPANDED input_ids and aux
    hidden states). On the trainer side we read those expanded input_ids
    from mooncake and pair them with a packed_loss_mask we pre-computed
    against the EXPANDED text, so the two align bit-for-bit.

    Steps:
        1. Render the conversation (literal `<|vision_start|><|image_pad|><|vision_end|>` per image).
        2. For each PIL image read header dims → smart_resize → image_grid_thw.
        3. Build a *virtual* expanded text by inflating each `<|image_pad|>`
           to `(T*H*W) // spatial_merge_size**2` placeholder tokens —
           matches transformers/models/qwen3_vl/processing_qwen3_vl.py:186-194
           AND sglang's mm processor. Compute packed_loss_mask over THIS
           expanded form via the same offset-mapping regex SpecForge uses
           (specforge/data/preprocessing.py:62-115).
        4. But STORE the literal-placeholder `input_ids` on the cache row
           so the controller passes them verbatim to sglang.
    """
    import re

    from PIL import Image

    from torchspec.data.utils import pack_loss_mask, serialize_packed_loss_mask
    from torchspec.utils.mrope import image_grid_thw_from_pil_size

    template = _worker_state["template"]
    tokenizer = _worker_state["tokenizer"]
    geometry = _worker_state["vlm_geometry"]

    parser = _worker_state.get("parser")
    if parser is None:
        from torchspec.data.parse import create_parser

        parser = create_parser(tokenizer, template)
        _worker_state["parser"] = parser

    formatted = parser.format(
        messages, add_generation_prompt=train_with_decode, expand_media_tokens=False
    )
    if not formatted:
        return None

    # Compute per-image grid_thw from PIL header (Image.open is lazy: header
    # only, no decode). Skip None entries — extract_media_urls fills None for
    # missing image-url shapes.
    grid_thw_list = []
    for path in image_paths:
        if path is None:
            continue
        with Image.open(path) as im:
            w, h = im.size
        grid_thw_list.append(
            list(
                image_grid_thw_from_pil_size(
                    h,
                    w,
                    patch_size=geometry["patch_size"],
                    spatial_merge_size=geometry["spatial_merge_size"],
                    min_pixels=geometry["min_pixels"],
                    max_pixels=geometry["max_pixels"],
                )
            )
        )
    if not grid_thw_list:
        # Sample claims to be VLM (image_paths non-empty) but all entries are
        # None — fall back to text-only tokenization.
        return None

    # ── Tokenize the LITERAL form (single image_pad per image). This is what
    # sglang receives — sglang's qwen_vl processor will expand internally.
    literal_encoding = tokenizer(
        formatted,
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
        return_offsets_mapping=False,
        add_special_tokens=False,
    )
    literal_input_ids = literal_encoding["input_ids"][0]

    # ── Build the EXPANDED text and its loss_mask. We never store this
    # input_ids tensor — only its packed_loss_mask, which mooncake-side
    # input_ids (post-sglang-expansion) will pair with at training time.
    spatial_merge_size = int(geometry["spatial_merge_size"])
    merge_length = spatial_merge_size * spatial_merge_size  # temp_merge=1 for images
    expanded_parts = []
    last = 0
    grid_iter = iter(grid_thw_list)
    image_pad_token = "<|image_pad|>"
    for m in re.finditer(re.escape(image_pad_token), formatted):
        try:
            t, h, w = next(grid_iter)
        except StopIteration:
            # More image_pad tokens in the prompt than images — sample malformed.
            return None
        num_tokens = (t * h * w) // merge_length
        expanded_parts.append(formatted[last : m.start()])
        expanded_parts.append(image_pad_token * num_tokens)
        last = m.end()
    expanded_parts.append(formatted[last:])
    expanded_text = "".join(expanded_parts)

    expanded_encoding = tokenizer(
        expanded_text,
        # Don't truncate the expanded form to max_length — it's the runtime
        # length that sglang will produce, and we need it to match exactly.
        return_tensors="pt",
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    expanded_input_ids = expanded_encoding["input_ids"][0]
    offsets = expanded_encoding["offset_mapping"][0]

    user_sep = template.end_of_turn_token + template.user_header
    asst_sep = template.end_of_turn_token + template.assistant_header
    pattern = re.escape(asst_sep) + r"(.*?)(?=" + re.escape(user_sep) + "|$)"

    expanded_loss_mask = torch.zeros(len(expanded_input_ids), dtype=torch.long)
    for match in re.finditer(pattern, expanded_text, re.DOTALL):
        s, e = match.start(1), match.end(1)
        for idx, (ts, te) in enumerate(offsets.tolist()):
            if te <= s:
                continue
            if ts > e:
                continue
            expanded_loss_mask[idx] = 1

    if expanded_loss_mask.sum() < max(1, _worker_state.get("min_loss_tokens", 0)):
        return None

    packed = pack_loss_mask(expanded_loss_mask)
    packed_str = serialize_packed_loss_mask(packed)

    return {
        "input_ids": literal_input_ids.tolist(),
        "packed_loss_mask": packed_str,
        "formatted_prompt": formatted,
        "image_grid_thw": grid_thw_list,
    }


def _tokenize_single(args):
    """Worker function — tokenize one sample.

    For VLM samples (image paths present + chat template has an
    image_placeholder + worker init received vlm_geometry), routes through
    the Qwen multimodal processor so input_ids is pre-expanded to match
    what sglang produces internally and image_grid_thw is captured.
    """
    if len(args) == 4:
        messages, max_length, train_with_decode, image_paths = args
    else:
        messages, max_length, train_with_decode = args
        image_paths = None

    template = _worker_state["template"]
    vlm_geometry = _worker_state.get("vlm_geometry")
    if (
        image_paths
        and vlm_geometry is not None
        and getattr(template, "image_placeholder", None)
    ):
        return _tokenize_vlm_single(messages, image_paths, max_length, train_with_decode)

    processed = _worker_state["preprocess"](
        _worker_state["tokenizer"],
        [messages],
        _worker_state["template"],
        max_length=max_length,
        is_preformatted=False,
        include_attention_mask=False,
        use_packed_loss_mask=True,
        add_generation_prompt=train_with_decode,
        return_formatted_text=True,
        last_turn_loss_only=_resolve_last_turn_loss_only(messages),
        min_loss_tokens=_worker_state.get("min_loss_tokens", 0),
    )
    if not processed["input_ids"]:
        return None
    # Return plain lists instead of tensors to avoid shared memory mmap
    # exhaustion when transferring results across process boundaries.
    input_ids = processed["input_ids"][0]
    return {
        "input_ids": input_ids.tolist() if hasattr(input_ids, "tolist") else input_ids,
        "packed_loss_mask": processed["packed_loss_mask"][0],
        "formatted_prompt": processed["formatted_text"][0],
    }


def _init_format_worker(
    tokenizer_path,
    trust_remote_code,
    chat_template_name,
    last_turn_loss_only=False,
    vlm_geometry=None,
):
    _logging.getLogger("transformers_modules").setLevel(_logging.ERROR)
    tokenizer = load_tokenizer(tokenizer_path, trust_remote_code=trust_remote_code)
    _worker_state["template"] = TEMPLATE_REGISTRY.get(chat_template_name)
    _worker_state["parser"] = create_parser(tokenizer, _worker_state["template"])
    _worker_state["last_turn_loss_only"] = last_turn_loss_only
    # VLM geometry — populated when the chat template carries an
    # image_placeholder AND the dataset config supplies pixel bounds. None
    # otherwise; the format worker then skips PIL inspection entirely so
    # text-only runs remain bit-identical.
    _worker_state["vlm_geometry"] = vlm_geometry


def _compute_image_grid_thw_list(image_paths, vlm_geometry):
    """Return list[(T, H, W)] for the given image paths, or None if no VLM.

    Pure PIL header read + Qwen smart_resize. We import PIL lazily so that
    text-only training paths never need Pillow installed.
    """
    if not image_paths or vlm_geometry is None:
        return None
    from PIL import Image  # local import: only VLM workers pay the cost

    from torchspec.utils.mrope import image_grid_thw_from_pil_size

    result = []
    for path in image_paths:
        if path is None:
            continue
        # Image.open is lazy — it reads the header only; no decode happens.
        with Image.open(path) as im:
            w, h = im.size  # PIL convention: (width, height)
        thw = image_grid_thw_from_pil_size(
            h,
            w,
            patch_size=vlm_geometry["patch_size"],
            spatial_merge_size=vlm_geometry["spatial_merge_size"],
            min_pixels=vlm_geometry["min_pixels"],
            max_pixels=vlm_geometry["max_pixels"],
        )
        result.append(list(thw))
    return result if result else None


def _format_single(args):
    """
    Worker function — format only, skip tokenization. For VLM samples (image
    paths present + template has image_placeholder + vlm_geometry configured),
    also computes image_grid_thw per image so the trainer can build 3D mrope
    position_ids without re-reading PIL at training time.
    """
    messages, _, train_with_decode, image_paths = args
    messages = _normalize_conversation(messages)

    result = {}
    ltlo = _worker_state.get("last_turn_loss_only", False)
    if ltlo == "auto":
        result["has_thinking"] = has_thinking_content(messages)

    parser = _worker_state["parser"]
    formatted = parser.format(
        messages, add_generation_prompt=train_with_decode, expand_media_tokens=False
    )
    if not formatted:
        return None
    result["formatted_prompt"] = formatted

    grid_thw = _compute_image_grid_thw_list(image_paths, _worker_state.get("vlm_geometry"))
    if grid_thw is not None:
        result["image_grid_thw"] = grid_thw
    return result


def load_conversation_dataset(args):
    """Load conversation dataset and optionally tokenize for training.

    When defer_tokenization=True, only applies the chat template to produce
    formatted text — no tokenizer is loaded and no input_ids/loss_mask are
    generated. The inference engine handles tokenization and media token
    expansion; loss mask is computed at training time from the engine's
    actual input_ids.

    When defer_tokenization=False (default), fully tokenizes and produces
    input_ids + packed_loss_mask for the input_ids engine path.

    Returns list of dicts. Fields depend on mode:
        defer_tokenization=True:  data_id, formatted_prompt, multimodal_inputs, metadata
        defer_tokenization=False: data_id, input_ids, packed_loss_mask, formatted_prompt, multimodal_inputs, metadata
    """
    prompt_key = getattr(args, "prompt_key", "text")
    chat_template_name = getattr(args, "chat_template", None)
    max_length = args.max_seq_length
    defer_tokenization = getattr(args, "defer_tokenization", False)

    logger.info(f"Max sequence length allowed for training: {max_length}")

    if not chat_template_name:
        raise ValueError("chat_template must be set for load_conversation_dataset")

    custom_template = TEMPLATE_REGISTRY.get(chat_template_name)
    hf_dataset = load_hf_dataset(args.train_data_path)

    dataset_name = os.path.basename(args.train_data_path)
    file_stat = ""
    if os.path.isfile(args.train_data_path):
        st = os.stat(args.train_data_path)
        file_stat = f"-{st.st_size}-{st.st_mtime}"
    last_turn_loss_only_flag = getattr(args, "last_turn_loss_only", False)
    train_with_decode = getattr(args, "train_with_decode", False)
    min_loss_tokens_val = getattr(args, "min_loss_tokens", 0)
    # VLM geometry — included in the cache key so a config bump
    # (different min_pixels/max_pixels) invalidates old caches automatically
    # and old text-only caches stay usable when these are unset.
    vlm_min_px = getattr(args, "vlm_min_pixels", None)
    vlm_max_px = getattr(args, "vlm_max_pixels", None)
    vlm_patch = getattr(args, "vlm_patch_size", None)
    vlm_merge = getattr(args, "vlm_spatial_merge_size", None)
    cache_params = (
        f"{dataset_name}-{args.train_data_path}{file_stat}-{args.target_model_path}"
        f"-{max_length}-{chat_template_name}-ltlo={last_turn_loss_only_flag}"
        f"-defer={defer_tokenization}-decode={train_with_decode}"
        f"-mlt={min_loss_tokens_val}"
        f"-vlm={vlm_min_px}-{vlm_max_px}-{vlm_patch}-{vlm_merge}"
        f"-vlmrowfmt=v2_literal_inputids_expanded_lossmask"
    )
    cache_key = hashlib.md5(cache_params.encode()).hexdigest()
    cache_dir = os.path.join(getattr(args, "cache_dir", "./cache"), "tokenized_dataset")
    cache_path = os.path.join(cache_dir, f"{cache_key}.pt")

    if os.path.exists(cache_path):
        logger.info(f"Loading dataset from cache: {cache_path}")
        prompts = torch.load(cache_path, weights_only=False)
        logger.info(f"Loaded {len(prompts)} cached samples")
        return prompts

    mode_label = "Formatting" if defer_tokenization else "Tokenizing"
    logger.info(f"{mode_label} dataset (cache will be saved to {cache_path})")

    total_estimate = estimate_row_count(args.train_data_path)
    num_proc = getattr(args, "num_proc", 64)

    # Pass 1: collect and normalize raw samples (fast I/O, no tokenization)
    raw_samples = []
    for idx, sample in enumerate(tqdm(hf_dataset, desc="Loading samples", total=total_estimate)):
        raw_prompt = sample.get(prompt_key, "")

        if not isinstance(raw_prompt, list):
            raise ValueError(
                f"Expected conversation format (list of messages) for sample {idx}, got {type(raw_prompt)}"
            )

        messages = _normalize_conversation(raw_prompt)
        multimodal_inputs = extract_media_urls(messages)
        flatten_multimodal_content(messages, custom_template.image_placeholder)
        data_id = sample.get("id", f"sample_{idx}")
        raw_samples.append((data_id, messages, multimodal_inputs))

    logger.info(
        f"Loaded {len(raw_samples)} samples, {mode_label.lower()} with {num_proc} workers..."
    )

    # VLM geometry — derive from args + template. Required to compute
    # image_grid_thw at preprocessing time so the trainer can build 3D mrope
    # position_ids. None disables the VLM branch entirely (no PIL load,
    # bit-identical to today's text-only path).
    vlm_geometry = None
    if (
        getattr(custom_template, "image_placeholder", None)
        and getattr(args, "vlm_min_pixels", None) is not None
        and getattr(args, "vlm_max_pixels", None) is not None
        and getattr(args, "vlm_patch_size", None) is not None
        and getattr(args, "vlm_spatial_merge_size", None) is not None
    ):
        vlm_geometry = {
            "min_pixels": int(args.vlm_min_pixels),
            "max_pixels": int(args.vlm_max_pixels),
            "patch_size": int(args.vlm_patch_size),
            "spatial_merge_size": int(args.vlm_spatial_merge_size),
        }
        logger.info(f"VLM preprocessing enabled: geometry={vlm_geometry}")

    # Pass 2: process in parallel. Both eager (_tokenize_single) and deferred
    # (_format_single) paths receive per-sample image paths so VLM samples
    # can pick up image_grid_thw without re-reading the conversation.
    work_items = [
        (
            messages,
            max_length,
            train_with_decode,
            (multimodal_inputs.get("images") if multimodal_inputs else None),
        )
        for _, messages, multimodal_inputs in raw_samples
    ]

    last_turn_loss_only = getattr(args, "last_turn_loss_only", False)
    if defer_tokenization:
        worker_init = _init_format_worker
        worker_initargs = (
            args.target_model_path,
            True,
            chat_template_name,
            last_turn_loss_only,
            vlm_geometry,
        )
        worker_fn = _format_single
        desc = "Formatting dataset"
    else:
        if last_turn_loss_only:
            logger.info(
                f"last_turn_loss_only={last_turn_loss_only}: "
                "loss mask will only cover the last assistant turn"
            )
        min_loss_tokens = getattr(args, "min_loss_tokens", 0)
        worker_init = _init_tokenize_worker
        worker_initargs = (
            args.target_model_path,
            True,
            chat_template_name,
            last_turn_loss_only,
            min_loss_tokens,
            vlm_geometry,
        )
        worker_fn = _tokenize_single
        desc = "Tokenizing dataset"

    if num_proc <= 1:
        worker_init(*worker_initargs)
        results = [worker_fn(item) for item in tqdm(work_items, desc=desc)]
    else:
        with mp.Pool(num_proc, initializer=worker_init, initargs=worker_initargs) as pool:
            results = list(
                tqdm(
                    pool.imap(worker_fn, work_items, chunksize=64),
                    total=len(work_items),
                    desc=desc,
                )
            )

    # Collect results
    prompts = []
    skipped = 0
    for (data_id, _, multimodal_inputs), result in zip(raw_samples, results):
        if result is None:
            skipped += 1
            continue
        metadata = {}
        if "has_thinking" in result:
            metadata["has_thinking"] = result["has_thinking"]

        entry = {
            "data_id": data_id,
            "metadata": metadata,
            "multimodal_inputs": multimodal_inputs,
            "formatted_prompt": result["formatted_prompt"],
        }

        if not defer_tokenization:
            input_ids = result["input_ids"]
            if isinstance(input_ids, list):
                input_ids = torch.tensor(input_ids)
            entry["input_ids"] = input_ids
            entry["packed_loss_mask"] = result["packed_loss_mask"]

        # VLM-only: per-sample image_grid_thw list of (T, H, W) tuples,
        # one per image. Consumed by the trainer to build 3D mrope position_ids.
        if "image_grid_thw" in result:
            entry["image_grid_thw"] = result["image_grid_thw"]

        prompts.append(entry)

    if skipped:
        logger.warning(f"Skipped {skipped} samples (empty source or zero loss mask)")

    os.makedirs(cache_dir, exist_ok=True)
    torch.save(prompts, cache_path)
    logger.info(f"Saved {len(prompts)} samples to cache: {cache_path}")

    return prompts
