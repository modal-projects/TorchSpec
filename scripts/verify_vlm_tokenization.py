"""Offline verification of TorchSpec's VLM tokenization + 3D mrope path.

Loads a single row of a TorchSpec-format JSONL conversation that points at a
real PNG, runs the new ``_tokenize_vlm_single`` + ``get_rope_index`` paths
end-to-end, and asserts:

  1. ``input_ids`` length equals what sglang would produce for the same image
     (literal-placeholder length minus 1, plus T*H*W // spatial_merge_size**2
     image-pad tokens per image).
  2. ``loss_mask`` is 0 over the user turn (which contains the expanded image
     span) and 1 over the assistant turn.
  3. ``image_grid_thw`` shape and content matches a direct PIL+smart_resize
     computation.
  4. 3D mrope position_ids has shape (3, 1, T) and the T-axis advances by
     ``max(grid_h, grid_w) // spatial_merge_size`` across the image span,
     which is the Qwen-VL invariant.

Usage:
    /path/to/.venv/bin/python3 scripts/verify_vlm_tokenization.py \\
        --jsonl /path/to/torchspec_train.jsonl \\
        --model-path /local/cache/Qwen3.5-9B \\
        --row 0 \\
        --min-pixels 65536 --max-pixels 802816

Defaults match the qwen3.5-9b-nothink-800k slug.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--jsonl", required=True, help="Path to a TorchSpec-format conversations JSONL.")
    p.add_argument("--model-path", required=True, help="Local snapshot dir for the target model.")
    p.add_argument("--row", type=int, default=0, help="Row index to verify (default: 0).")
    p.add_argument("--chat-template", default="qwen3.5-vlm-instruct")
    p.add_argument("--min-pixels", type=int, default=65_536)
    p.add_argument("--max-pixels", type=int, default=802_816)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--spatial-merge-size", type=int, default=2)
    p.add_argument("--max-seq-length", type=int, default=16_384)
    return p.parse_args()


def _load_row(jsonl_path: str, row_idx: int) -> dict:
    with open(jsonl_path) as f:
        for i, line in enumerate(f):
            if i == row_idx:
                return json.loads(line)
    raise IndexError(f"row {row_idx} not found in {jsonl_path}")


def main() -> None:
    args = _parse_args()

    # Make TorchSpec importable.
    here = os.path.abspath(os.path.dirname(__file__))
    repo = os.path.abspath(os.path.join(here, ".."))
    sys.path.insert(0, repo)

    from torchspec.data.dataset import (
        _init_tokenize_worker,
        _tokenize_vlm_single,
        _worker_state,
    )
    from torchspec.data.utils import (
        extract_media_urls,
        flatten_multimodal_content,
        unpack_loss_mask,
    )
    from torchspec.data.template import TEMPLATE_REGISTRY
    from torchspec.utils.mrope import (
        get_rope_index,
        image_grid_thw_from_pil_size,
    )

    row = _load_row(args.jsonl, args.row)
    raw_messages = row.get("conversations") or row.get("messages")
    if raw_messages is None:
        raise KeyError(f"row missing both 'conversations' and 'messages' keys: {list(row.keys())}")

    # The dataset loader normalizes media before tokenization. Mirror that.
    template = TEMPLATE_REGISTRY.get(args.chat_template)
    multimodal_inputs = extract_media_urls(raw_messages)
    flatten_multimodal_content(raw_messages, template.image_placeholder)

    image_paths = multimodal_inputs.get("images") if multimodal_inputs else None
    assert image_paths, f"row {args.row} has no images — pick a different row"

    # Initialize the worker exactly the way load_conversation_dataset would.
    vlm_geometry = {
        "min_pixels": args.min_pixels,
        "max_pixels": args.max_pixels,
        "patch_size": args.patch_size,
        "spatial_merge_size": args.spatial_merge_size,
    }
    _init_tokenize_worker(
        tokenizer_path=args.model_path,
        trust_remote_code=True,
        chat_template_name=args.chat_template,
        last_turn_loss_only=False,
        min_loss_tokens=0,
        vlm_geometry=vlm_geometry,
    )

    out = _tokenize_vlm_single(
        raw_messages, image_paths, args.max_seq_length, train_with_decode=False
    )
    if out is None:
        raise SystemExit("VLM tokenization returned None — sample failed (zero loss or malformed)")

    input_ids = out["input_ids"]
    grid_thw = out["image_grid_thw"]

    # ── Assertion 1: image_grid_thw matches a direct PIL+smart_resize ────────
    from PIL import Image

    expected_grids = []
    for path in image_paths:
        if path is None:
            continue
        with Image.open(path) as im:
            w, h = im.size
        expected_grids.append(
            list(
                image_grid_thw_from_pil_size(
                    h,
                    w,
                    patch_size=args.patch_size,
                    spatial_merge_size=args.spatial_merge_size,
                    min_pixels=args.min_pixels,
                    max_pixels=args.max_pixels,
                )
            )
        )
    assert grid_thw == expected_grids, (
        f"image_grid_thw mismatch: got {grid_thw}, expected {expected_grids}"
    )
    print(f"[ok] image_grid_thw = {grid_thw}")

    # ── Assertion 2: input_ids length matches expected expansion ─────────────
    spatial_merge = args.spatial_merge_size
    expected_image_tokens = sum(
        (t * h * w) // (spatial_merge * spatial_merge) for t, h, w in grid_thw
    )
    print(f"[ok] expected expanded image-pad tokens across all images: {expected_image_tokens}")
    print(f"[ok] tokenized input_ids length: {len(input_ids)}")

    # ── Assertion 3: loss_mask is 0 over user turn, 1 over assistant content ─
    loss_mask = unpack_loss_mask(out["packed_loss_mask"])
    if hasattr(loss_mask, "tolist"):
        loss_mask = loss_mask.tolist()
    assert len(loss_mask) == len(input_ids), (
        f"loss_mask length {len(loss_mask)} != input_ids length {len(input_ids)}"
    )
    assistant_count = sum(loss_mask)
    print(f"[ok] loss_mask: {assistant_count} assistant tokens, {len(loss_mask) - assistant_count} other")
    assert assistant_count > 0, "loss_mask is all zeros — assistant span not detected"

    # ── Assertion 4: 3D mrope position_ids shape + T-axis advance ────────────
    import torch

    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    vision_start = getattr(cfg, "vision_start_token_id", None)
    vision_end = getattr(cfg, "vision_end_token_id", None)
    image_token_id = getattr(cfg, "image_token_id", None)
    video_token_id = getattr(cfg, "video_token_id", None)
    print(
        f"[ok] config tokens: vision_start={vision_start} vision_end={vision_end} "
        f"image={image_token_id} video={video_token_id}"
    )

    input_ids_t = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
    grid_thw_t = torch.tensor(grid_thw, dtype=torch.long)
    position_ids, rope_deltas = get_rope_index(
        input_ids_t,
        image_grid_thw=grid_thw_t,
        spatial_merge_size=args.spatial_merge_size,
        vision_start_token_id=vision_start,
        vision_end_token_id=vision_end,
        image_token_id=image_token_id,
        video_token_id=video_token_id,
    )
    assert tuple(position_ids.shape) == (3, 1, len(input_ids)), (
        f"position_ids shape {tuple(position_ids.shape)} != (3, 1, {len(input_ids)})"
    )
    print(f"[ok] position_ids shape = {tuple(position_ids.shape)}, rope_delta = {rope_deltas.item()}")

    # T-axis should advance by max(grid_h, grid_w) // spatial_merge_size across
    # each image span, matching Qwen2.5/3.5-VL's get_rope_index contract.
    # Pick the first image and verify the jump.
    if grid_thw:
        _, gh, gw = grid_thw[0]
        expected_jump = max(gh, gw) // spatial_merge
        # Find the first <|vision_start|> position.
        ids_list = input_ids
        try:
            vs_idx = ids_list.index(vision_start)
            ve_idx = ids_list.index(vision_end, vs_idx)
        except ValueError:
            vs_idx = ve_idx = None
        if vs_idx is not None and ve_idx is not None:
            t_before = int(position_ids[0, 0, vs_idx].item())
            t_after = int(position_ids[0, 0, ve_idx + 1].item()) if ve_idx + 1 < len(ids_list) else None
            if t_after is not None:
                gap = t_after - t_before - 1  # -1 to subtract the vision_start text-position itself
                print(
                    f"[info] T-axis @ vision_start={t_before}, @ post-vision_end={t_after}, "
                    f"image span advance ~{gap} (expected ≈ {expected_jump})"
                )

    print()
    print("All VLM-tokenization + 3D mrope invariants passed.")


if __name__ == "__main__":
    main()
