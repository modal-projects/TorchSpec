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

"""3D mrope position-id construction for Qwen3.5-VL EAGLE3 training.

Vendored from `transformers.models.qwen3_5.modeling_qwen3_5.Qwen3_5Model.get_rope_index`
(qwen3_5_reference/modeling_qwen3_5.py:1330-1479) so the trainer can compute
3D mrope position_ids without instantiating a full Qwen3_5VL model. The original
function depends on `self.config.vision_config.spatial_merge_size` and the
configured token ids; we drop that coupling and take them as explicit args.

The trainer side does not have `mm_token_type_ids` from the processor (that's
a sglang/preprocessor artifact). We reconstruct it from `input_ids` by scanning
for the vision-start/vision-end markers — image-pad tokens between those bounds
become type=1 (image), everything else type=0 (text).
"""

from __future__ import annotations

import itertools
import math
from typing import Optional, Tuple

import torch


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int,
    min_pixels: int,
    max_pixels: int,
) -> Tuple[int, int]:
    """Qwen image_processor's smart_resize (factor-aligned, pixel-bound).

    Vendored from transformers/models/qwen2_vl/image_processing_qwen2_vl.py:62-88.
    For pre-resized PNGs already aligned to `factor` and within
    [min_pixels, max_pixels], this is a no-op and returns (height, width).
    """
    if max(height, width) / max(1, min(height, width)) > 200:
        raise ValueError(
            f"absolute aspect ratio must be < 200, got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def image_grid_thw_from_pil_size(
    height: int,
    width: int,
    *,
    patch_size: int,
    spatial_merge_size: int,
    min_pixels: int,
    max_pixels: int,
    temporal_grid: int = 1,
) -> Tuple[int, int, int]:
    """Compute Qwen-VL image_grid_thw from raw PIL dims, without loading bytes.

    Returns (T, H, W) where T*H*W is the number of vision-encoder patch tokens
    that the Qwen image_processor would emit. The post-vision-merge token count
    that lands in input_ids (after `<|image_pad|>` expansion) equals
    T * H * W // (spatial_merge_size**2 * temp_merge_size); see Qwen processor
    `processing_qwen3_vl.py:186-194`.

    Pre-resized PNGs (modal_pre_resize_pngs.py output) are already
    factor=`patch_size * spatial_merge_size`-aligned and within bounds, so
    smart_resize is a no-op.
    """
    factor = patch_size * spatial_merge_size
    h_resized, w_resized = smart_resize(
        height, width, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels
    )
    grid_h = h_resized // patch_size
    grid_w = w_resized // patch_size
    return temporal_grid, grid_h, grid_w


def build_mm_token_type_ids(
    input_ids: torch.LongTensor,
    *,
    vision_start_token_id: int,
    vision_end_token_id: int,
    image_token_id: int,
    video_token_id: Optional[int] = None,
) -> torch.IntTensor:
    """Reconstruct mm_token_type_ids from input_ids by scanning vision boundaries.

    Returns an IntTensor with the same shape as input_ids. Values:
      0 = text, 1 = image, 2 = video.

    Tokens between a `<|vision_start|>` and the next `<|vision_end|>` are typed
    as image (or video if any video_token_id appears in that span). The vision
    start/end tokens themselves are typed as text — this matches the convention
    used by Qwen's get_rope_index which only consumes the image-token spans for
    `get_vision_position_ids` and treats the markers as text positions.
    """
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
        squeeze_back = True
    else:
        squeeze_back = False

    type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
    for b in range(input_ids.shape[0]):
        ids = input_ids[b]
        in_vision = False
        modality = 0
        for i in range(ids.shape[0]):
            tok = int(ids[i].item())
            if tok == vision_start_token_id:
                in_vision = True
                # Default to image; promoted to video below if a video token shows up.
                modality = 1
                continue
            if tok == vision_end_token_id:
                in_vision = False
                modality = 0
                continue
            if in_vision:
                if video_token_id is not None and tok == video_token_id:
                    modality = 2
                # Image-pad tokens (and contiguous placeholder tokens) get the
                # vision modality. Even non-image_token_id ids inside the span
                # are treated as the same modality — sglang's expansion fills
                # image-pad runs only, so this is safe.
                type_ids[b, i] = modality
    if squeeze_back:
        type_ids = type_ids.squeeze(0)
    return type_ids


def get_vision_position_ids(
    start_position: int,
    grid_thw: torch.Tensor,
    *,
    spatial_merge_size: int = 1,
    temp_merge_size: int = 1,
    time_interval: int = 1,
    device: Optional[torch.device] = None,
) -> torch.LongTensor:
    """Return (3, n_vision_tokens) positional indices for one image/video span.

    Vendored verbatim from qwen3_5_reference/modeling_qwen3_5.py:1330-1386 with
    `self` removed.
    """
    llm_grid_t = int(grid_thw[0].item()) // temp_merge_size
    llm_grid_h = int(grid_thw[1].item()) // spatial_merge_size
    llm_grid_w = int(grid_thw[2].item()) // spatial_merge_size

    position_temporal = torch.arange(llm_grid_t, device=device) * time_interval
    position_width = torch.arange(llm_grid_w, device=device) + start_position
    position_height = torch.arange(llm_grid_h, device=device) + start_position

    position_width = position_width.repeat(llm_grid_h * llm_grid_t)
    position_height = position_height.repeat_interleave(llm_grid_w).repeat(llm_grid_t)
    position_temporal = (
        position_temporal.repeat_interleave(llm_grid_h * llm_grid_w) + start_position
    )
    return torch.stack([position_temporal, position_height, position_width], dim=0)


def get_rope_index(
    input_ids: torch.LongTensor,
    *,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    spatial_merge_size: int,
    vision_start_token_id: int,
    vision_end_token_id: int,
    image_token_id: int,
    video_token_id: Optional[int] = None,
    mm_token_type_ids: Optional[torch.IntTensor] = None,
) -> Tuple[torch.LongTensor, torch.Tensor]:
    """Compute 3D mrope position_ids and rope_deltas for Qwen3.5-VL.

    Vendored from qwen3_5_reference/modeling_qwen3_5.py:1388-1479. The original
    method reads `mm_token_type_ids` from a separate processor pass; we
    reconstruct it from `input_ids` when not provided.

    Args:
        input_ids: (B, T) LongTensor.
        image_grid_thw: (N_images, 3) LongTensor, in flatten order matching
            the appearance of vision spans across all batches.
        video_grid_thw: (N_videos, 3), optional. Note: Qwen3.5 splits videos
            with timestamps; if provided as a single multi-frame entry, expand
            it the same way the reference does (one row per temporal frame).
        attention_mask: (B, T), optional. If provided, only positions where
            mask==1 are filled; padded positions stay 0.
        spatial_merge_size: factor=2 for Qwen3.5-VL.
        vision_start_token_id / vision_end_token_id / image_token_id /
            video_token_id: from the model config.
        mm_token_type_ids: (B, T) IntTensor with text=0, image=1, video=2.
            If None, reconstructed from input_ids via `build_mm_token_type_ids`.

    Returns:
        position_ids: (3, B, T) LongTensor, T/H/W axes.
        rope_deltas:  (B, 1) LongTensor — per-batch offset for generation.
    """
    if mm_token_type_ids is None:
        mm_token_type_ids = build_mm_token_type_ids(
            input_ids,
            vision_start_token_id=vision_start_token_id,
            vision_end_token_id=vision_end_token_id,
            image_token_id=image_token_id,
            video_token_id=video_token_id,
        )

    if video_grid_thw is not None:
        # Mirror the reference: split per-frame so timestamps separate frames.
        video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
        video_grid_thw[:, 0] = 1

    position_ids = torch.zeros(
        3,
        input_ids.shape[0],
        input_ids.shape[1],
        dtype=input_ids.dtype,
        device=input_ids.device,
    )
    grid_iters = {
        1: iter(image_grid_thw) if image_grid_thw is not None else None,
        2: iter(video_grid_thw) if video_grid_thw is not None else None,
    }

    rope_position_deltas = []
    for batch_idx in range(input_ids.shape[0]):
        current_input_ids = input_ids[batch_idx]
        input_token_type = mm_token_type_ids[batch_idx]
        if attention_mask is not None:
            keep = attention_mask[batch_idx].bool()
            current_input_ids = current_input_ids[keep]
            input_token_type = input_token_type[keep]

        # Group consecutive tokens by modality.
        groups = []
        for key, g in itertools.groupby(
            enumerate(input_token_type.tolist()), lambda x: x[1]
        ):
            g = list(g)
            groups.append((key, g[0][0], g[-1][0] + 1))

        current_pos = 0
        llm_pos_ids_list = []
        for modality, start_idx, end_idx in groups:
            if modality == 0:
                text_len = end_idx - start_idx
                llm_pos_ids_list.append(
                    torch.arange(text_len, device=input_ids.device).view(1, -1).expand(3, -1)
                    + current_pos
                )
                current_pos += text_len
            else:
                grid_thw = next(grid_iters[modality])
                vision_pos = get_vision_position_ids(
                    current_pos,
                    grid_thw,
                    spatial_merge_size=spatial_merge_size,
                    device=input_ids.device,
                )
                llm_pos_ids_list.append(vision_pos)
                current_pos += max(int(grid_thw[1].item()), int(grid_thw[2].item())) // spatial_merge_size

        if not llm_pos_ids_list:
            continue
        llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)

        if attention_mask is not None:
            position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = llm_positions.to(
                position_ids.device
            )
        else:
            position_ids[:, batch_idx] = llm_positions.to(position_ids.device)

        rope_position_deltas.append(
            llm_positions.max() + 1 - int(current_input_ids.shape[0])
        )

    rope_deltas = torch.tensor(
        rope_position_deltas, device=input_ids.device, dtype=input_ids.dtype
    ).unsqueeze(1)
    return position_ids, rope_deltas
