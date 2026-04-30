# Qwen3.5-397B-A17B 2-Node Training (H200)

2-node setup for training an Eagle3 draft model against Qwen3.5-397B-A17B (multimodal MoE) on H200 GPUs.

## Prerequisites

- 2 nodes with 16 GPUs total:
  - Node 0 (head): 8 GPUs for training
  - Node 1 (worker): 8 GPUs for inference (TP=8)
- Model access to `Qwen/Qwen3.5-397B-A17B`
- RDMA network for Mooncake (set `mooncake.device_name` and `mooncake.protocol: rdma` in the config); fall back to `protocol: tcp` if RDMA is unavailable.
- The TorchSpec sglang patch must include the Qwen3.5 / Qwen3-VL Eagle3 capture hooks (see `patches/sglang/v0.5.10.post1/sglang.patch`).

## Config

Uses [`configs/sglang_qwen3_5_397b_a17b_2node_h200.yaml`](../../configs/sglang_qwen3_5_397b_a17b_2node_h200.yaml) with draft model config [`configs/draft_models/qwen3_5_moe_vlm_eagle3.json`](../../configs/draft_models/qwen3_5_moe_vlm_eagle3.json).

### Before launch — align with the actual target

The defaults in both files mirror the validated Qwen3.5-9B baseline. Before running against `Qwen/Qwen3.5-397B-A17B`, update:

1. **Draft model config** (`configs/draft_models/qwen3_5_moe_vlm_eagle3.json`):
   - `hidden_size`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `vocab_size` → match the target's `text_config` (read from `~/.cache/huggingface/hub/.../snapshots/.../config.json` after first download).
   - `rope_scaling.mrope_section`, `partial_rotary_factor`, `rope_theta` → confirm against the target's `text_config.rope_scaling`.
2. **Training YAML** (`configs/sglang_qwen3_5_397b_a17b_2node_h200.yaml`):
   - `inference.aux_hidden_states_layers` → set to `[3, N//2, N-3]` for the target's `num_hidden_layers`.
   - `mooncake.hidden_dim` → set to the target's `text_config.hidden_size`.
   - `mooncake.device_name` → your cluster's NIC names (`mlx5_0`, etc.).

## Dataset format

JSONL with a `conversations` field. For multimodal samples use OpenAI-style list content with `image_url` or `image` fields — the pipeline extracts URLs for the SGLang engine and replaces image items with the `<|vision_start|><|image_pad|><|vision_end|>` placeholder for tokenization.

```json
{
  "id": "ocr_001",
  "conversations": [
    {
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/page.png"}},
        {"type": "text", "text": "Transcribe this page."}
      ]
    },
    {
      "role": "assistant",
      "content": "<think>The page has...</think>The transcribed text is..."
    }
  ]
}
```

Key points:

- `chat_template: qwen3.5-vlm` is set in the config — assistant responses include `<think>...</think>` blocks because Qwen3.5's chat template auto-injects `<think>\n` at render time.
- `inference.sglang.enable_multimodal=true` is set — SGLang loads the vision tower and re-expands the image placeholder server-side.

## How to run

### 1. Start the Ray cluster

On the **head node** (node 0):

```bash
NODE_ROLE=head bash examples/qwen3_5-397b-a17b-2node-h200/setup_ray_cluster.sh
```

On the **worker node** (node 1):

```bash
HEAD_IP=<node0_ip> NODE_ROLE=worker bash examples/qwen3_5-397b-a17b-2node-h200/setup_ray_cluster.sh
```

### 2. Launch training

On the **head node**:

```bash
bash examples/qwen3_5-397b-a17b-2node-h200/run.sh
```

## Scripts

| Script | Purpose |
|--------|---------|
| `setup_ray_cluster.sh` | Start Ray head/worker nodes |
| `run.sh` | Launch training (run on head node after cluster is ready) |

## Common customizations

```bash
# Override GPU counts
TRAIN_GPUS=8 INFERENCE_GPUS=8 bash examples/qwen3_5-397b-a17b-2node-h200/run.sh

# Override config
CONFIG_FILE=path/to/custom.yaml bash examples/qwen3_5-397b-a17b-2node-h200/run.sh

# Pass extra overrides
bash examples/qwen3_5-397b-a17b-2node-h200/run.sh training.learning_rate=1e-5
```

## Smoke testing at smaller scale

Before committing 2 nodes of H200s, validate the integration end-to-end against `Qwen/Qwen3.5-9B` (dense, multimodal — the validated SpecForge baseline) using the single-node example:

```bash
./examples/qwen3_5-vlm-single-node/run.sh
```

The draft config and chat template are identical between the two; only `target_model_path`, `mooncake.hidden_dim`, and `aux_hidden_states_layers` change.
