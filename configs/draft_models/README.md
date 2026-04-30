# Draft Model Configs

Architecture configurations for Eagle3 draft models. These define the model structure (hidden size, number of layers, attention heads, vocabulary size, etc.) used to initialize the draft model before training.

## Files

| Config | Target model | Notes |
|--------|-------------|-------|
| `qwen3_8b_eagle3.json` | Qwen3-8B | 1-layer LlamaForCausalLMEagle3, hidden_size=4096 |
| `kimi_k25_eagle3.json` | Kimi-K2.5 | 1-layer LlamaForCausalLMEagle3, hidden_size=7168 |
| `qwen3_5_moe_vlm_eagle3.json` | Qwen3.5-MoE-VLM | Interleaved partial MRoPE (mrope_interleaved=true, partial_rotary_factor=0.25, mrope_section=[11,11,10]). Mirrors the validated Qwen3.5-9B SpecForge baseline; for non-9B Qwen3.5 targets (e.g. 35B-A3B, 397B-A17B), align `hidden_size` / `num_attention_heads` / `num_key_value_heads` / `head_dim` / `vocab_size` with the target's `text_config`. |

## Usage

Reference a draft model config via the `model.draft_model_config` field in your training config or as a CLI override:

```bash
python -m torchspec.train_entry --config configs/sglang_qwen3_8b.yaml \
    model.draft_model_config=configs/draft_models/qwen3_8b_eagle3.json
```
