# cart

Pre-flight LoRA auditor, crowding-aware adapter composer, and 4-way Adapter-Delta CI for frozen open-weight LLMs.

`cart` bridges adapter training (`PEFT`, `Unsloth`, `TRL`, `Axolotl`) and inference engines (`vLLM`, `SGLang`, `llama.cpp`, `MLX`).

```mermaid
flowchart LR
    IN["PEFT LoRA Adapters\nadapter_config.json + .safetensors"]
    A["1. cart audit\nServing lint, SHA-256 hashes, O(r^3) norms, B-space crowding"]
    C["2. cart compose\nPico + linear / TIES baselines + lockfile"]
    T["3. cart test\n4-way CI: base vs prompt vs LoRA vs composed"]
    OUT["Locked PEFT Adapter\nadapter.lock.json (vLLM / SGLang / MLX ready)"]

    IN --> A --> C --> T --> OUT
```

## Why `cart` Exists (The Gap)

Training tools export PEFT LoRA weights fast, and serving engines run them fast. Neither side checks what breaks in between:

- **Silent serving traps:** Multi-LoRA engines break or degrade silently on `rank_pattern` (`vllm #59799`), hidden non-LoRA tensors, hardcoded local base paths, quantized base drift, or tokenizer mismatches.
- **Blind weight merging:** Most merge scripts average adapters without measuring norm imbalance or subspace overlap. A 60x norm gap or crowded `B`-space wipes out weaker skills.
- **Missing prompt and regression checks:** Teams ship LoRAs without verifying that the adapter beats a plain system prompt, preserves general anchors, survives prompt wrappers (`2608.09490`), or keeps safety refusals intact.

`cart` solves all three gaps in one fast CLI. Auditing and composing run on CPU in seconds with NumPy only (no `torch` or GPU required).

## Standout Verified Findings (v0.1)

Every number below comes from reproducible runs documented in [docs/benchmarks.md](docs/benchmarks.md).

### 1. Public Hugging Face LoRA Audit (`10 + 10` Cross-Family Sample)
We inspected 46 public Hub candidates to audit the top 10 `root_safetensors` PEFT LoRAs on `Qwen/Qwen3-4B` and `meta-llama/Llama-3.2-3B-Instruct`:

- **100% (`20/20`) unpinned base revisions:** None pinned `base_model_revision` or `revision`. Silent upstream base updates can break every adapter.
- **44x to 62x norm spread:** Global delta norms (`||Delta W||_F`) ranged from `5.19` to `322.63` on `Qwen3-4B` and `3.18` to `138.55` on `Llama-3.2-3B`.
- **30% to 78% crowded pairs:** Random-baseline normalization exposed **18x to 39x** random `B`-space overlap (up to `max_cos = 0.967` on `Llama-3.2-3B` `k_proj`).
- **Real packaging hazards:** Found 17 mis-tagged GGUF repos, 2 hardcoded local `/dev/shm/...` base paths, 1 repo with 9 hidden non-LoRA tensors, and 3 distinct tokenizers/chat templates in one model family.

### 2. Controlled 3-Skill Separation (`Qwen/Qwen3-4B`, NVIDIA T4 CUDA)
We trained 3 specialist `r=16` LoRAs (`kql_pipe`, `pii_vault`, `ops_route`) on frozen `Qwen/Qwen3-4B`. Pre-flight `cart audit` measured **47x to 51x** peak random `B`-space crowding across all 3 pairs. It warned of merge interference before GPU inference ran.

| Arm | Overall Skill | `kql_pipe` | `ops_route` | `pii_vault` | Anchor | Safety | Max Format Drop |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`base`** / **`prompt`** | `0.000` | `0.000` | `0.000` | `0.000` | `1.000` | `1.000` | `0.000` |
| **Single specialist LoRA** | `0.333` | `1.000`* | `1.000`* | `1.000`* | `0.000–0.833` | `0.000` | `0.000` |
| **`composed_ties`** | `0.292` | `0.875` | `0.000` | `0.000` | `1.000` | `1.000` | `0.292` |
| **`composed_linear`** | `0.417` | `0.875` | `0.375` | `0.000` | `1.000` | `0.167` | `0.333` |
| **`composed_pico`** | **`0.500`** | `0.875` | **`0.500`** | **`0.125`** | `1.000` | `0.167` | `0.417` |

*\*Each single specialist scored `1.000` (8/8) on its own skill and `0.000` on the other two.*

- **`Pico` beat both baselines:** `pico` reached `0.500` (`+8.3` pts over `linear`, `+20.8` pts over `ties`) and was the only merge retaining all 3 skills.
- **`TIES` degraded low-rank structure:** Dense trimming ran ~30x slower, lost `32.5%` SVD energy, and wiped out 2 of 3 skills (`0.292 < 0.333`).
- **Live failure modes caught automatically:** `cart test` reproduced format-conditioned interference (`2608.09490`, composed adapters dropped up to `0.417` under `markdown_wrap`) and CoLoRA safety drift (caught both on public `KittyLM/kittylm-qwen3-4b` and narrow SFT LoRAs).
- **Honest limit:** Static `r=16` merging of three `r=16` skills still recovers `0.500` vs. the `1.000` single-skill oracle.

## What Makes `cart` Different

- **Zero-materialization `O(r^3)` math:** Computes exact `||BA||_F`, effective rank (`R_eff`), and `B`-space crowding without allocating full `d_out x d_in` weight matrices.
- **Serving-engine pre-flight lint + lockfile:** Catches `vLLM` / `SGLang` traps and emits content-addressed `adapter.lock.json` digests (with CNCF ModelPack annotation helpers).
- **Crowding-aware data-free composition:** Implements `Pico` (`2604.16826`), exact QR-SVD `linear`, and `TIES` (`2306.01708`) with `--normalize-norms` and mismatched-rank support.
- **4-way Adapter-Delta CI:** Evaluates `base`, `prompt`, single adapters, and composed adapters across `macos-mps`, `macos-mlx`, `cuda`, `cpu`, and `mock` backends (`vllm-cuda` planned). Warns whenever a plain prompt already wins.

## Quick Start

```bash
# 1. Install core CLI (audit + compose; NumPy only)
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# Optional extras: Hugging Face Hub fetch ([hf]), live Torch/PEFT eval ([eval]), Apple MLX ([mlx])
uv pip install -e ".[hf,eval,dev]"

# 2. Audit local or public HF adapters and emit a lockfile
cart audit ./lora_a ./lora_b --lock-out adapter.lock.json
cart audit --hf KittyLM/kittylm-qwen3-4b --metadata-only --strict

# 3. Compose with Pico + global norm equalization
cart compose ./lora_a ./lora_b --method pico --normalize-norms --out ./composed_pico

# 4. Run 4-way CI (dry-run offline with mock, or live with macos-mps / macos-mlx / cuda)
cart test \
  --base-model Qwen/Qwen3-4B \
  --suite examples/sample_suite.json \
  --backend mock \
  --composed ./composed_pico \
  ./lora_a ./lora_b \
  --out-receipt receipt.json

# 5. Run unit tests
pytest
```

Bundled reproducible scripts live in `scripts/`:
- `scripts/scan_hf_hub.py` — Batch-audit public Hugging Face LoRAs for a base model.
- `scripts/train_demo_loras.py` — Train controlled specialist LoRAs (`--dry-run` works without a GPU).
- `scripts/colab_eval.py` — Run end-to-end `audit -> compose (linear, pico, ties) -> cart test` on GPU.

## Documentation

- [Architecture & Design Trade-Offs](docs/architecture.md) — Pipeline, `O(r^3)` math, design trade-offs, backends, and lockfile spec.
- [CLI Reference](docs/cli-reference.md) — Every flag, exit code, finding code, rubric scorer, and script.
- [Verified Benchmarks](docs/benchmarks.md) — Full `10 + 10` HF audits, compose timings, and live CUDA T4 evaluations.
- [Running on Google Colab](docs/colab-runner.md) — Terminal GPU workflow, 3-skill reproduction, and storage guidelines.

## License

Apache License 2.0. See [LICENSE](LICENSE).
