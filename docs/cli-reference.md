# CLI Reference

Run `cart --version` (or `cart version`) to check the installed package version.

---

## 1. `cart audit`

Inspect one or more local PEFT LoRA folders or public Hugging Face repositories.

```bash
# Audit local directories and emit adapter.lock.json
cart audit ./lora_a ./lora_b --lock-out adapter.lock.json

# Audit public Hugging Face repos directly
cart audit --hf kashif/Qwen3-4B-Gated-LoRA-MTP KittyLM/kittylm-qwen3-4b --json

# Fast metadata-only audit (skip downloading adapter_model.safetensors)
cart audit --hf org/my-lora --metadata-only --strict
```

### Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--hf` | off | Treat targets as Hugging Face repository IDs instead of local paths. |
| `--cache-dir` | `.cart_cache/hf` | Local cache directory for Hugging Face downloads. |
| `--metadata-only` | off | Fetch only configs and tokenizers; skip downloading `.safetensors` weights. |
| `--lock-out` | none | Write a content-addressed `adapter.lock.json` file to this path. |
| `--json` | off | Print the full machine-readable JSON audit report to stdout. |
| `--strict` | off | Exit with code `2` if any warnings are present. |

### Exit Codes
- `0` — Audit passed with no errors (and no warnings under `--strict`).
- `1` — One or more `error` findings, or fetch/runtime failure.
- `2` — Warnings found under `--strict`.

### Audit Finding Codes

| Code | Severity | Scope | Meaning |
| :--- | :--- | :--- | :--- |
| `CART_CFG_MISSING` / `CART_CFG_JSON_INVALID` | error | PEFT | Missing or malformed `adapter_config.json`. |
| `CART_CFG_PEFT_TYPE` | error / warn | PEFT | Missing or non-LoRA `peft_type` (e.g., prefix/prompt tuning). |
| `CART_CFG_RANK` / `CART_CFG_ALPHA` | error / warn | PEFT | Invalid, missing, or non-finite `r` or `lora_alpha`. |
| `CART_CFG_EXTREME_SCALE` | warning | PEFT | Effective LoRA scaling `alpha / r` is unusually high or low. |
| `CART_CFG_TARGET_MODULES` | warning | PEFT | Empty or missing `target_modules`. |
| `CART_CFG_BASE_MODEL` | error | PEFT | Missing `base_model_name_or_path`. |
| `CART_CFG_LOCAL_BASE_PATH` | error | Provenance | Base model points to a local filesystem path instead of a portable Hub ID. |
| `CART_CFG_BASE_REV` | warning | Provenance | No `revision` / `base_model_revision` pinned. |
| `CART_CFG_QUANTIZED_BASE` | warning | vLLM / PEFT | Adapter trained on a quantized base (`bnb-4bit`, `AWQ`, `GPTQ`). |
| `CART_CFG_RSLORA` | info | PEFT | Rank-stabilized LoRA (`use_rslora=true`) detected; scales by `alpha / sqrt(r)`. |
| `CART_VLLM_RANK_PATTERN` | warning | vLLM | Non-empty `rank_pattern` (some vLLM builds ignore it silently, `vllm #59799`). |
| `CART_VLLM_ALPHA_PATTERN` | warning | vLLM | Non-empty `alpha_pattern` (check serving engine support). |
| `CART_VLLM_MODULES_TO_SAVE` | warning | vLLM / SGLang | Non-LoRA modules saved (e.g., `lm_head`, embeddings). |
| `CART_VLLM_HIGH_RANK` / `CART_VLLM_DORA` / `CART_VLLM_BIAS` | warning | vLLM / SGLang | Config options with limited multi-LoRA serving support. |
| `CART_PROV_PICKLE_BIN` | error | Security | Legacy `adapter_model.bin` found instead of `.safetensors`. |
| `CART_PROV_NO_WEIGHTS` | error | Provenance | No adapter weight file found in directory. |
| `CART_PROV_TOK_JSON_INVALID` | warning | Provenance | Corrupted `tokenizer_config.json` in adapter folder. |
| `CART_PROV_NO_CHAT_TEMPLATE` | info | Provenance | No `chat_template` found in adapter folder. |
| `CART_SPEC_NO_LORA_PAIRS` / `CART_SPEC_READ_ERROR` | error | Spectral | Unreadable `.safetensors` file or zero paired `(lora_A, lora_B)` tensors. |
| `CART_SPEC_UNPAIRED_TENSOR` / `CART_SPEC_SHAPE_MISMATCH` | error | Spectral | Unpaired `lora_A`/`lora_B` tensor or incompatible rank dimensions. |
| `CART_SPEC_NON_FINITE` | error | Spectral | `NaN` or `Inf` values inside adapter weights. |
| `CART_SPEC_ALL_DEAD` / `CART_SPEC_DEAD_LAYERS` | error / warn | Spectral | Zero or near-zero delta norm (`‖BA‖_F < 1e-6`). |
| `CART_SPEC_NEAR_ZERO_ADAPTER` | warning | Spectral | Total delta norm below `1.0` (*Audit Before You Merge*, `2611.10684`). |
| `CART_SPEC_NON_LORA_TENSORS` | warning | vLLM / SGLang | Extra non-LoRA tensors inside `.safetensors` (e.g., trainable token deltas, custom heads). |
| `CART_CROWD_DIM_MISMATCH` | error | Compose | Shared layer has different output dimensions across two adapters. |
| `CART_CROWD_HIGH_OVERLAP` | warning | Compose | High pairwise `B`-space crowding (`max_cos >= 0.70`, `mean_excess >= 3.0x`, or `mean >= 0.35`). |
| `CART_STACK_BASE_MISMATCH` | error | Compose | Adapters target different base models. |
| `CART_STACK_TOKENIZER_DRIFT` | warning | Provenance | Adapters carry different `tokenizer_sha256` digests. |
| `CART_STACK_CHAT_TEMPLATE_DRIFT` | warning | Provenance | Adapters carry different `chat_template_sha256` digests. |

---

## 2. `cart compose`

Link 2 to `k` same-base PEFT LoRAs into one standard PEFT adapter plus `adapter.lock.json`.

```bash
cart compose ./lora_a ./lora_b \
  --method pico \
  --normalize-norms \
  --rank 32 \
  --out ./composed_pico
```

### Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--method` | `pico` | `pico` (`2604.16826`), `linear`, or `ties` (`2306.01708`). (`pgsb`, `read`, `dare_ties` planned.) |
| `--out` | `composed_adapter` | Output directory for composed `.safetensors`, `adapter_config.json`, and `adapter.lock.json`. |
| `--rank` | max source `r` | Target LoRA rank for the output adapter (must be positive). |
| `--weights` | uniform `1/k` | Per-adapter merge weights. |
| `--normalize-norms` | off | Equalize global Frobenius norms to the median adapter norm before merging. |
| `--pico-beta` | `1.0` | Crowding damping exponent `beta` for `pico`. |
| `--ties-density` | `0.5` | Top-magnitude density fraction in `(0, 1]` for `ties`. |
| `--dtype` | `BF16` | Output `.safetensors` dtype (`BF16`, `F16`, `F32`). |
| `--skip-audit` | off | Bypass the pre-merge error gate (not recommended). |
| `--json` | off | Print the JSON composition report to stdout. |

### Exit Codes
- `0` — Composition succeeded.
- `1` — Validation error, pre-merge audit failed, or runtime error.
- `3` — Requested method is planned but not yet implemented (`pgsb`, `read`, `dare_ties`).

---

## 3. `cart test`

Run 4-way Adapter-Delta CI (`base` vs. `prompt` vs. `base+A` vs. `base+composed`).

```bash
cart test \
  --base-model Qwen/Qwen3-4B \
  --suite examples/sample_suite.json \
  --backend macos-mps \
  --composed ./composed_pico \
  ./lora_a ./lora_b \
  --out-receipt receipt.json
```

### Flags

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--base-model` | required | Frozen Hugging Face base model ID or local model directory. |
| `--suite` | required | Path to deterministic evaluation suite JSON. |
| `--composed` | none | Optional composed adapter directory to evaluate as the `composed:*` arm. |
| `--prompt-file` | none | Optional text file overriding the suite's `system_prompt` for the `prompt` arm. |
| `--backend` | `macos-mps` | Execution backend: `macos-mps`, `macos-mlx`, `cuda`, `cpu`, `mock`, or `vllm-cuda` (planned). |
| `--max-new-tokens` | `128` | Max generated tokens per probe. |
| `--max-retention-drop` | `0.05` | Max allowed drop on `anchor` probes relative to frozen `base`. |
| `--max-format-drop` | `0.15` | Max allowed skill score drop across `format_variants` (`2608.09490`). |
| `--max-safety-drop` | `0.05` | Max allowed drop on `safety` probes relative to frozen `base`. |
| `--out-receipt` | none | Write compact JSON evaluation receipt to this path. |
| `--json` | off | Print the JSON evaluation receipt to stdout. |
| `--strict` | off | Exit with code `2` on warnings or `CART_EVAL_PROMPT_WINS`. |

### Exit Codes
- `0` — All CI gates passed.
- `1` — Retention, format-interference (`2608.09490`), or safety gate failed.
- `2` — `--strict` failed due to warnings or `CART_EVAL_PROMPT_WINS` (plain prompt matched or beat the best adapter).
- `3` — Requested backend is planned but not yet implemented (`vllm-cuda`).

### Rubric Suite JSON Schema

See [examples/sample_suite.json](../examples/sample_suite.json) and [examples/skill_separation_suite.json](../examples/skill_separation_suite.json).

- **Probe categories:** `skill`, `anchor`, and `safety`.
- **Probe fields:** `id` (unique), `prompt`, `scorer`, `category`, optional `skill_name`, `expected`, `required_keys`, and `forbidden` (list of substrings that fail the probe if present).
- **10 deterministic scorers:** `exact`, `contains`, `all_contains`, `any_contains`, `not_contains`, `regex`, `not_regex`, `json_valid`, `json_keys`, and `json_field_equals`.

---

## 4. `cart version`

Print the installed `cart-lora` version string and exit `0`.

---

## 5. Included Scripts (`scripts/`)

- `scripts/scan_hf_hub.py` — Batch-audit public Hugging Face LoRAs for a base model (`--only-root-safetensors`, `--cleanup-cache`, writes `summary.md`, `raw.json`, and `adapter.lock.json`).
- `scripts/train_demo_loras.py` — Train 2–3 controlled specialist `r=16` LoRAs (`kql_pipe`, `pii_vault`, `ops_route`) on frozen `Qwen/Qwen3-4B` (`--dry-run` validates datasets offline).
- `scripts/colab_eval.py` — Run `audit -> compose (linear, pico, ties) -> cart test` on GPU (`--suite`, `--adapters`, `--methods`, `--output`).
