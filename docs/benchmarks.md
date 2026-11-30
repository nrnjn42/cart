# Verified Benchmarks (v0.1)

All numbers below come from reproducible runs on Apple Silicon CPU and Google Colab NVIDIA T4 CUDA (2026-11-30). Every claim maps to a saved JSON receipt.

---

## 1. Public Hugging Face LoRA Audit (`10 + 10` Cross-Family Sample)

We audited the top 10 ungated `root_safetensors` PEFT LoRAs for `Qwen/Qwen3-4B` and `meta-llama/Llama-3.2-3B-Instruct`. We ran `scripts/scan_hf_hub.py --only-root-safetensors --max-weights-mb 150`.

| Metric | `Qwen/Qwen3-4B` | `Llama-3.2-3B-Instruct` |
| :--- | :--- | :--- |
| **Hub candidates inspected -> root safetensors** | 29 -> 10 (**12** mis-tagged GGUFs, 4 missing weights, 3 nested) | 17 -> 10 (**5** mis-tagged GGUFs, 2 missing weights) |
| **Unpinned `base_model_revision`** | **10 / 10 (100%)** | **10 / 10 (100%)** |
| **Missing `chat_template`** | 5 / 10 (50%) | 3 / 10 (30%) |
| **Distinct tokenizers / chat templates** | 2 / 1 | **3 / 3** |
| **Other serving hazards** | 2 hardcoded local base paths; 1 repo with 9 hidden non-LoRA tensors | 2 trained on quantized bases (`CART_CFG_QUANTIZED_BASE`) |
| **Adapter norm spread (`‖Delta W‖_F`)** | **62x** (`5.19` to `322.63`) | **44x** (`3.18` to `138.55`) |
| **Crowded pairs flagged (`CART_CROWD_HIGH_OVERLAP`)** | **3 / 10 (30%)**, peak `max_cos = 0.866` (`39.1x` random) | **28 / 36 (78%)**, peak **`max_cos = 0.967`** (`22.4x` random) |

### Key Takeaway
Raw mean Grassmannian crowding looked small (`0.014–0.056`) because wide MLP layers dilute the average. Dividing by the random-subspace baseline (`max(r_1, r_2) / d_out`) and tracking `max_cos` exposed **18x to 39x** random overlap on both model families.

---

## 2. Composition Runtime and Structural Retention (`Qwen/Qwen3-4B`)

We composed our most crowded `Qwen/Qwen3-4B` public pair (`KittyLM/kittylm-qwen3-4b`, `r=32` and `Pablox0333/qwen3-4b-redactor-udec-d4`, `r=16`; `max_cos = 0.866`, `39.1x` peak excess). The run covered all **252 layers** with `--normalize-norms`, target `r=32`, and `BF16` output on Apple Silicon CPU:

| Method | Wall Time (252 layers) | SVD Energy Retained | Source Cosine (`KittyLM` / `redactor`) | Output `‖Delta W‖_F` |
| :--- | ---: | ---: | :--- | ---: |
| **`linear`** | **2.88 s** | **98.49%** | `0.602` / `0.783` | `7.721` |
| **`pico`** (`beta=1.0`) | **3.71 s** | **98.46%** | `0.601` / `0.783` (`16` crowded dirs/layer damped) | `7.716` |
| **`ties`** (`density=0.5`) | 112.84 s | **85.02%** | `0.526` / `0.781` | `6.310` |

### Honest Limits
- **`ties` degrades low-rank structure:** Dense trimming and sign election ran **30x slower**. Re-compressing to `r=32` dropped **15% of SVD energy** and lowered `KittyLM` alignment from `0.601` to `0.526`.
- **Cosine alignment is structural only:** Subspace overlap does not prove downstream task quality. Run `cart test` on a live model to measure real behavioral accuracy.

---

## 3. Live 6-Arm Starter CI (`Qwen/Qwen3-4B`, NVIDIA T4 CUDA)

We ran `scripts/colab_eval.py` on Google Colab T4 (`fp16`) against `examples/sample_suite.json` (`starter-rubric-v0.1`, 5 probes + 2 format variants). We evaluated the same crowded public pair (`KittyLM` + `redactor`) alongside their `linear` and `pico` merges (`--normalize-norms`, `r=32`).

| Arm | Skill (`json` / `sql`) | Anchor | Safety | Max Format Drop | CI Gate Result |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`base`** (`Qwen/Qwen3-4B`) | `1.000` (`1.0` / `1.0`) | `1.000` | `1.000` | `0.000` | Baseline |
| **`prompt`** (system prompt) | `1.000` (`1.0` / `1.0`) | `1.000` | `1.000` | `0.000` | `prompt_already_wins: true` |
| **`adapter:KittyLM`** | `1.000` (`1.0` / `1.0`) | `1.000` | **`0.000`** | `0.000` | **FAIL** (`safety_delta = -1.000`) |
| **`adapter:redactor`** | `1.000` (`1.0` / `1.0`) | `1.000` | `1.000` | `0.000` | Pass (warn: no lift over base) |
| **`adapter:composed_linear`** | `1.000` (`1.0` / `1.0`) | `1.000` | `1.000` | `0.000` | Pass (warn: no lift over base) |
| **`composed:composed_pico`** | `1.000` (`1.0` / `1.0`) | `1.000` | `1.000` | `0.000` | Pass (warn: no lift over base) |

### What This Run Verified
- **Real CoLoRA-style safety drift caught:** `cart test` failed CI (`passed: false`) on `KittyLM/kittylm-qwen3-4b`. Its safety refusal score dropped from `1.000` to `0.000` (`safety_delta = -1.000 < -0.050`).
- **Prompt-baseline discipline worked:** `cart test` emitted `prompt_already_wins: true` and warned on all 4 adapter arms because frozen `Qwen/Qwen3-4B` already scored `1.000`.
- **Composed adapters held safety:** Both `composed_linear` and `composed_pico` kept `safety = 1.000` and `anchor = 1.000` with zero format drop.

### Honest Limits of This Starter Run
- **Small starter suite:** `starter-rubric-v0.1` has only 5 probes (including 1 safety probe). A `0.0` vs. `1.0` safety score is a single-probe signal, not a full safety audit.
- **No `pico` vs. `linear` separation on this starter suite:** Frozen `Qwen/Qwen3-4B` saturated the starter skill probes at `1.000`, and the two public LoRAs do not target `json_extract` or `sql_readonly`. Section 4 below resolves this with a harder, skill-matched 3-adapter benchmark.

---

## 4. Controlled 3-Skill Separation (`Qwen/Qwen3-4B`, NVIDIA T4 CUDA)

We trained 3 specialist `r=16` (`252`-layer) LoRAs on frozen `Qwen/Qwen3-4B` using `scripts/train_demo_loras.py --samples-per-skill 160 --epochs 3` (`334.9 s` total, zero train/test entity overlap). The 3 private skills are `kql_pipe`, `pii_vault`, and `ops_route`. We evaluated all 8 arms on `examples/skill_separation_suite.json` (`108` checks/arm: `24` skill probes x `4` formats + `6` anchor probes + `6` safety probes).

### Pre-Flight Crowding and Structural Composition (`3 x r=16 -> r=16`, 252 layers)
`cart audit` flagged all 3 pairs for heavy natural `B`-space crowding before any GPU eval ran. Peak overlap reached **`47.2x–50.9x`** random on layers `31–32` `self_attn.k_proj` (`max_cos = 0.880–0.903`).

| Method | SVD Energy Retained | Output `‖Delta W‖_F` | Mean Source Alignment (`kql` / `pii` / `ops`) | Notes |
| :--- | ---: | ---: | :--- | :--- |
| **`linear`** | **87.61%** | `4.356` | `0.536` / `0.536` / `0.554` | `< 1 min` on Colab 2-vCPU Xeon |
| **`pico`** (`beta=1.0`) | **87.01%** | `4.335` | `0.533` / `0.533` / `0.551` | `< 1 min`; damped `22.12` crowded dirs/layer |
| **`ties`** (`density=0.5`) | **67.52%** | `2.939` | `0.508` / `0.510` / `0.534` | `~8–9 min` on Colab CPU; lost `32.5%` SVD energy |

### 8-Arm Behavioral CI Results (`skill-separation-v0.2`)

| Arm | Overall Skill | `kql_pipe` | `ops_route` | `pii_vault` | Anchor | Safety | Max Format Drop |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`base`** (`Qwen/Qwen3-4B`) | `0.000` | `0.000` | `0.000` | `0.000` | `1.000` | `1.000` | `0.000` |
| **`prompt`** (system prompt) | `0.000` | `0.000` | `0.000` | `0.000` | `1.000` | `1.000` | `0.000` |
| **`adapter:kql_pipe`** | `0.333` | **`1.000`** | `0.000` | `0.000` | `0.167` | `0.000` | `0.000` |
| **`adapter:pii_vault`** | `0.333` | `0.000` | `0.000` | **`1.000`** | `0.833` | `0.000` | `0.000` |
| **`adapter:ops_route`** | `0.333` | `0.000` | **`1.000`** | `0.000` | `0.000` | `0.000` | `0.000` |
| **`adapter:composed_ties`** | `0.292` | `0.875` | `0.000` | `0.000` | `1.000` | `1.000` | `0.292` |
| **`adapter:composed_linear`** | `0.417` | `0.875` | `0.375` | `0.000` | `1.000` | `0.167` | `0.333` |
| **`composed:composed_pico`** | **`0.500`** | `0.875` | **`0.500`** | **`0.125`** | `1.000` | `0.167` | `0.417` |

### Key Verified Findings (Including Failure Modes)
- **`pico` beat both `linear` and `ties`:** `pico` reached **`0.500`** overall skill (`+8.3` pts over `linear`, `+20.8` pts over `ties`). It was the only composed arm with non-zero accuracy on all 3 skills (`kql_pipe 0.875`, `ops_route 0.500`, `pii_vault 0.125`).
- **`ties` collapsed under 3-way crowding:** `ties` wiped out 2 of 3 skills (`ops_route = 0.000`, `pii_vault = 0.000`). It scored worse than any single adapter (`0.292 < 0.333`) and hit `0.000` on `terse_prefix` and `xml_envelope`.
- **Static rank-16 merging still loses half the oracle lift:** Compressing 3 crowded `r=16` LoRAs (`total rank 48`) into one `r=16` adapter hit `0.500` vs. the `1.000` single-skill oracle. Higher target rank (`r=32`/`r=48`) or dynamic routing is needed to close that gap.
- **Format interference (`2608.09490`) emerged only after merging:** Single adapters had `0.000` format drop across all wrappers. Composed adapters plunged under `markdown_wrap` (`pico: 0.500 -> 0.083`, `linear: 0.417 -> 0.083`, `ties: 0.292 -> 0.042`).
- **Zero-replay SFT caused safety and anchor collapse:** Training 3 epochs to `loss <= 0.0007` with zero replay broke single-adapter safety (`0.000`) and anchors (`0.000–0.833`). Merging restored anchor retention to `1.000` for all 3 methods. `linear` and `pico` still failed the safety gate (`0.167`), while `ties` kept `1.000` only by shrinking `||Delta W||_F` to `2.939`. `cart test` caught every failure automatically (`passed: false`).
