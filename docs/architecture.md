# Architecture and Design Trade-Offs

`cart` is a modular adapter toolchain for frozen open-weight LLMs. It connects adapter trainers (`PEFT`, `Unsloth`, `TRL`, `Axolotl`) to inference engines (`vLLM`, `SGLang`, `llama.cpp`, `MLX`) and OCI packaging (`CNCF ModelPack`).

## 1. Three-Stage Pipeline

```mermaid
flowchart LR
    IN["PEFT LoRA Adapters\nadapter_config.json + .safetensors"]
    subgraph S1["Stage 1: cart audit"]
        A1["Config and Serving Rules\nvLLM, SGLang, PEFT"]
        A2["Provenance Hashes\nconfig, weights, tokenizer, chat_template"]
        A3["O(r^3) Spectral Audit\n||BA||_F, R_eff, dead and extra tensors"]
        A4["Pairwise B-Space Crowding\nmax_cos and random excess ratio"]
        A1 --> A2 --> A3 --> A4
    end
    subgraph S2["Stage 2: cart compose"]
        C1["Pre-Merge Error Gate"]
        C2["Pico (2604.16826) / Linear / TIES\noptional --normalize-norms"]
        C3["Exact QR-SVD Compression\n+ adapter.lock.json"]
        C1 --> C2 --> C3
    end
    subgraph S3["Stage 3: cart test"]
        E1["4-Way Arms\nbase | prompt | base+A | base+composed"]
        E2["Gates: Skill, Retention, Format Shift, Safety"]
        E3["Emit Receipt + CART_EVAL_PROMPT_WINS"]
        E1 --> E2 --> E3
    end

    IN --> A1
    A4 --> C1
    C3 --> E1
```

## 2. Core Math Choices

- **Zero-materialization spectral norms (`audit/spectral.py`):** `spectral.py` computes exact `||Delta W||_F = |s| * sqrt(tr((B^T B)(A A^T)))`. It finds singular values via thin QR in `O((d_in + d_out) * r^2 + r^3)` time. Full `d_out x d_in` matrices never allocate.
- **Normalized `B`-space crowding (`audit/crowding.py`):** `crowding.py` computes Grassmannian overlap `||Q_i^T Q_j||_F^2 / min(r_i, r_j)` and top principal-angle cosine `sigma_1(Q_i^T Q_j)`. It divides overlap by the random subspace baseline `max(r_i, r_j) / d_out`. This puts narrow GQA projections (`k_proj`, `d_out=1024`) and wide MLP layers (`up_proj`, `d_out=9728`) on one scale.
- **Data-free Pico calibration (`compose/methods.py`):** `methods.py` stacks orthonormalized `B_i` bases and finds shared output directions with `sigma_j > 1`. It damps those crowded directions by `1 / sigma_j^beta`, restores per-adapter norms, and compresses via exact QR-SVD.
- **Spec-compliant `.safetensors` I/O (`safetensors_io.py`):** `safetensors_io.py` reads and writes `F32`, `F16`, and `BF16` directly with NumPy. Auditing and composing do not require `torch`.

## 3. Design Decisions and Trade-Offs

| Decision | Why We Chose It | Known Trade-Off |
| :--- | :--- | :--- |
| **NumPy-only core + native `.safetensors` I/O** | Installs in ~2s and runs `audit` and `compose` on any CPU with zero GPU or `torch` overhead. | Live `cart test` requires optional `[eval]` (`torch`, `transformers`, `peft`, `accelerate`) or `[mlx]`. |
| **Exact `O(r^3)` QR-SVD instead of dense SVD** | Keeps 252-layer `linear` and `pico` merges at `2.9–3.7 s` on CPU without allocating 64+ MB dense matrices. | Dense methods like `ties` must materialize `float32` deltas and run randomized SVD (~30x slower and drops `15%–32.5%` SVD energy). |
| **Random-baseline-normalized `B`-space crowding** | Raw mean overlap dilutes to `0.014–0.056` across wide MLP layers. Baseline normalization surfaces `18x–51x` overlap on bottleneck attention layers. | Weight-space crowding signals interference risk, not exact downstream task scores. |
| **Data-free `Pico` + `--normalize-norms`** | Needs zero calibration dataset and fixes `44x–62x` adapter norm imbalance before merging. | Static fixed-rank merging still loses capacity when compressing many crowded skills (`0.500` vs. `1.000` single-skill oracle in our 3-skill `r=16` test). |
| **Deterministic rubrics + mandatory prompt arm** | Eliminates LLM-judge drift, runs fast in CI, and flags `CART_EVAL_PROMPT_WINS` when plain prompts match or beat LoRA. | Does not grade open-ended prose quality or subjective style. |
| **Standard PEFT + `adapter.lock.json` output** | Composed adapters load directly into `vLLM`, `SGLang`, `peft`, and `MLX` with zero custom runtime wrapper. | Bounded by standard uniform-rank PEFT LoRA expressiveness. |

## 4. Pluggable Evaluation Backends (`eval/backends.py`)

`cart test` targets an `InferenceBackend` protocol:

| Backend | Runtime | Target Platform | Status |
| :--- | :--- | :--- | :--- |
| `macos-mps` | `transformers` + `peft` (`bfloat16` MPS) | Apple Silicon macOS | Ready |
| `macos-mlx` | `mlx-lm` (Apple Metal) | Apple Silicon macOS | Ready |
| `cuda` | `transformers` + `peft` (`bfloat16` on `sm_80+` L4/A100; `float16` on `sm_75` T4) | Linux / Google Colab GPU | Ready |
| `cpu` | `transformers` + `peft` (`float32` CPU) | Any OS | Ready |
| `mock` | Deterministic offline stub | CI unit tests | Ready |
| `vllm-cuda` | `vLLM` multi-LoRA serving parity | Linux + NVIDIA CUDA | Planned |

## 5. Reproducible Lockfile (`adapter.lock.json`)

Every `cart audit --lock-out` and `cart compose` call writes a content-addressed `adapter.lock.json`. The lockfile stores SHA-256 digests (`config`, `weights`, `tokenizer`, `chat_template`), spectral counts, and pairwise crowding metrics. `AdapterLockfile.modelpack_annotations()` in `lockfile.py` exports `org.cart-lora.lock.*` key-value metadata for OCI and CNCF ModelPack manifests.
