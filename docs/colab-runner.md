# Running `cart` on Google Colab

Run GPU benchmarks (`cart test --backend cuda`) on Google Colab (T4, L4, A100, H100) from your terminal or notebook. This keeps local macOS disk clean while testing CUDA execution.

```mermaid
flowchart LR
    MAC["Local Terminal\nmacOS or Linux (google-colab-cli)"] -->|"1. Upload or clone repo"| VM["Ephemeral Colab GPU VM\n/content"]
    HF["Hugging Face Hub\nFast GCP Pull: 15-30s"] -->|"Base model + public LoRAs"| VM
    VM -->|"2. Stream logs + download receipt.json"| MAC
    VM -.->|"Optional: save ONLY custom LoRAs"| GD["Google Drive or Private HF Repo"]
```

---

## 1. Install Official Google Colab CLI (One-Time Setup)

Google publishes the official CLI package **`google-colab-cli`** for macOS and Linux (Python 3.12+):

```bash
# Install globally with uv (recommended)
uv tool install google-colab-cli

# Or with pip
pip install google-colab-cli
```

The first `colab` command opens a one-time OAuth flow to link your Google account.

---

## 2. Interactive GPU Session Workflow (Recommended)

Use one warm GPU VM to install `cart`, run training or evaluation, pull back the compact receipt, and stop the VM:

```bash
# 1. Start a GPU runtime (L4 or A100 recommended; T4 works with fp16)
colab new --gpu L4

# 2. Open a shell on the Colab VM
colab ssh

# 3. Inside the VM: clone this repo and install editable with HF + CUDA eval extras
git clone <your-cart-repo-url> cart
cd cart
pip install -q -e ".[hf,eval]"

# 4. Run the starter Qwen3-4B audit -> compose -> 4-way CUDA eval
python scripts/colab_eval.py \
  --suite examples/sample_suite.json \
  --methods linear,pico \
  --output colab_receipt.json

# 5. Pull the compact receipt back to your machine and stop the GPU VM
exit
colab download /content/cart/colab_receipt.json ./colab_receipt.json
colab stop
```

---

## 3. Reproducing the 3-Skill Separation Benchmark

To reproduce Section 4 of [docs/benchmarks.md](benchmarks.md) on a single GPU session:

```bash
# Optional local dry-run (no GPU required) to inspect generated datasets
python scripts/train_demo_loras.py --dry-run --samples-per-skill 10

# On Colab GPU: train 3 specialist r=16 LoRAs (~5.5 min on T4, ~2.5 min on L4, ~1.5 min on A100)
python scripts/train_demo_loras.py \
  --output-dir /tmp/cart_demo_loras \
  --skills kql_pipe,pii_vault,ops_route \
  --rank 16 \
  --samples-per-skill 160 \
  --epochs 3

# Audit, compose (linear, pico, ties), and run 8-arm cart test
python scripts/colab_eval.py \
  --suite examples/skill_separation_suite.json \
  --adapters /tmp/cart_demo_loras/kql_pipe /tmp/cart_demo_loras/pii_vault /tmp/cart_demo_loras/ops_route \
  --methods linear,pico,ties \
  --max-new-tokens 96 \
  --output skill_separation_receipt.json
```

**Notes for Tesla T4 (`sm_75`, 16 GB VRAM):**
- `backends.py` and `train_demo_loras.py` check `capability >= 8` for BF16, so T4 uses native `float16` Tensor Cores (+ `float32` LoRA master weights) instead of slow emulated BF16.
- `train_demo_loras.py` auto-enables gradient checkpointing on GPUs with `<= 18 GiB` VRAM.
- `colab_eval.py` cleans up ephemeral `/tmp/cart_colab` weights automatically when finished.

---

## 4. Do You Need Google Drive for Data and Models?

Short answer: **No for public models, public LoRAs, and rubric JSONs. Yes only for custom trained LoRAs or large (>500 MB) private datasets.**

| Artifact | Size | Put in Google Drive? | Why |
| :--- | :--- | :--- | :--- |
| **Base models (`Qwen/Qwen3-4B`, `Llama-3.2-3B`)** | 6–8 GB | **No.** | Colab sits on fast GCP links (~300–800 MB/s from HF Hub). A fresh pull takes 15–30s and beats Google Drive FUSE I/O. |
| **Public HF LoRAs** | 50–150 MB | **No.** | Downloads in 1–2s; delete after the run. |
| **`cart` code and eval rubric JSONs** | < 1 MB | **No.** | Fast to sync via `git clone` or `colab upload`. |
| **Receipts (`receipt.json`) and scan reports (`summary.md`)** | < 250 KB | **No.** | `colab_eval.py` outputs `receipt.json` and `scan_hf_hub.py` outputs `summary.md`. Pull both back locally. |
| **Custom trained LoRAs / checkpoints** | 50–150 MB | **Yes** (or private HF repo). | Ephemeral `/content` and `/tmp` wipe when the VM stops. |
| **Large private datasets (> 500 MB)** | 0.5–10 GB | **Yes** (or private HF dataset). | Avoids re-uploading over home internet on each VM spin-up. |
