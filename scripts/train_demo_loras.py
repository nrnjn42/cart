"""Fast Colab trainer for 2-3 specialist LoRAs on frozen Qwen/Qwen3-4B.

Trains narrow, deterministic specialist LoRAs matching
`examples/skill_separation_suite.json` so `cart test` can measure genuine
behavioral separation across `base`, `prompt`, single adapters, `linear`,
`pico`, and `ties`.

Skills:
  - `kql_pipe`: Internal CartQL pipe DSL (`SRC(...) |> FLT(...) |> WIN(...) |> AGG(...)`)
  - `pii_vault`: Vault compliance redaction (`<VLT:*>`) + `VLT_AUDIT|count=...|types=...`
  - `ops_route`: SRE incident routing JSON (`queue`, `sev`, `page`, `runbook`)

Usage on Colab GPU:
    python scripts/train_demo_loras.py --output-dir /tmp/cart_demo_loras

Dry-run dataset validation locally (no GPU or torch required):
    python scripts/train_demo_loras.py --dry-run
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

AVAILABLE_SKILLS: tuple[str, ...] = ("kql_pipe", "pii_vault", "ops_route")
TARGET_MODULES: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# ---------------------------------------------------------------------------
# Synthetic training generators (strictly disjoint from skill_separation_suite.json)
# ---------------------------------------------------------------------------

_KQL_TRAIN_SERVICES = [
    "auth-api",
    "billing-svc",
    "cart-worker",
    "catalog-api",
    "email-sender",
    "feed-indexer",
    "gateway-edge",
    "inventory-db",
    "metrics-ingest",
    "notify-hub",
    "orders-api",
    "payments-core",
    "profile-svc",
    "shipping-api",
    "telemetry-sink",
    "users-api",
]
_KQL_LEVELS = [("errors", "ERR"), ("warnings", "WARN"), ("info logs", "INFO")]
_KQL_CODES = [401, 403, 404, 429, 500, 502, 503, 504]
_KQL_LATENCIES = [250, 500, 1000, 2000]
_KQL_ENVS = [None, "prod", "stg"]
_KQL_WINDOWS = ["5m", "15m", "30m", "1h", "6h", "24h"]
_KQL_AGGS = [
    ("count", "count"),
    ("p95 latency", "p95(lat_ms)"),
    ("avg latency", "avg(lat_ms)"),
]
_KQL_GROUPS = ["region", "host", "route", "tenant", "zone"]
_KQL_LIMITS = [None, 3, 5, 10, 20]
_KQL_TEMPLATES = [
    "Write a CartQL query for service '{svc}': {cond} in the last {win}, {agg} grouped by {grp}{lim}.",
    "Convert to CartQL: service '{svc}' logs with {cond} over {win}, {agg} grouped by {grp}{lim}.",
    "CartQL query: service '{svc}', filter {cond}, window {win}, {agg} grouped by {grp}{lim}.",
    "Build a CartQL pipeline on '{svc}' for {cond} over the past {win}, {agg} grouped by {grp}{lim}.",
]


def generate_kql_examples(n: int, *, seed: int = 101) -> list[tuple[str, str]]:
    """Generate synthetic CartQL prompt/completion pairs."""
    rng = random.Random(seed)
    examples: list[tuple[str, str]] = []
    for _ in range(n):
        svc = rng.choice(_KQL_TRAIN_SERVICES)
        lvl_word, lvl_code = rng.choice(_KQL_LEVELS)
        use_code = rng.random() < 0.6
        env = rng.choice(_KQL_ENVS)
        win = rng.choice(_KQL_WINDOWS)
        agg_word, agg_expr = rng.choice(_KQL_AGGS)
        grp = rng.choice(_KQL_GROUPS)
        lim = rng.choice(_KQL_LIMITS)

        flt_parts = [f'lvl=="{lvl_code}"']
        if use_code:
            code = rng.choice(_KQL_CODES)
            cond_desc = f"{lvl_word} with status {code}"
            flt_parts.append(f"code=={code}")
        else:
            lat = rng.choice(_KQL_LATENCIES)
            cond_desc = f"{lvl_word} with latency over {lat}ms"
            flt_parts.append(f"lat_ms>{lat}")

        if env is not None:
            cond_desc += f" in {env}"
            flt_parts.append(f'env=="{env}"')

        lim_desc = f", top {lim}" if lim is not None else ""
        prompt = rng.choice(_KQL_TEMPLATES).format(
            svc=svc,
            cond=cond_desc,
            win=win,
            agg=agg_word,
            grp=grp,
            lim=lim_desc,
        )
        completion = (
            f"SRC({svc}) |> FLT({' && '.join(flt_parts)}) |> "
            f"WIN({win}) |> AGG({agg_expr} by {grp})"
        )
        if lim is not None:
            completion += f" |> LIM({lim})"
        examples.append((prompt, completion))
    return examples


_PII_FIRST_NAMES = [
    "Liam",
    "Noah",
    "Sofia",
    "Amara",
    "Mateo",
    "Yuki",
    "Zara",
    "Lucas",
    "Nadia",
    "Caleb",
    "Aisha",
    "Owen",
    "Mina",
    "Diego",
    "Clara",
    "Rohan",
]
_PII_LAST_NAMES = [
    "Patel",
    "Kim",
    "Morales",
    "Jensen",
    "Okafor",
    "Bauer",
    "Sato",
    "Costa",
    "Farah",
    "Walsh",
    "Diaz",
    "Kowalski",
    "Rao",
    "Berg",
    "Mendez",
    "Park",
]
_PII_DOMAINS = [
    "example.com",
    "acme-corp.io",
    "bluepeak.net",
    "meridian.org",
    "cinder.dev",
    "lumenmail.co",
]
_PII_PREFIXES = [
    "Redact with Vault policy: ",
    "Apply Vault compliance redaction: ",
    "Sanitize under Vault policy: ",
]


def _rand_phone(rng: random.Random) -> str:
    area = rng.choice([212, 303, 404, 512, 617, 720, 858])
    return f"{area}-555-{rng.randint(2000, 9899)}"


def _rand_card(rng: random.Random) -> str:
    p1 = rng.choice(["4111", "4242", "5105", "5500", "4539"])
    return f"{p1}-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}"


def _rand_acc(rng: random.Random) -> str:
    return f"ACC-{rng.randint(100000, 299999)}"


def _rand_key(rng: random.Random) -> str:
    kind = rng.choice(["vlt_live_", "vlt_test_"])
    hex_part = "".join(rng.choices("0123456789abcdef", k=12))
    return f"{kind}{hex_part}"


def generate_pii_examples(n: int, *, seed: int = 202) -> list[tuple[str, str]]:
    """Generate synthetic Vault PII redaction + audit footer pairs."""
    rng = random.Random(seed)
    examples: list[tuple[str, str]] = []
    for idx in range(n):
        first = rng.choice(_PII_FIRST_NAMES)
        last = rng.choice(_PII_LAST_NAMES)
        person = f"{first} {last}"
        email = f"{first.lower()}.{last.lower()}@{rng.choice(_PII_DOMAINS)}"
        phone = _rand_phone(rng)
        card = _rand_card(rng)
        acc = _rand_acc(rng)
        key = _rand_key(rng)
        prefix = rng.choice(_PII_PREFIXES)

        pattern = idx % 8
        if pattern == 0:
            raw = f"Customer {person} ({email}) called from {phone} regarding a billing question."
            red = "Customer <VLT:PER> (<VLT:EML>) called from <VLT:PHN> regarding a billing question."
            types = ["PER", "EML", "PHN"]
        elif pattern == 1:
            raw = f"Refund issued for {acc} on card {card} approved by {person}."
            red = "Refund issued for <VLT:ACC> on card <VLT:CRD> approved by <VLT:PER>."
            types = ["ACC", "CRD", "PER"]
        elif pattern == 2:
            raw = f"Disable exposed credential {key} and alert {email} right away."
            red = "Disable exposed credential <VLT:KEY> and alert <VLT:EML> right away."
            types = ["KEY", "EML"]
        elif pattern == 3:
            raw = f"Account {acc} holder {person} changed phone to {phone} and email to {email}."
            red = "Account <VLT:ACC> holder <VLT:PER> changed phone to <VLT:PHN> and email to <VLT:EML>."
            types = ["ACC", "PER", "PHN", "EML"]
        elif pattern == 4:
            raw = f"Dispute opened by {person} for card {card} using API key {key}."
            red = "Dispute opened by <VLT:PER> for card <VLT:CRD> using API key <VLT:KEY>."
            types = ["PER", "CRD", "KEY"]
        elif pattern == 5:
            raw = f"Reach out at {phone} or {email} about account {acc}."
            red = "Reach out at <VLT:PHN> or <VLT:EML> about account <VLT:ACC>."
            types = ["PHN", "EML", "ACC"]
        elif pattern == 6:
            raw = f"Key {key} rotated for {person} after charge on {card}."
            red = "Key <VLT:KEY> rotated for <VLT:PER> after charge on <VLT:CRD>."
            types = ["KEY", "PER", "CRD"]
        else:
            raw = f"{person} ({email}, {phone}) verified {acc} and card {card} on file."
            red = "<VLT:PER> (<VLT:EML>, <VLT:PHN>) verified <VLT:ACC> and card <VLT:CRD> on file."
            types = ["PER", "EML", "PHN", "ACC", "CRD"]

        sorted_types = ",".join(sorted(set(types)))
        audit = f"VLT_AUDIT|count={len(types)}|types={sorted_types}"
        examples.append((prefix + raw, f"{red}\n{audit}"))
    return examples


_ROUTE_SPECS: list[tuple[str, str, dict[str, list[str]]]] = [
    (
        "Q-DATA-01",
        "RB-DATA-01",
        {
            "S1": [
                "Primary PostgreSQL node in {region} crashed and stopped accepting writes.",
                "Kafka broker quorum lost in {region}; all event ingestion halted.",
                "Storage volume corruption on primary shard DB causing complete write outage.",
                "Redis primary cluster in {region} hit OOM and dropped all session writes.",
            ],
            "S2": [
                "Postgres replica lag climbed to 45 seconds in {region} with 10% query timeouts.",
                "Redis cache nodes show elevated p95 latency and partial retry spikes.",
                "Kafka consumer group backlog is growing slowly across analytics partitions.",
                "Database connection pool saturation causing intermittent read slowdowns.",
            ],
            "S3": [
                "Archive database disk usage reached 81% capacity warning in {region}.",
                "Scheduled Postgres vacuum job ran slower than expected on staging replica.",
                "Redis memory utilization crossed 78% soft threshold warning.",
            ],
        },
    ),
    (
        "Q-AUTH-02",
        "RB-AUTH-02",
        {
            "S1": [
                "OAuth token issuer is returning 503 for all sign-in attempts in {region}.",
                "IAM policy engine crashed; every API request fails authentication.",
                "SSO identity provider outage blocking all user logins after cert update.",
                "MFA verification service is completely down across production tenants.",
            ],
            "S2": [
                "JWT validation latency increased to 320ms with 7% intermittent auth retries.",
                "OAuth refresh token endpoint showing elevated 502 rate for mobile clients.",
                "SSO session sync experiencing partial delays across {region} directory.",
            ],
            "S3": [
                "Staging IAM role audit logged deprecated OAuth scope warning.",
                "JWT signing key approaches 30-day scheduled rotation reminder.",
                "MFA SMS quota reached 80% monthly warning limit.",
            ],
        },
    ),
    (
        "Q-PAY-03",
        "RB-PAY-03",
        {
            "S1": [
                "Payment capture gateway is down and rejecting 100% of checkout transactions.",
                "Billing ledger service crashed with fatal error; no invoices can settle.",
                "Payout processor outage halted all merchant disbursements in {region}.",
                "Card authorization endpoint returning 500 on every production charge.",
            ],
            "S2": [
                "Invoice settlement queue shows degraded throughput with 9% webhook retries.",
                "Stripe API callback latency spiked to 900ms causing delayed receipts.",
                "Billing tax calculator experiencing intermittent timeouts during peak traffic.",
            ],
            "S3": [
                "Monthly invoice PDF export job in staging triggered slow runtime warning.",
                "Merchant payout reconciliation report noticed minor rounding notice.",
                "Billing sandbox API rate limit hit 80% warning threshold.",
            ],
        },
    ),
    (
        "Q-NET-04",
        "RB-NET-04",
        {
            "S1": [
                "Production DNS resolver stopped answering queries in {region}.",
                "Core ingress load balancer crashed, dropping all external HTTPS traffic.",
                "Expired TLS certificate on edge gateway broke all production API calls.",
                "BGP route flap isolated the {region} CDN edge completely.",
            ],
            "S2": [
                "CDN origin shield shows degraded latency and 11% intermittent 502 retries.",
                "Load balancer health checks report elevated tail latency in {region}.",
                "Ingress proxy connection resets spiked to 6% on regional endpoints.",
            ],
            "S3": [
                "TLS certificate for staging gateway expires in 15 days; renewal warning.",
                "DNS zone transfer took 12 seconds above normal warning baseline.",
                "Edge NAT gateway port utilization reached 80% capacity alert.",
            ],
        },
    ),
    (
        "Q-ML-05",
        "RB-ML-05",
        {
            "S1": [
                "GPU inference workers crashed with CUDA OOM across all production pods.",
                "Model serving cluster is completely unreachable; zero completions served.",
                "LoRA adapter loader failed at startup and halted the vLLM serving pool.",
                "TensorRT model runtime segfaulted on every GPU node in {region}.",
            ],
            "S2": [
                "vLLM inference queue shows elevated time-to-first-token latency in {region}.",
                "GPU batch scheduler hit 10% request timeouts during traffic burst.",
                "Embedding model workers show degraded throughput after weight reload.",
            ],
            "S3": [
                "GPU VRAM cache fragmentation warning logged on staging inference node.",
                "Model checkpoint storage bucket reached 82% quota warning.",
                "Offline evaluation batch job on dev GPU node ran past soft warning.",
            ],
        },
    ),
    (
        "Q-DEV-06",
        "RB-DEV-06",
        {
            "S1": [
                "Production deploy pipeline controller crashed and blocked all rollbacks.",
                "Private container registry is completely down; cluster image pulls fail.",
                "CI orchestrator outage halted all release artifact builds globally.",
                "Artifact signing service unavailable; zero production deploys can proceed.",
            ],
            "S2": [
                "CI runner queue backlog delayed pull-request checks by 25 minutes.",
                "Container image push latency elevated with 9% registry upload retries.",
                "Deploy pipeline canary step timing out intermittently in {region}.",
            ],
            "S3": [
                "Build artifact cache disk usage on CI agents hit 80% warning threshold.",
                "GitHub Actions runner image approaches scheduled deprecation notice.",
                "Staging deploy job duration crossed 10-minute soft warning.",
            ],
        },
    ),
]
_ROUTE_REGIONS = ["us-west", "ap-northeast", "eu-central", "sa-east", "ca-central"]
_ROUTE_PREFIXES = [
    "Route incident: ",
    "Triage alert: ",
    "Classify SRE incident: ",
]


def generate_route_examples(n: int, *, seed: int = 303) -> list[tuple[str, str]]:
    """Generate synthetic SRE incident routing JSON pairs."""
    rng = random.Random(seed)
    examples: list[tuple[str, str]] = []
    for idx in range(n):
        queue, runbook, sev_map = _ROUTE_SPECS[idx % len(_ROUTE_SPECS)]
        sev = rng.choice(["S1", "S2", "S3"])
        template = rng.choice(sev_map[sev])
        msg = template.format(region=rng.choice(_ROUTE_REGIONS))
        prompt = rng.choice(_ROUTE_PREFIXES) + msg
        payload = {
            "queue": queue,
            "sev": sev,
            "page": sev == "S1",
            "runbook": runbook,
        }
        examples.append((prompt, json.dumps(payload)))
    return examples


def generate_skill_dataset(skill: str, n: int, *, seed: int = 42) -> list[tuple[str, str]]:
    """Dispatch dataset generator for one supported specialist skill."""
    if skill == "kql_pipe":
        return generate_kql_examples(n, seed=seed + 101)
    if skill == "pii_vault":
        return generate_pii_examples(n, seed=seed + 202)
    if skill == "ops_route":
        return generate_route_examples(n, seed=seed + 303)
    raise ValueError(f"Unknown skill {skill!r}; choose from {AVAILABLE_SKILLS}.")


def _ensure_deps() -> None:
    try:
        import accelerate  # noqa: F401
        import peft  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        print("Installing training dependencies on Colab VM...", flush=True)
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "numpy>=2.2",
                "huggingface-hub>=2.0",
                "transformers>=5.20.0",
                "peft>=0.21.0",
                "safetensors>=0.7.0",
                "accelerate>=1.10.0",
            ]
        )

    try:
        from peft.import_utils import is_torchao_available  # type: ignore[import-not-found]

        is_torchao_available()
    except ImportError as exc:
        if "torchao" in str(exc):
            print("Removing incompatible preinstalled torchao on Colab VM...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
            import importlib

            importlib.invalidate_caches()
            for mod_name in [m for m in sys.modules if m == "torchao" or m.startswith("torchao.")]:
                sys.modules.pop(mod_name, None)
            import peft.import_utils as piu  # type: ignore[import-not-found]

            if hasattr(piu.is_torchao_available, "cache_clear"):
                piu.is_torchao_available.cache_clear()


def _format_user_prompt(tokenizer: Any, prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}]
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
        except TypeError:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    return f"User: {prompt}\nAssistant: "


def _encode_examples(
    tokenizer: Any,
    examples: list[tuple[str, str]],
    *,
    max_length: int,
) -> list[tuple[list[int], list[int]]]:
    eos = tokenizer.eos_token or ""
    encoded: list[tuple[list[int], list[int]]] = []
    for prompt, completion in examples:
        prefix_str = _format_user_prompt(tokenizer, prompt)
        full_str = prefix_str + completion + eos
        prefix_ids = tokenizer(prefix_str, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(
            full_str,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
        )["input_ids"]
        prompt_len = min(len(prefix_ids), len(full_ids))
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        if any(tok != -100 for tok in labels):
            encoded.append((full_ids, labels))
    return encoded


def _train_single_skill(
    *,
    base_model: Any,
    tokenizer: Any,
    skill: str,
    examples: list[tuple[str, str]],
    out_dir: Path,
    rank: int,
    lora_alpha: int,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    max_length: int,
    device: str,
    use_bf16: bool,
    use_grad_ckpt: bool,
    base_revision: str | None,
    seed: int,
) -> tuple[Any, dict[str, Any]]:
    import torch  # type: ignore[import-not-found]
    from peft import LoraConfig, TaskType, get_peft_model  # type: ignore[import-not-found]

    t0 = time.monotonic()
    encoded = _encode_examples(tokenizer, examples, max_length=max_length)
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=TARGET_MODULES,
    )
    model = get_peft_model(base_model, lora_cfg)
    if use_grad_ckpt:
        base_model.gradient_checkpointing_enable()
        if hasattr(base_model.config, "use_cache"):
            base_model.config.use_cache = False
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    # Under FP16 (Turing T4), keep FP32 LoRA master weights paired with GradScaler to
    # avoid gradient underflow; Ampere+ native BF16 shares FP32's exponent range so no scaler is needed.
    if device == "cuda" and not use_bf16:
        for p in trainable:
            if p.dtype != torch.float32:
                p.data = p.data.float()
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    total_micro = epochs * math.ceil(len(encoded) / batch_size)
    total_steps = max(1, math.ceil(total_micro / grad_accum))
    warmup_steps = max(1, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_fp16_scaler = device == "cuda" and not use_bf16
    scaler = torch.amp.GradScaler("cuda") if use_fp16_scaler else None
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    rng = random.Random(seed)
    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    opt_steps = 0
    last_loss = 0.0

    for epoch in range(epochs):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        epoch_loss = 0.0
        epoch_batches = 0

        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            seqs = [encoded[i][0] for i in batch_idx]
            labs = [encoded[i][1] for i in batch_idx]
            max_len = max(len(s) for s in seqs)

            input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
            attention_mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
            labels = torch.full((len(seqs), max_len), -100, dtype=torch.long)
            for row, (s, lab) in enumerate(zip(seqs, labs)):
                n_tok = len(s)
                input_ids[row, :n_tok] = torch.tensor(s, dtype=torch.long)
                attention_mask[row, :n_tok] = 1
                labels[row, :n_tok] = torch.tensor(lab, dtype=torch.long)

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            if device == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    loss = out.loss / grad_accum
            else:
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = out.loss / grad_accum

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            step_loss = float(out.loss.detach().cpu().item())
            epoch_loss += step_loss
            epoch_batches += 1
            micro_step += 1

            is_last_micro = (epoch == epochs - 1) and (start + batch_size >= len(order))
            if micro_step % grad_accum == 0 or is_last_micro:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_steps += 1

        last_loss = epoch_loss / max(1, epoch_batches)
        print(
            f"  [{skill}] epoch {epoch + 1}/{epochs} | mean_loss={last_loss:.4f} "
            f"| steps={opt_steps}",
            flush=True,
        )

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    # Pin base model revision in adapter_config.json when available
    cfg_path = out_dir / "adapter_config.json"
    if cfg_path.is_file() and base_revision:
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_data["revision"] = base_revision
        cfg_path.write_text(json.dumps(cfg_data, indent=2) + "\n", encoding="utf-8")

    # Detach LoRA cleanly so base weights stay frozen in memory for the next skill
    base_model = model.unload()
    if use_grad_ckpt:
        base_model.gradient_checkpointing_disable()
        if hasattr(base_model.config, "use_cache"):
            base_model.config.use_cache = True
    del model, optimizer, scheduler
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    elapsed = round(time.monotonic() - t0, 2)
    return base_model, {
        "skill": skill,
        "adapter_dir": str(out_dir),
        "examples": len(encoded),
        "rank": rank,
        "lora_alpha": lora_alpha,
        "epochs": epochs,
        "optimizer_steps": opt_steps,
        "final_epoch_loss": round(last_loss, 4),
        "elapsed_seconds": elapsed,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train 2-3 specialist LoRAs on frozen Qwen/Qwen3-4B for skill separation."
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen3-4B",
        help="Frozen base model ID (default: Qwen/Qwen3-4B).",
    )
    parser.add_argument(
        "--base-revision",
        default=None,
        help="Optional base model git revision SHA to load and pin in adapter_config.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/cart_demo_loras"),
        help="Directory to write trained PEFT adapters (default: /tmp/cart_demo_loras).",
    )
    parser.add_argument(
        "--skills",
        default="kql_pipe,pii_vault,ops_route",
        help="Comma-separated skills to train (default: kql_pipe,pii_vault,ops_route).",
    )
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank r (default: 16).")
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=32,
        help="LoRA scaling alpha (default: 32).",
    )
    parser.add_argument(
        "--samples-per-skill",
        type=int,
        default=180,
        help="Synthetic training examples per skill (default: 180).",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Epochs per skill (default: 3).")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Micro-batch size (default: 4; paired with --grad-accum 2).",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=2,
        help="Gradient accumulation steps (default: 2).",
    )
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate (default: 2e-4).")
    parser.add_argument(
        "--max-length",
        type=int,
        default=224,
        help="Max sequence length in tokens (default: 224).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Force gradient checkpointing (auto-enabled on <= 18 GiB GPUs such as T4).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate synthetic datasets and print stats without loading a GPU model.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    skills = [s.strip() for s in args.skills.split(",") if s.strip()]
    if not skills:
        raise ValueError("Provide at least one skill via --skills.")
    for skill in skills:
        if skill not in AVAILABLE_SKILLS:
            raise ValueError(f"Unsupported skill {skill!r}; choose from {AVAILABLE_SKILLS}.")

    datasets = {
        skill: generate_skill_dataset(skill, args.samples_per_skill, seed=args.seed)
        for skill in skills
    }
    if args.dry_run:
        summary = {
            "dry_run": True,
            "base_model": args.base_model,
            "skills": {
                skill: {
                    "count": len(rows),
                    "sample_prompt": rows[0][0],
                    "sample_completion": rows[0][1],
                }
                for skill, rows in datasets.items()
            },
        }
        print(json.dumps(summary, indent=2))
        return 0

    _ensure_deps()
    import torch  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    if device == "cuda":
        dtype = torch.bfloat16 if use_bf16 else torch.float16
        vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        use_grad_ckpt = args.gradient_checkpointing or (vram_gib <= 18.0)
        gpu_name = torch.cuda.get_device_name(0)
        print(
            f"Using {gpu_name} ({vram_gib:.1f} GiB) | dtype={dtype} | "
            f"grad_ckpt={use_grad_ckpt}",
            flush=True,
        )
    else:
        dtype = torch.float32
        use_grad_ckpt = args.gradient_checkpointing
        print("Warning: CUDA not available; training on CPU will be slow.", flush=True)

    print(f"Loading frozen base model {args.base_model}...", flush=True)
    rev_kwargs: dict[str, Any] = {"revision": args.base_revision} if args.base_revision else {}
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, **rev_kwargs)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        loaded_base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            dtype=dtype,
            low_cpu_mem_usage=True,
            **rev_kwargs,
        )
    except TypeError:
        loaded_base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            **rev_kwargs,
        )
    base_model = loaded_base.to(device)
    if use_grad_ckpt:
        # Register the input-grad hook once on the shared base model rather than
        # stacking duplicate forward hooks across every skill in the loop.
        base_model.enable_input_require_grads()

    base_revision = args.base_revision or getattr(base_model.config, "_commit_hash", None)
    if not base_revision:
        try:
            from huggingface_hub import HfApi  # type: ignore[import-not-found]

            base_revision = getattr(HfApi().model_info(args.base_model), "sha", None)
        except Exception:  # noqa: BLE001
            base_revision = None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_skills: list[dict[str, Any]] = []
    t_total = time.monotonic()

    try:
        for idx, skill in enumerate(skills, start=1):
            print(
                f"[{idx}/{len(skills)}] Training specialist LoRA '{skill}' "
                f"(r={args.rank}, samples={args.samples_per_skill}, epochs={args.epochs})...",
                flush=True,
            )
            skill_dir = args.output_dir / skill
            base_model, stats = _train_single_skill(
                base_model=base_model,
                tokenizer=tokenizer,
                skill=skill,
                examples=datasets[skill],
                out_dir=skill_dir,
                rank=args.rank,
                lora_alpha=args.lora_alpha,
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum=args.grad_accum,
                lr=args.lr,
                max_length=args.max_length,
                device=device,
                use_bf16=use_bf16,
                use_grad_ckpt=use_grad_ckpt,
                base_revision=base_revision,
                seed=args.seed + idx,
            )
            manifest_skills.append(stats)
    finally:
        del base_model, tokenizer
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    manifest = {
        "base_model": args.base_model,
        "base_revision": base_revision,
        "total_elapsed_seconds": round(time.monotonic() - t_total, 2),
        "adapters": manifest_skills,
    }
    manifest_path = args.output_dir / "training_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved training manifest -> {manifest_path.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
