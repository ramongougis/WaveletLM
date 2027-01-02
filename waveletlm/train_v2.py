"""Clean, standalone WaveletLM v2 trainer (WikiText-103 / TinyStories / custom).

Supports:
  - Fully spectral WaveletLM v2 core (~400 lines) with optional Gated DeltaNet recall branch
  - Adagrad (`lr ~ 48/C`), AdamW, or Muon+AdamW hybrid (with fixed per-group `base_lr` scaling!)
  - `fp32`-guarded `LiftingWaveletReconstructV2` + `fp16`/`bf16` AMP + gradient checkpointing
  - Exact sliding-window BPB + canonical word-level PPL evaluation
  - Instant O(1) CUDA-Graph streaming sample generation after training

Examples (local RTX 2060 6 GB):
  python -u waveletlm_v2/train_v2.py --preset micro --dataset wikitext-103 --deltanet --epochs 1
  python -u waveletlm_v2/train_v2.py --preset mini  --dataset tinystories --deltanet --epochs 1 --grad-ckpt
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import datetime
import json
import math
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from waveletlm import CUDAGraphStreamRunner, SuperBPETokenizer, WaveletLMv2, WaveletLMv2Config

CANONICAL_TEST_WORDS = {
    "wikitext-103": 245_569,
    "wikitext-2": 245_569,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset_tokens(dataset: str, max_train_tokens: int = 0):
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    cache_dir = ROOT / ".cache"
    cache_dir.mkdir(exist_ok=True)

    if dataset in ("wikitext-103", "wikitext-2"):
        cache_path = cache_dir / f"{dataset}_gpt2.pt"
        if cache_path.exists():
            c = torch.load(cache_path, weights_only=False)
            tr, va, te = c["train"].long(), c["val"].long(), c["test"].long()
            tb = int(c.get("test_bytes", len(enc.decode(te.tolist()).encode("utf-8"))))
            if max_train_tokens > 0:
                tr = tr[:max_train_tokens]
            return tr, va, te, enc, tb / max(1, len(te))
        hf_cfg = "wikitext-103-raw-v1" if dataset == "wikitext-103" else "wikitext-2-raw-v1"
        ds = load_dataset("Salesforce/wikitext", hf_cfg)

        def _enc_split(sp):
            sep = torch.tensor(enc.encode("\n\n"), dtype=torch.int32)
            chunks, nbytes = [], 0
            for i, row in enumerate(sp):
                t = row["text"]
                if i > 0:
                    chunks.append(sep)
                    nbytes += 2
                nbytes += len(t.encode("utf-8"))
                chunks.append(torch.tensor(enc.encode(t, disallowed_special=()), dtype=torch.int32))
            return torch.cat(chunks), nbytes

        tr, _ = _enc_split(ds["train"])
        va, _ = _enc_split(ds["validation"])
        te, tb = _enc_split(ds["test"])
        torch.save({"train": tr, "val": va, "test": te, "test_bytes": tb}, cache_path)
        tr = tr.long()[:max_train_tokens] if max_train_tokens > 0 else tr.long()
        return tr, va.long(), te.long(), enc, tb / max(1, len(te))

    if dataset == "tinystories":
        cap_tag = f"{max_train_tokens // 1_000_000}M" if max_train_tokens > 0 else "20M"
        cap = max_train_tokens if max_train_tokens > 0 else 20_000_000
        cache_path = cache_dir / f"tinystories-{cap_tag}_gpt2.pt"
        if cache_path.exists():
            c = torch.load(cache_path, weights_only=False)
            tr, va, te = c["train"].long(), c["val"].long(), c["test"].long()
            tb = int(c["test_bytes"])
            return tr, va, te, enc, tb / max(1, len(te))
        eot = enc.encode("<|endoftext|>", allowed_special="all")
        ds_tr = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        tr_chunks, n_tok = [], 0
        for row in ds_tr:
            toks = enc.encode(row["text"], disallowed_special=()) + eot
            tr_chunks.append(torch.tensor(toks, dtype=torch.int32))
            n_tok += len(toks)
            if n_tok >= cap:
                break
        tr = torch.cat(tr_chunks)[:cap]
        ds_va = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)
        va_chunks, te_chunks, tb = [], [], 0
        for i, row in enumerate(ds_va):
            if i >= 2000:
                break
            t = row["text"]
            toks = torch.tensor(enc.encode(t, disallowed_special=()) + eot, dtype=torch.int32)
            if i < 1000:
                va_chunks.append(toks)
            else:
                te_chunks.append(toks)
                tb += len(t.encode("utf-8"))
        va = torch.cat(va_chunks)
        te = torch.cat(te_chunks)
        torch.save({"train": tr, "val": va, "test": te, "test_bytes": tb}, cache_path)
        return tr.long(), va.long(), te.long(), enc, tb / max(1, len(te))

    if dataset in ("curriculum", "fineweb-edu"):
        # Clean, non-harmful developmental curriculum (25% TinyStories -> 25% SimpleWiki/Cosmopedia -> 50% FineWeb-Edu)
        # Evaluated on canonical WikiText-103 val/test so BPB & PPL(word) stay apples-to-apples!
        cap = max_train_tokens if max_train_tokens > 0 else 200_000_000
        cap_tag = f"{cap // 1_000_000}M"
        cache_path = cache_dir / f"{dataset}-{cap_tag}_gpt2.pt"
        if cache_path.exists():
            c = torch.load(cache_path, weights_only=False)
            tr, va, te = c["train"].long(), c["val"].long(), c["test"].long()
            tb = int(c["test_bytes"])
            return tr, va, te, enc, tb / max(1, len(te))

        # Load canonical WT-103 val/test for comparable BPB/PPL
        _, va, te, _, bpt_wt = load_dataset_tokens("wikitext-103", max_train_tokens=1_000_000)
        tb = int(round(bpt_wt * len(te)))
        eot = enc.encode("<|endoftext|>", allowed_special="all")

        def _stream_stage(hf_repo: str, hf_cfg: str | None, split: str, target_toks: int, text_col: str = "text"):
            print(f"  [Curriculum] Streaming {target_toks/1e6:.1f}M tokens from {hf_repo} ({hf_cfg or 'default'})...", flush=True)
            kw = {"split": split, "streaming": True}
            ds = load_dataset(hf_repo, hf_cfg, **kw) if hf_cfg else load_dataset(hf_repo, **kw)
            chunks, n_t = [], 0
            for row in ds:
                txt = str(row.get(text_col, "")).strip()
                if len(txt) < 24:
                    continue
                toks = enc.encode(txt, disallowed_special=()) + eot
                chunks.append(torch.tensor(toks, dtype=torch.int32))
                n_t += len(toks)
                if n_t >= target_toks:
                    break
            return torch.cat(chunks)[:target_toks]

        stages = []
        if dataset == "fineweb-edu":
            stages.append(_stream_stage("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", cap))
        else:
            t_ts = int(cap * 0.25)
            t_mid = int(cap * 0.25)
            t_fw = cap - t_ts - t_mid
            # Stage 1: Prosocial narrative foundation (TinyStories)
            stages.append(_stream_stage("roneneldan/TinyStories", None, "train", t_ts))
            # Stage 2: Post-TinyStories clear educational / young-reader explanations (Cosmopedia stories/khan or SimpleWiki)
            try:
                stages.append(_stream_stage("wikimedia/wikipedia", "20231101.simple", "train", t_mid))
            except Exception:
                stages.append(_stream_stage("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", t_mid))
            # Stage 3: High-quality academic/general educational prose (FineWeb-Edu, non-harmful filtered)
            stages.append(_stream_stage("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", t_fw))

        tr = torch.cat(stages)[:cap]
        torch.save({"train": tr, "val": va.to(torch.int32), "test": te.to(torch.int32), "test_bytes": tb}, cache_path)
        return tr.long(), va.long(), te.long(), enc, tb / max(1, len(te))

    raise ValueError(f"Unsupported dataset: {dataset}")


@torch.no_grad()
def eval_sliding_window(model: WaveletLMv2, data: torch.Tensor, T: int, device: str, use_amp: bool, amp_dtype):
    model.eval()
    stride = T // 2
    n = len(data)
    prev_end = 0
    total_nll, total_tok = 0.0, 0
    for begin in range(0, n - 1, stride):
        end = min(begin + T, n - 1)
        if end - begin < T:
            break
        trg = end - prev_end
        x = data[begin:end].unsqueeze(0).to(device)
        y = data[begin + 1 : end + 1].unsqueeze(0).to(device)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp and device == "cuda"):
            logits, _ = model(x)
        loss_tok = F.cross_entropy(logits[:, -trg:, :].reshape(-1, logits.size(-1)), y[:, -trg:].reshape(-1), reduction="none")
        total_nll += loss_tok.float().sum().item()
        total_tok += trg
        prev_end = end
        if end >= n - 1:
            break
    model.train()
    avg_nll = total_nll / max(1, total_tok)
    return avg_nll, math.exp(avg_nll), avg_nll / math.log(2)


def main() -> None:
    ap = argparse.ArgumentParser("WaveletLM v2 Trainer")
    ap.add_argument("--preset", choices=["micro", "mini", "small"], default="micro")
    ap.add_argument("--dataset", choices=["wikitext-103", "wikitext-2", "tinystories", "curriculum", "fineweb-edu"], default="wikitext-103")
    ap.add_argument("--max-train-tokens", type=int, default=0, help="Optional token cap (0=full WT / 20M TinyStories)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--mbs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--optimizer", choices=["Adagrad", "AdamW", "Muon"], default="Adagrad")
    ap.add_argument("--lr", type=float, default=0.0, help="Peak LR (0 = auto 48/C for Adagrad, 1e-3 for AdamW, 0.02 for Muon)")
    ap.add_argument("--muon-adamw-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=2e-6)
    ap.add_argument("--deltanet", action="store_true", help="Enable attention-free Gated DeltaNet branch")
    ap.add_argument("--deltanet-layers", type=str, default="2,6", help="Comma-separated layer indices or 'all'")
    ap.add_argument("--coeff-l1", type=float, default=0.0, help="Study 2b explicit coefficient L1 sparsity weight")
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable gradient checkpointing (recommended for 6 GB GPU)")
    ap.add_argument("--amp-dtype", choices=["fp16", "bf16"], default="fp16")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--eval-interval", type=int, default=250)
    ap.add_argument("--max-steps", type=int, default=0, help="Optional cap on total optimizer steps (0 = full epochs)")
    ap.add_argument("--tag", type=str, default="", help="Optional suffix tag for the log run directory")
    # In-place warm-start & 2025-2026 Pretraining Efficiency Upgrades
    ap.add_argument("--resume", type=str, default="", help="Path to pretrained best_model.pt for in-place warm-start")
    ap.add_argument("--engram", action="store_true", help="Enable DeepSeek-Engram O(1) lookup + zero-init gate")
    ap.add_argument("--engram-dim", type=int, default=64)
    ap.add_argument("--engram-buckets", type=int, default=65536)
    ap.add_argument("--engram-layers", type=str, default="1,2", help="Comma-separated layers for Engram injection")
    ap.add_argument("--salience-bypass", action="store_true", help="Enable zero-init Salience-Weighted Multi-Scale decompose_bypass (O(T), 0 attention)")
    ap.add_argument("--loop-start", type=int, default=-1, help="Start layer for Looped Wavelet Depth (-1 = disabled)")
    ap.add_argument("--loop-end", type=int, default=-1, help="End layer (exclusive) for Looped Wavelet Depth")
    ap.add_argument("--loop-steps", type=int, default=1, help="Number of recurrent depth passes (e.g. 2..4)")
    ap.add_argument("--loop-random-train", action="store_true", help="Randomize loop depth 1..K during training")
    ap.add_argument("--superbpe", type=str, default="", help="Path to saved SuperBPE JSON vocab (or target save path)")
    ap.add_argument("--train-superbpe", type=int, default=0, help="If >0 and --superbpe file missing, train N superword merges")
    ap.add_argument("--synthetic-mix", type=str, default="", help="Path to Rosie TPT Dream-to-Dataset JSONL for 1/3 synthetic blending")
    ap.add_argument("--synthetic-ratio", type=float, default=0.33, help="Fraction of training micro-batches drawn from --synthetic-mix")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    C_map = {"micro": 256, "mini": 512, "small": 1024}
    C = C_map[args.preset]
    dn_dim = max(64, C // 4)
    dn_layers = None if args.deltanet_layers == "all" else [int(x) for x in args.deltanet_layers.split(",") if x.strip()]
    eg_layers = [int(x) for x in args.engram_layers.split(",") if x.strip()] if args.engram else None

    tr, va, te, enc, bpt = load_dataset_tokens(args.dataset, max_train_tokens=args.max_train_tokens)
    orig_test_bytes = int(round(bpt * len(te)))

    # Optional SuperBPE reversible sequence compression (Stage-2 cross-whitespace superwords)
    sbpe: SuperBPETokenizer | None = None
    if args.superbpe or args.train_superbpe > 0:
        sbpe_path = Path(args.superbpe) if args.superbpe else (ROOT / ".cache" / f"superbpe_{args.dataset}_{args.train_superbpe}.json")
        if sbpe_path.exists():
            sbpe = SuperBPETokenizer.load(sbpe_path)
            print(f"[SuperBPE] Loaded {sbpe_path} (vocab={sbpe.n_vocab}, +{len(sbpe.merges)} superwords)", flush=True)
        else:
            n_m = args.train_superbpe if args.train_superbpe > 0 else 4096
            sbpe = SuperBPETokenizer.train_from_gpt2_ids(tr.numpy(), n_merges=n_m)
            sbpe.save(sbpe_path)
            print(f"[SuperBPE] Saved -> {sbpe_path} | samples: {', '.join(sbpe.sample_superwords(10))}", flush=True)
        tr_len0, te_len0 = len(tr), len(te)
        tr = torch.from_numpy(sbpe.compress_array_fast(tr.numpy())).long()
        va = torch.from_numpy(sbpe.compress_array_fast(va.numpy())).long()
        te = torch.from_numpy(sbpe.compress_array_fast(te.numpy())).long()
        enc = sbpe
        bpt = orig_test_bytes / max(1, len(te))
        print(
            f"[SuperBPE] Compressed splits | train: {tr_len0:,} -> {len(tr):,} ({(1-len(tr)/max(1,tr_len0))*100:.1f}% shorter) "
            f"| test: {te_len0:,} -> {len(te):,} | new bytes/tok={bpt:.4f}",
            flush=True,
        )

    # Optional Rosie Dream-to-Dataset TPT synthetic mix (e.g. 1/3 verified dreams + 2/3 real corpus)
    syn_tr = None
    if args.synthetic_mix:
        sp = Path(args.synthetic_mix)
        if not sp.exists():
            raise FileNotFoundError(f"--synthetic-mix file not found: {sp}")
        eot_ids = enc.encode("<|endoftext|>", allowed_special="all")
        syn_chunks = []
        n_rows = 0
        for line in sp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = str(obj.get("text", "")).strip()
            if len(txt) < 16:
                continue
            toks = enc.encode(txt, disallowed_special=()) + eot_ids
            syn_chunks.append(torch.tensor(toks, dtype=torch.long))
            n_rows += 1
        if syn_chunks:
            syn_tr = torch.cat(syn_chunks)
            print(f"[SyntheticMix] Loaded {n_rows:,} verified dream entries ({len(syn_tr):,} tokens) @ ratio={args.synthetic_ratio:.2f}", flush=True)

    # When resuming from a GPT-2 checkpoint WITH SuperBPE expansion, build at old vocab first then Mean-Init expand!
    resume_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    init_vocab = enc.n_vocab
    if resume_ckpt is not None:
        old_cfg = resume_ckpt.get("config_v2", {})
        if old_cfg:
            init_vocab = int(old_cfg.get("vocab_size", init_vocab))

    cfg = WaveletLMv2Config(
        vocab_size=init_vocab,
        C=C,
        layers=10,
        levels=7,
        low_rank=4,
        wavelet_crawl=True,
        wavelet_crawl_k=33,
        per_scale_mixer_widths=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5],
        fp32_reconstruct=True,
        dropout_embedding=0.18,
        dropout_mixer=0.09,
        dropout_projection=0.09,
        dropout_lm_head=0.216,
        deltanet_enabled=args.deltanet,
        deltanet_dim=dn_dim,
        deltanet_heads=4,
        deltanet_layers=dn_layers,
        engram_enabled=args.engram,
        engram_dim=args.engram_dim,
        engram_vocab_buckets=args.engram_buckets,
        engram_layers=eg_layers,
        salience_bypass=args.salience_bypass,
        loop_start=args.loop_start,
        loop_end=args.loop_end,
        loop_steps=args.loop_steps,
        loop_random_train=args.loop_random_train,
        coeff_l1_weight=args.coeff_l1,
        gradient_checkpointing=args.grad_ckpt,
    )
    model = WaveletLMv2(cfg).to(device)

    if resume_ckpt is not None:
        sd = resume_ckpt["model_state"] if isinstance(resume_ckpt, dict) and "model_state" in resume_ckpt else resume_ckpt
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[RESUME] Loaded {args.resume} | new zero-init keys={len(missing)} | unexpected={len(unexpected)}", flush=True)
        if missing:
            print(f"  [RESUME] New module keys (sample): {missing[:6]}", flush=True)
        if sbpe is not None and enc.n_vocab > model.cfg.vocab_size:
            n_map = model.expand_vocab_mean_init(enc.n_vocab, sbpe.merge_map)
            print(f"[SuperBPE Mean-Init] Expanded vocab {init_vocab} -> {enc.n_vocab} ({n_map} superwords mean-initialized!)", flush=True)

    n_params = sum(p.numel() for p in model.parameters())

    ts = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    tag_s = f"_{args.tag}" if args.tag else ""
    run_dir = ROOT / "logs" / f"v2_{args.preset}_{args.dataset}{tag_s}_{ts}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config_v2.json").write_text(json.dumps({**asdict(cfg), **vars(args)}, indent=2), encoding="utf-8")

    # Optimizer with exact per-group base_lr scaling (matches proven July-Aug v1 runs:
    # Micro C=256 uses 0.06 @ bs=48 -> 0.04 @ bs=8; Mini C=512 uses 0.075 @ bs=48 -> 0.03 @ bs=8..12)
    eff_bs_est = max(1, args.mbs * args.grad_accum)
    if args.lr > 0:
        peak_lr = args.lr
    elif args.optimizer == "Adagrad":
        base_48 = 0.06 if C <= 256 else (0.075 if C <= 512 else 0.05)
        peak_lr = round(base_48 * min(1.0, math.sqrt(eff_bs_est / 48.0) * 1.4), 4)
    elif args.optimizer == "Muon":
        peak_lr = 0.02
    else:
        peak_lr = 1e-3
    min_lr = peak_lr * 0.02
    if args.optimizer == "Adagrad":
        optimizers = [torch.optim.Adagrad(model.parameters(), lr=peak_lr, eps=2e-13, weight_decay=args.weight_decay)]
    elif args.optimizer == "AdamW":
        optimizers = [torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=max(args.weight_decay, 0.01))]
    else:
        muon_p, adam_p = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and ("embedding" not in n and "lm_head" not in n):
                muon_p.append(p)
            else:
                adam_p.append(p)
        optimizers = [
            torch.optim.Muon(muon_p, lr=peak_lr, weight_decay=0.05, momentum=0.95),
            torch.optim.AdamW(adam_p, lr=args.muon_adamw_lr, betas=(0.9, 0.95), weight_decay=0.01),
        ]
    for opt in optimizers:
        for pg in opt.param_groups:
            pg["base_lr"] = float(pg["lr"])

    T = args.block_size
    eff_bs = args.mbs * args.grad_accum
    steps_per_ep = max(1, len(tr) // (T * eff_bs))
    total_steps = args.max_steps if args.max_steps > 0 else (args.epochs * steps_per_ep)
    warmup_steps = max(1, int(0.30 * total_steps))
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and args.amp_dtype == "fp16")

    print(
        f"[WaveletLM v2] {args.preset} (C={C}, {n_params/1e6:.2f}M) | {args.dataset} "
        f"| DeltaNet={args.deltanet} | Opt={args.optimizer} lr={peak_lr:.4g} "
        f"| MBS={args.mbs}xGA={args.grad_accum} T={T} | total_steps={total_steps} -> {run_dir}",
        flush=True,
    )

    arange_T = torch.arange(T)[None, :]

    def _batch(split_data):
        ix = torch.randint(0, len(split_data) - T - 1, (args.mbs,))
        off = ix[:, None] + arange_T
        return split_data[off].to(device, non_blocking=True), split_data[off + 1].to(device, non_blocking=True)

    def _train_batch():
        if syn_tr is not None and len(syn_tr) > T + 2 and random.random() < args.synthetic_ratio:
            return _batch(syn_tr)
        return _batch(tr)

    best_val = float("inf")
    t0 = time.time()
    pbar = tqdm(range(total_steps), desc=f"v2-{args.preset}", mininterval=15.0)
    for step in pbar:
        if step < warmup_steps:
            lr = peak_lr * (step + 1) / warmup_steps
        else:
            r = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
            lr = min_lr + 0.5 * (1.0 + math.cos(r * math.pi)) * (peak_lr - min_lr)
        scale = lr / max(peak_lr, 1e-12)
        for opt in optimizers:
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * scale
            opt.zero_grad(set_to_none=True)

        loss_acc = 0.0
        for _ in range(args.grad_accum):
            xb, yb = _train_batch()
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                _, loss = model(xb, yb)
                loss = loss / args.grad_accum
            loss_acc += float(loss.detach().item())
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

        if scaler.is_enabled():
            for opt in optimizers:
                scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler.is_enabled():
            for opt in optimizers:
                scaler.step(opt)
            scaler.update()
        else:
            for opt in optimizers:
                opt.step()

        pbar.set_postfix(loss=f"{loss_acc:.4f}", lr=f"{lr:.2e}")
        if (step + 1) % args.eval_interval == 0 or (step + 1) == total_steps:
            model.eval()
            v_losses = []
            with torch.no_grad():
                for _ in range(32):
                    xv, yv = _batch(va)
                    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                        _, vl = model(xv, yv)
                    v_losses.append(float(vl.item()))
            model.train()
            val_loss = sum(v_losses) / len(v_losses)
            print(f"\n  [Step {step+1}/{total_steps}] train={loss_acc:.4f} val={val_loss:.4f} lr={lr:.2e} ({(time.time()-t0)/60:.1f}m)", flush=True)
            if not math.isfinite(val_loss):
                print("[NaN GUARD] Aborting cleanly; best_model.pt preserved.", flush=True)
                sys.exit(2)
            if val_loss < best_val:
                best_val = val_loss
                torch.save({"model_state": model.state_dict(), "config_v2": asdict(cfg)}, run_dir / "best_model.pt")

    # Reload best and run sliding-window BPB + O(1) CUDA-Graph sample generation
    ckpt = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"], strict=True)
    avg_nll, ppl_tok, bpt_sw = eval_sliding_window(model, te, T, device, use_amp, amp_dtype)
    bpb_sw = bpt_sw / bpt
    print(f"\n[TEST SLIDING WINDOW] BPB={bpb_sw:.4f} | BPT={bpt_sw:.4f} | PPL(tok)={ppl_tok:.2f} | NLL={avg_nll:.4f}", flush=True)
    ppl_word = None
    if args.dataset in CANONICAL_TEST_WORDS:
        ratio = len(te) / CANONICAL_TEST_WORDS[args.dataset]
        ppl_word = math.exp(avg_nll * ratio)
        print(f"[TEST WORD-LEVEL]     PPL(word)={ppl_word:.2f} (ratio={ratio:.4f})", flush=True)

    # Sample generation with O(1) CUDA Graph runner
    prompt = "Once upon a time," if args.dataset == "tinystories" else "The history of"
    p_ids = torch.tensor([enc.encode(prompt)], device=device, dtype=torch.long)
    runner = CUDAGraphStreamRunner(model, use_amp=use_amp, amp_dtype=amp_dtype)
    lg = runner.prefill_and_capture(p_ids)
    gen = list(p_ids[0].tolist())
    t_g0 = time.perf_counter()
    for _ in range(128):
        probs = F.softmax(lg[:, -1, :].float() / 0.85, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        gen.append(int(nxt.item()))
        lg = runner.step(nxt)
    dt_g = time.perf_counter() - t_g0
    sample_text = enc.decode(gen)
    print(f"\n[O(1) STREAM GEN @ {128/dt_g:.1f} tok/s]\n{sample_text}\n", flush=True)

    summary = {
        "preset": args.preset,
        "dataset": args.dataset,
        "max_train_tokens": args.max_train_tokens,
        "n_train_tokens": int(len(tr)),
        "deltanet": args.deltanet,
        "deltanet_layers": dn_layers if args.deltanet else [],
        "engram": args.engram,
        "loop_start": args.loop_start,
        "loop_end": args.loop_end,
        "loop_steps": args.loop_steps,
        "superbpe_vocab": int(enc.n_vocab),
        "resumed_from": args.resume or None,
        "synthetic_mix": args.synthetic_mix or None,
        "optimizer": args.optimizer,
        "n_params": int(n_params),
        "best_val_loss": round(best_val, 5),
        "test_bpb_sw": round(bpb_sw, 4),
        "test_bpt_sw": round(bpt_sw, 4),
        "test_ppl_tok": round(ppl_tok, 2),
        "test_ppl_word": round(ppl_word, 2) if ppl_word is not None else None,
        "test_nll": round(avg_nll, 5),
        "gen_tok_s": round(128.0 / dt_g, 1),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "sample_text": sample_text,
    }
    (run_dir / "results_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SAVED] {run_dir / 'results_v2.json'}", flush=True)


if __name__ == "__main__":
    main()
