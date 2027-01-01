"""scripts/bench_efficiency_ablations.py — Track 1 (In-Place on 73M Mini) & Track 2 (20M From-Scratch) Efficiency Suite.

Orchestrates apples-to-apples comparisons of 2025–2026 pretraining efficiency upgrades on WaveletLM v2,
all evaluated on the EXACT SAME canonical WikiText-103 test bytes (Bits-Per-Byte, BPB):

  Track 1 (In-Place Warm-Start on copies of trained 73.41M Mini, ~10-15 min each on A40):
    1. t1_engram        : Zero-init DeepSeek-Engram O(1) lookup table + early-layer residual gates + Muon
    2. t1_looped_depth  : Zero-init Recurrent Depth (looping middle layers 3..6, K=2) + Muon
    3. t1_superbpe      : In-place SuperBPE Mean-Init vocab expansion (+4,096 cross-whitespace superwords) + Muon
    4. t1_rosie_tpt     : Rosie Dream-to-Dataset TPT distillation (1/3 verified dreams + 2/3 curriculum) + Muon

  Track 2 (Fast ~15-min 20M-token From-Scratch Ablations on A40):
    1. t2_adagrad_base  : Control baseline (Adagrad, GPT-2 BPE)
    2. t2_muon          : Muon+AdamW hybrid optimizer (~2x compute efficiency test)
    3. t2_superbpe_muon : SuperBPE (+4,096 superwords, ~25-30% shorter sequences) + Muon
    4. t2_engram_muon   : DeepSeek-Engram O(1) lookup + Muon
    5. t2_looped_muon   : Looped Wavelet Depth (L3..L6, K=2) + Muon
    6. t2_calm_hnet     : Wavelet-native CALM Coarse-Band K-Step Continuous Patching + Entropy-Dynamic Chunking probe

Usage on A40:
  # Track 1 (after 73M Mini finishes):
  python scripts/bench_efficiency_ablations.py --track 1 --resume logs/<YOUR_MINI_DIR>/best_model.pt --rosie-dreams /workspace/Langlands-AI-Model/results/rosie_tpt_dreams.jsonl

  # Track 2 (fast 20M-token from-scratch compute-multiple comparison):
  python scripts/bench_efficiency_ablations.py --track 2 --preset micro --tokens 20000000
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from waveletlm import WaveletLMv2, WaveletLMv2Config


def _run_train_arm(name: str, extra_args: List[str], dry_run: bool = False) -> Dict[str, Any]:
    cmd = [sys.executable, "-u", str(ROOT / "waveletlm" / "train_v2.py"), "--tag", name] + extra_args
    print("\n" + "=" * 92)
    print(f"[ABLATION ARM: {name}]")
    print("  CMD:", " ".join(cmd))
    print("=" * 92, flush=True)
    if dry_run:
        return {"arm": name, "status": "dry_run", "cmd": cmd}

    t0 = time.perf_counter()
    before_dirs = {p.name for p in (ROOT / "logs").glob("v2_*")} if (ROOT / "logs").exists() else set()
    rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
    dt = time.perf_counter() - t0
    after_dirs = [p for p in (ROOT / "logs").glob("v2_*") if p.name not in before_dirs]
    res: Dict[str, Any] = {"arm": name, "returncode": rc, "wall_s": round(dt, 1)}
    if after_dirs:
        newest = max(after_dirs, key=lambda p: p.stat().st_mtime)
        rfile = newest / "results_v2.json"
        if rfile.exists():
            res.update(json.loads(rfile.read_text(encoding="utf-8")))
            res["run_dir"] = str(newest)
    return res


def run_calm_hnet_probe(device: str = "cuda", steps: int = 300, max_tokens: int = 2_000_000, dry_run: bool = False) -> Dict[str, Any]:
    """Wavelet-native CALM (K=4 Continuous Patch Autoencoder) + H-Net (Entropy-Dynamic Chunking) Probe.

    Tests two key hypotheses cleanly on canonical WikiText-103:
      A. CALM Continuous Autoencoder Fidelity: Can a lightweight 1D convolutional autoencoder compress
         K=4 discrete GPT-2 tokens into a SINGLE continuous vector with >98% exact token reconstruction
         (cutting sequence length 4x)?
      B. H-Net Entropy-Dynamic Chunking Gain: Measuring how much byte/token sequence compression an
         entropy-threshold chunker achieves on WT-103 without losing local predictability!
    """
    print("\n" + "=" * 92)
    print("[TRACK 2 SPECIAL PROBE: Wavelet-Native CALM (K=4 Continuous Patch) + H-Net Entropy Chunker]")
    print("=" * 92, flush=True)
    if dry_run:
        return {"arm": "t2_calm_hnet_probe", "status": "dry_run"}

    from waveletlm.train_v2 import load_dataset_tokens

    tr, va, te, enc, bpt = load_dataset_tokens("wikitext-103", max_train_tokens=max_tokens)
    V = enc.n_vocab
    K = 4
    D = 256
    dev = torch.device(device if torch.cuda.is_available() else "cpu")

    # 1. CALM K=4 Continuous Patch Autoencoder (Encoder: K tokens -> 1 latent vector [D]; Decoder: 1 vector -> K logits)
    class CALMPatchAE(nn.Module):
        def __init__(self, vocab: int, d: int, k: int):
            super().__init__()
            self.k = k
            self.emb = nn.Embedding(vocab, d)
            self.enc_proj = nn.Sequential(nn.Linear(k * d, d * 2), nn.SiLU(), nn.Linear(d * 2, d), nn.LayerNorm(d))
            self.dec_proj = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, k * d))
            self.head = nn.Linear(d, vocab, bias=False)
            self.head.weight = self.emb.weight

        def forward(self, x_k: torch.Tensor):
            # x_k: [B, K]
            e = self.emb(x_k).reshape(x_k.size(0), -1)
            z = self.enc_proj(e)
            h = self.dec_proj(z).view(x_k.size(0), self.k, -1)
            logits = self.head(h)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x_k.reshape(-1))
            acc = (logits.argmax(dim=-1) == x_k).float().mean()
            return z, logits, loss, acc

    ae = CALMPatchAE(V, D, K).to(dev)
    opt = torch.optim.AdamW(ae.parameters(), lr=3e-3, weight_decay=0.01)
    t0 = time.perf_counter()
    bs = 256
    n_tr = (len(tr) // K) * K
    tr_k = tr[:n_tr].view(-1, K)
    va_k = va[: (len(va) // K) * K].view(-1, K)

    for s in range(steps):
        ix = torch.randint(0, len(tr_k), (bs,))
        xb = tr_k[ix].to(dev)
        opt.zero_grad(set_to_none=True)
        _, _, loss, _ = ae(xb)
        loss.backward()
        opt.step()

    ae.eval()
    with torch.no_grad():
        val_accs, val_losses = [], []
        for i in range(0, min(len(va_k), 4096), bs):
            xb = va_k[i : i + bs].to(dev)
            _, _, vl, va_acc = ae(xb)
            val_losses.append(float(vl.item()))
            val_accs.append(float(va_acc.item()))
    calm_acc = sum(val_accs) / max(1, len(val_accs))
    calm_loss = sum(val_losses) / max(1, len(val_losses))

    # 2. H-Net Entropy-Dynamic Chunking Compression Rate on WT-103 test tokens (unigram/bigram surprisal boundary)
    te_np = te[:200_000].numpy()
    counts = torch.bincount(tr[:1_000_000], minlength=V).float()
    probs = (counts + 1.0) / (counts.sum() + V)
    surprisal = -torch.log2(probs)
    te_surp = surprisal[torch.from_numpy(te_np)]
    # Start a new dynamic chunk whenever token surprisal exceeds threshold OR chunk hits max_len=8
    chunk_lens = []
    cur = 0
    thresh = float(torch.quantile(te_surp, 0.72).item())
    for s_val in te_surp.tolist():
        cur += 1
        if s_val >= thresh or cur >= 8:
            chunk_lens.append(cur)
            cur = 0
    if cur > 0:
        chunk_lens.append(cur)
    mean_chunk = len(te_np) / max(1, len(chunk_lens))

    out = {
        "arm": "t2_calm_hnet_probe",
        "calm_k": K,
        "calm_steps": steps,
        "calm_val_recon_acc": round(calm_acc * 100.0, 2),
        "calm_val_nll": round(calm_loss, 4),
        "calm_step_reduction": f"{K}x",
        "hnet_entropy_thresh_bits": round(thresh, 2),
        "hnet_mean_chunk_tokens": round(mean_chunk, 2),
        "hnet_seq_compression_pct": round((1.0 - 1.0 / max(1.0, mean_chunk)) * 100.0, 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"  [CALM K={K}] val exact-token recon acc = {out['calm_val_recon_acc']}% (NLL={out['calm_val_nll']})")
    print(f"  [H-Net Entropy Chunking] mean chunk = {out['hnet_mean_chunk_tokens']} tok -> {out['hnet_seq_compression_pct']}% shorter sequences!")
    return out


def main() -> None:
    ap = argparse.ArgumentParser("WaveletLM 2025-2026 Efficiency Ablation Suite")
    ap.add_argument("--track", choices=["1", "2", "both"], required=True)
    ap.add_argument("--resume", type=str, default="", help="Track 1: pretrained 73M Mini best_model.pt")
    ap.add_argument("--rosie-dreams", type=str, default="", help="Track 1: Rosie TPT dreams JSONL path")
    ap.add_argument("--preset", choices=["micro", "mini", "small"], default="mini")
    ap.add_argument("--dataset", default="curriculum")
    ap.add_argument("--tokens", type=int, default=20_000_000)
    ap.add_argument("--t1-steps", type=int, default=600, help="Warm-start adaptation steps per Track 1 arm (~10-15 min on A40)")
    ap.add_argument("--mbs", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--amp-dtype", default="bf16")
    ap.add_argument("--superbpe-merges", type=int, default=4096)
    ap.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    args = ap.parse_args()

    results: List[Dict[str, Any]] = []
    sbpe_cache = str(ROOT / ".cache" / f"superbpe_{args.dataset}_{args.superbpe_merges}.json")
    common = [
        "--preset", args.preset,
        "--dataset", args.dataset,
        "--max-train-tokens", str(args.tokens),
        "--deltanet",
        "--amp-dtype", args.amp_dtype,
        "--mbs", str(args.mbs),
        "--grad-accum", str(args.grad_accum),
        "--block-size", "256",
        "--epochs", "1",
    ]

    if args.track in ("1", "both"):
        if not args.resume and not args.dry_run:
            raise SystemExit("Track 1 requires --resume <path/to/best_model.pt>")
        t1_base = common + [
            "--resume", args.resume or "<MINI_CKPT>",
            "--optimizer", "Muon",
            "--lr", "0.005",
            "--muon-adamw-lr", "0.0003",
            "--max-steps", str(args.t1_steps),
            "--eval-interval", str(max(100, args.t1_steps // 3)),
        ]
        results.append(_run_train_arm("t1_engram_gate", t1_base + ["--engram", "--engram-layers", "1,2"], args.dry_run))
        results.append(_run_train_arm("t1_looped_depth", t1_base + ["--loop-start", "3", "--loop-end", "7", "--loop-steps", "2", "--loop-random-train"], args.dry_run))
        results.append(_run_train_arm("t1_superbpe_expand", t1_base + ["--superbpe", sbpe_cache, "--train-superbpe", str(args.superbpe_merges)], args.dry_run))
        if args.rosie_dreams:
            results.append(_run_train_arm("t1_rosie_tpt", t1_base + ["--synthetic-mix", args.rosie_dreams, "--synthetic-ratio", "0.33"], args.dry_run))

    if args.track in ("2", "both"):
        results.append(_run_train_arm("t2_adagrad_base", common + ["--optimizer", "Adagrad"], args.dry_run))
        results.append(_run_train_arm("t2_muon", common + ["--optimizer", "Muon"], args.dry_run))
        results.append(_run_train_arm("t2_superbpe_muon", common + ["--optimizer", "Muon", "--superbpe", sbpe_cache, "--train-superbpe", str(args.superbpe_merges)], args.dry_run))
        results.append(_run_train_arm("t2_engram_muon", common + ["--optimizer", "Muon", "--engram", "--engram-layers", "1,2"], args.dry_run))
        results.append(_run_train_arm("t2_looped_muon", common + ["--optimizer", "Muon", "--loop-start", "3", "--loop-end", "7", "--loop-steps", "2", "--loop-random-train"], args.dry_run))
        results.append(run_calm_hnet_probe(dry_run=args.dry_run))

    out_path = ROOT / "logs" / f"efficiency_ablations_track{args.track}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n" + "=" * 92)
    print(f"[DONE] Saved summary -> {out_path}")
    for r in results:
        bpb = r.get("test_bpb_sw", r.get("calm_val_recon_acc", "-"))
        print(f"  {r['arm']:<22} | metric={bpb} | elapsed={r.get('elapsed_min', r.get('wall_s', '-'))}")
    print("=" * 92)


if __name__ == "__main__":
    main()
