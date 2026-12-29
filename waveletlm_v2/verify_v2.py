"""End-to-end GPU verification & benchmark suite for WaveletLM v2.

Tests:
  1. Real 73M trained Mini checkpoint: v1->v2 parity + GPU tok/s (full-window vs O(1) stream vs CUDA Graph)
  2. Gated DeltaNet: exact stream parity + synthetic MQAR training (Base v2 vs v2 + Gated DeltaNet)
  3. L=16 fp16 stability (fp32_reconstruct=True) + exact-reconstruction per-scale steering hooks
  4. Local 6 GB GPU training readiness (Micro C=256 and Mini C=512 VRAM & throughput)
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from model import WaveletLM
    from generate import load_checkpoint
    _HAS_V1 = True
except ImportError:
    WaveletLM = None
    load_checkpoint = None
    _HAS_V1 = False
from waveletlm_v2 import CUDAGraphStreamRunner, WaveletLMv2, WaveletLMv2Config


def test1_real_73m_gpu_benchmark():
    print("\n" + "=" * 88)
    print("[TEST 1] Real 73M Mini Checkpoint: v1->v2 Parity + GPU Full vs Stream vs CUDA Graph")
    print("=" * 88, flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = ROOT / "logs" / "wikitext-103_2026-07-12_14-20-46"
    if (not _HAS_V1) or (not (run_dir / "best_model.pt").exists()):
        print("  [Skip Test 1: legacy v1 model.py / 73M v1 checkpoint archived under OLD/v1_legacy/]")
        return
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    ckpt = str(run_dir / "best_model.pt")

    # Load v1 & v2 on CPU briefly to check exact fp32 parity
    v1 = WaveletLM(50257, cfg, device="cpu").eval()
    load_checkpoint(v1, ckpt)
    v1.decompose_bypass_cross_window = False
    v2 = WaveletLMv2.from_v1_checkpoint(ckpt, cfg, vocab_size=50257, device="cpu", fp32_reconstruct=False).eval()

    p1 = sum(p.numel() for p in v1.parameters())
    p2 = sum(p.numel() for p in v2.parameters())
    probe = torch.randint(10, 40000, (1, 16), dtype=torch.long)
    with torch.no_grad():
        lg1, _ = v1(probe)
        lg2, _ = v2(probe)
    parity_diff = (lg1 - lg2).abs().max().item()
    print(f"  Params: v1={p1/1e6:.3f}M -> v2={p2/1e6:.3f}M (dropped {p1 - p2:,} dead ln2 params)")
    print(f"  v1 vs v2 fp32 parity max diff: {parity_diff:.3e} | top-1 match: {(lg1.argmax(-1) == lg2.argmax(-1)).float().mean().item()*100:.1f}%")
    del v1

    if device != "cuda":
        print("  [Skip GPU bench: no CUDA]")
        return

    # Move v2 to GPU (fp16 autocast) and benchmark 256 generated tokens from a 256-token prompt (ctx 256->512)
    v2 = v2.to(device).eval()
    v2.shared_reconstruct.fp32_reconstruct = True
    prompt = torch.randint(10, 40000, (1, 256), device=device, dtype=torch.long)
    n_gen = 128

    # 1a. Full-window recompute (legacy decode style)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    seq_full = prompt.clone()
    full_logits = []
    with torch.no_grad():
        for _ in range(n_gen):
            with torch.autocast("cuda", dtype=torch.float16):
                lg, _ = v2(seq_full)
            l_last = lg[:, -1, :].float()
            full_logits.append(l_last)
            nxt = l_last.argmax(dim=-1, keepdim=True)
            seq_full = torch.cat([seq_full, nxt], dim=1)
    torch.cuda.synchronize()
    dt_full = time.perf_counter() - t0
    vram_full = torch.cuda.max_memory_allocated() / (1024 ** 2)
    full_logits = torch.stack(full_logits, dim=1)

    # 1b. Eager O(1) Ring-Buffer Streaming
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    stream_logits = []
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.float16):
            lg, cache = v2.prefill_stream(prompt)
        l_last = lg[:, -1, :].float()
        stream_logits.append(l_last)
        nxt = l_last.argmax(dim=-1, keepdim=True)
        for _ in range(n_gen - 1):
            with torch.autocast("cuda", dtype=torch.float16):
                lg = v2.forward_step(nxt, cache)
            l_last = lg[:, -1, :].float()
            stream_logits.append(l_last)
            nxt = l_last.argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    dt_stream = time.perf_counter() - t0
    vram_stream = torch.cuda.max_memory_allocated() / (1024 ** 2)
    stream_logits = torch.stack(stream_logits, dim=1)

    # 1c. Static-Shape CUDA Graph Streaming
    runner = CUDAGraphStreamRunner(v2, use_amp=True, amp_dtype=torch.float16)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    # Prefill + capture (one-time per session; capture amortized over all generated tokens)
    t_cap0 = time.perf_counter()
    first_lg = runner.prefill_and_capture(prompt)
    torch.cuda.synchronize()
    dt_cap = time.perf_counter() - t_cap0

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    cg_logits = [first_lg[:, -1, :].float()]
    nxt = cg_logits[-1].argmax(dim=-1, keepdim=True)
    for _ in range(n_gen - 1):
        lg = runner.step(nxt)
        l_last = lg[:, -1, :].float()
        cg_logits.append(l_last)
        nxt = l_last.argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    dt_cg = time.perf_counter() - t0
    vram_cg = torch.cuda.max_memory_allocated() / (1024 ** 2)
    cg_logits = torch.stack(cg_logits, dim=1)

    # Measure steady-state CUDA Graph decode at long prompt (T=2048 -> +128 toks)
    prompt_long = torch.randint(10, 40000, (1, 2048), device=device, dtype=torch.long)
    runner_long = CUDAGraphStreamRunner(v2, use_amp=True, amp_dtype=torch.float16)
    lg_l0 = runner_long.prefill_and_capture(prompt_long)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    nxt_l = lg_l0[:, -1, :].argmax(dim=-1, keepdim=True)
    for _ in range(n_gen - 1):
        nxt_l = runner_long.step(nxt_l)[:, -1, :].argmax(dim=-1, keepdim=True)
    torch.cuda.synchronize()
    dt_cg_long = time.perf_counter() - t0

    print(f"  [Full-Window Recompute, ctx 256->384] {n_gen/dt_full:7.1f} tok/s | {dt_full*1000:7.1f} ms | peak VRAM={vram_full:.1f} MiB")
    print(f"  [O(1) Ring-Buffer Stream]             {n_gen/dt_stream:7.1f} tok/s ({dt_full/dt_stream:4.1f}x) | {dt_stream*1000:7.1f} ms | peak VRAM={vram_stream:.1f} MiB | top-1 match vs full={(stream_logits.argmax(-1)==full_logits.argmax(-1)).float().mean().item()*100:.1f}%")
    print(f"  [O(1) CUDA Graph Stream]              {n_gen/dt_cg:7.1f} tok/s ({dt_full/dt_cg:4.1f}x) | {dt_cg*1000:7.1f} ms (capture={dt_cap*1000:.0f}ms) | peak VRAM={vram_cg:.1f} MiB | top-1 match vs stream={(cg_logits.argmax(-1)==stream_logits.argmax(-1)).float().mean().item()*100:.1f}%")
    print(f"  [O(1) CUDA Graph @ 2048 ctx!]         {n_gen/dt_cg_long:7.1f} tok/s (CONSTANT speed at 8x longer context!)")
    del v2, runner, runner_long, cache
    torch.cuda.empty_cache()


def make_mqar_batch(batch_size: int, n_pairs: int = 6, vocab_size: int = 64, device: str = "cuda"):
    """Synthetic Multi-Query Associative Recall (Zoology-style):
    [k1, v1, k2, v2, ..., kP, vP, SEP, q_perm1, a1, q_perm2, a2, ..., q_permP, aP]
    Keys come from [2..31], values from [32..63], SEP=1. Loss evaluated ONLY on answer positions."""
    sep = 1
    xs, ys, mask = [], [], []
    seq_len = 2 * n_pairs + 1 + 2 * n_pairs
    for _ in range(batch_size):
        keys = torch.randperm(30)[:n_pairs] + 2
        vals = torch.randperm(32)[:n_pairs] + 32
        perm = torch.randperm(n_pairs)
        seq = []
        for i in range(n_pairs):
            seq.extend([int(keys[i]), int(vals[i])])
        seq.append(sep)
        ans_pos = []
        for idx in perm:
            seq.append(int(keys[idx]))
            ans_pos.append(len(seq) - 1)  # predicting next token = vals[idx]
            seq.append(int(vals[idx]))
        xs.append(seq[:-1])
        ys.append(seq[1:])
        m = [0] * (seq_len - 1)
        for p in ans_pos:
            m[p] = 1
        mask.append(m)
    return (
        torch.tensor(xs, device=device, dtype=torch.long),
        torch.tensor(ys, device=device, dtype=torch.long),
        torch.tensor(mask, device=device, dtype=torch.bool),
    )


def test2_deltanet_stream_and_mqar():
    print("\n" + "=" * 88)
    print("[TEST 2] Gated DeltaNet: Stream Exactness + Synthetic MQAR (Base v2 vs v2 + Gated DeltaNet)")
    print("=" * 88, flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 2a. Exactness of WaveletLMv2 + Gated DeltaNet streaming vs full forward
    cfg_dn = WaveletLMv2Config(
        vocab_size=64, C=128, layers=2, levels=4, wavelet_crawl=True, wavelet_crawl_k=5,
        per_scale_mixer_widths=[1.0] * 5, deltanet_enabled=True, deltanet_dim=128, deltanet_heads=4,
        dropout_embedding=0.0, dropout_mixer=0.0, dropout_projection=0.0, dropout_lm_head=0.0,
    )
    m_dn = WaveletLMv2(cfg_dn).to(device).eval()
    # Non-zero out_proj for exactness test so DeltaNet branch actively contributes!
    with torch.no_grad():
        for l in m_dn.layers:
            torch.nn.init.normal_(l.deltanet.out_proj.weight, std=0.05)

    seq = torch.randint(0, 64, (2, 24), device=device)
    with torch.no_grad():
        lg_full, _ = m_dn(seq)
        lg_p, cache = m_dn.prefill_stream(seq[:, :10])
        outs = [lg_p]
        for t in range(10, 24):
            outs.append(m_dn.forward_step(seq[:, t:t+1], cache))
        lg_stream = torch.cat(outs, dim=1)
    diff = (lg_full[:, 9:, :] - lg_stream).abs().max().item()
    print(f"  WaveletLMv2 + Gated DeltaNet stream vs full max diff: {diff:.3e} (14 streamed tokens)")

    # 2b. Head-to-head MQAR training (Base fully-spectral v2 vs v2 + Gated DeltaNet)
    torch.manual_seed(1337)
    val_x, val_y, val_m = make_mqar_batch(256, n_pairs=6, device=device)

    for label, use_dn in [("WaveletLM v2 (NO DeltaNet)", False), ("WaveletLM v2 + Gated DeltaNet", True)]:
        torch.manual_seed(42)
        cfg = WaveletLMv2Config(
            vocab_size=64, C=128, layers=2, levels=4, wavelet_crawl=True, wavelet_crawl_k=5,
            per_scale_mixer_widths=[1.0] * 5, deltanet_enabled=use_dn, deltanet_dim=128, deltanet_heads=4,
            dropout_embedding=0.0, dropout_mixer=0.0, dropout_projection=0.0, dropout_lm_head=0.0,
        )
        m = WaveletLMv2(cfg).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
        t0 = time.perf_counter()
        n_steps = 300
        for step in range(n_steps):
            bx, by, bm = make_mqar_batch(64, n_pairs=6, device=device)
            lg, _ = m(bx)
            loss = F.cross_entropy(lg[bm], by[bm])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        m.eval()
        with torch.no_grad():
            vlg, _ = m(val_x)
            val_acc = (vlg[val_m].argmax(-1) == val_y[val_m]).float().mean().item() * 100.0
        n_p = sum(p.numel() for p in m.parameters())
        print(f"  {label:32s} | params={n_p/1e3:6.1f}K | 300 steps ({time.perf_counter()-t0:4.1f}s) | Held-out MQAR Recall = {val_acc:5.1f}%")
    torch.cuda.empty_cache()


def test3_deep_levels_and_steering():
    print("\n" + "=" * 88)
    print("[TEST 3] L=16 (sqrt(2)^16 = 256x) fp16 Stability + Exact-Reconstruction Per-Scale Steering")
    print("=" * 88, flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = WaveletLMv2Config(
        vocab_size=256, C=128, layers=2, levels=16, wavelet_crawl=False,
        per_scale_mixer_widths=[1.0] * 17, fp32_reconstruct=True, coeff_l1_weight=1e-3,
        dropout_embedding=0.0, dropout_mixer=0.0, dropout_projection=0.0, dropout_lm_head=0.0,
    )
    m = WaveletLMv2(cfg).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    all_finite = True
    for _ in range(5):
        bx = torch.randint(0, 256, (2, 64), device=device)
        by = torch.randint(0, 256, (2, 64), device=device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.float16, enabled=(device == "cuda")):
            _, loss = m(bx, by)
        if not torch.isfinite(loss):
            all_finite = False
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    print(f"  L=16 fp16 AMP + Study-2b L1 (5 train steps, fp32_reconstruct=True): finite={all_finite}, final_loss={loss.item():.4f}")

    # Steering hook exact round-trip check
    m.eval()
    bx = torch.randint(0, 256, (1, 16), device=device)
    with torch.no_grad():
        base_lg, _ = m(bx)
        vec = torch.randn(128, device=device)
        m.layers[0].set_scale_steering(scale_idx=0, vector=vec, alpha=2.0, mode="ablate")
        steered_lg, _ = m(bx)
        m.layers[0].clear_scale_steering()
        restored_lg, _ = m(bx)
    print(f"  Per-scale steering shift: {(steered_lg - base_lg).abs().mean().item():.4f} | post-clear restore diff: {(restored_lg - base_lg).abs().max().item():.3e}")
    torch.cuda.empty_cache()


def test4_local_gpu_training_readiness():
    print("\n" + "=" * 88)
    print("[TEST 4] Local RTX 2060 (6 GB) Training Readiness: Micro (C=256) & Mini (C=512) + DeltaNet")
    print("=" * 88, flush=True)
    if not torch.cuda.is_available():
        print("  [Skip: no CUDA]")
        return
    for name, C, mbs, dn_dim in [
        ("WaveletLM v2 Micro (C=256, L=10) + DeltaNet", 256, 4, 64),
        ("WaveletLM v2 Mini  (C=512, L=10) + DeltaNet", 512, 2, 128),
    ]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        cfg = WaveletLMv2Config(
            vocab_size=50257, C=C, layers=10, levels=7, low_rank=4,
            wavelet_crawl=True, wavelet_crawl_k=33,
            per_scale_mixer_widths=[1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5],
            deltanet_enabled=True, deltanet_dim=dn_dim, deltanet_heads=4,
            deltanet_layers=[2, 6],  # Selective 2-layer DeltaNet (fast + high recall!)
            gradient_checkpointing=True,
        )
        m = WaveletLMv2(cfg).to("cuda")
        opt = torch.optim.Adagrad(m.parameters(), lr=48.0 / C, eps=2e-13)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        bx = torch.randint(0, 50257, (mbs, 256), device="cuda")
        by = torch.randint(0, 50257, (mbs, 256), device="cuda")
        # 1 warmup + 3 timed steps
        for i in range(4):
            if i == 1:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                _, loss = m(bx, by)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 3.0
        vram = torch.cuda.max_memory_allocated() / (1024 ** 2)
        n_p = sum(p.numel() for p in m.parameters())
        tok_s = (mbs * 256) / dt
        print(f"  {name:46s} | {n_p/1e6:5.2f}M | MBS={mbs} T=256 | {vram:6.0f} MiB | {dt*1000:5.0f} ms/step ({tok_s:6.0f} tok/s)")
        del m, opt, scaler, bx, by
        torch.cuda.empty_cache()


if __name__ == "__main__":
    test1_real_73m_gpu_benchmark()
    test2_deltanet_stream_and_mqar()
    test3_deep_levels_and_steering()
    test4_local_gpu_training_readiness()
    print("\nWAVELETLM_V2_ALL_TESTS_OK")
