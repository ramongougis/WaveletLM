# WaveletLM — Future Plans & v2 Revival Roadmap

> **Status:** Parked cleanly while prioritizing `ocv` (Objective Concept Vectors) and `pkmedit` (Product-Key Memory Knowledge Editing Decks).  
> **Audit Date:** 2026-12-21 (comprehensive read-only forensic review of `model.py`, `train.py`, `generate.py`, `tools/cross_eval.py`, and `README.md`).

---

## 1. What Stands Validated (Keep & Build On)

1. **Fully Spectral Core Works Without MLPs or Projections:** Removing the MLP (`mlp_expansion=0`, 62.7% of params) tied the 669M MLP headline at 249.6M (`0.9884` vs `0.9894` BPB), and removing per-layer `proj_out` (`skip_proj_out=true`) improved C=1024 further to **`0.9805` sliding BPB** (`239.1M`, 5 ep). WaveletLM Mini (`72.9M`, 40 ep) reached **`0.9797` sliding BPB** (`1,252 MiB` inference VRAM), and Medium (`893M`, 5 ep) reached **`0.9597` BPB** — all at a tiny `256`-token training window.
2. **Graceful Linear Length Generalization:** Zero positional embeddings let a `256`-trained checkpoint evaluate out to **`65,536` tokens** (`+1.9%` BPB over `256`, `0.8 MiB/token` linear VRAM, rising tok/s).
3. **Privileged Scale Axis (Exact Invertible Interpretability):** Study 2–3 proved the **scale axis is genuinely privileged and exactly invertible** (`r = 0.997` weight-readable gain profile, zero-reconstruction-error causal band ablation, shift-equivariant decomposition, and surprise-spectrum decomposition across timescales), while honestly falsifying native channel-axis privilege (`FastICA` beats native channels up to `17×`).
4. **Evaluation-Units Errata (2026-07-20) Confirmed Correct:** Converting subword PPLs to canonical word-level PPL (`20.04 → 33.5` on WT-103 via $r=1.1713$; `27.40 → 79.1` on PG-19 via $r=1.3202$) is mathematically exact and matches the Megatron-LM / Rae et al. standard; all BPB numbers remain untouched and tokenizer-immune.

---

## 2. Exact Technical Issues Diagnosed in v1 (Fix First in v2)

| # | Issue | Location | Fix for WaveletLM v2 |
| :-: | :--- | :--- | :--- |
| **1** | **Zero In-Context Associative Recall (`~0` nats induction lift, rank `25K/50K`)** | Core LTI lifting mixer + vanilla Katharopoulos `cumsum` AMB (`model.py:2890–2896`) | Replace additive `cumsum` AMB with **Gated DeltaNet** (decay + delta-rule erasure) **or** a **1:7 sliding/full attention hybrid** (Jamba / Nemotron-H style). This single wall is why rare proper nouns inflate PPL despite fluent local prose. |
| **2** | **`fp16` `65,504` Overflow Cliffs + `Adagrad` Fragility** | `LiftingWaveletReconstruct` (`model.py:849–856` multiplies by $\sqrt{2}^L = 2^{L/2}$ across levels) + `train.py` fp16 autocast | Switch to **`bf16` + fp32 optimizer state (`AdamW` or `Muon`)**. Eliminates every `65,504` overflow NaN (untied lifting, `block_size=2048`, `PP1` 18-level `76,239`, `MOEA`, `AMB`). |
| **3** | **4,923-Line Ablation Bloat & Dead Arithmetic** | `model.py` (`4,923` lines; vestigial `ln2` & `beta` still run when MLP is off) | Rewrite `WaveletLM v2` as a **clean ~400-line core** containing *only* the proven winners: causal lifting (`K=33` crawl, `skip_proj_out=true`, `no-MLP`), per-scale SwiGLU mixer, decompose-bypass, and the chosen recall branch. |
| **4** | **Self-Inflicted WikiText-103 Protocol Handicap** | `train.py:383–401` (`"\n\n"` row join + raw `@-@` markup → `287,644` tokens vs. Megatron's detokenized `~270,847`); `train.py:812` drops final partial `< T` tail window | Train & evaluate a detokenized WT-103 arm using `tools/cross_eval.py`'s Megatron detokenizer, and include the trailing partial window (`end_loc = eval_len - 1`) for 100% test-set coverage. |
| **5** | **Undecimated `O(T · S · C)` Training Memory Wall** | `model.py` à-trous stack (`block_size=2048` hit 62 GB at C=1024) | Implement **coarse-scale decimation** (keep fine scales undecimated for sharp lags; decimate coarse scales $s \ge 4$ where the crawl probe showed broad smoothing) so long-context training (`4K–16K`) scales at $O(T)$. |

---

## 3. Recommended Revival Order (Post-Grant / High-Compute Phase)

1. **Step 1 — Clean `WaveletLM v2` Core (`~400` lines, `bf16`, `AdamW/Muon`):** Reproduce Mini (`73M`) & Small (`239M`) on detokenized WikiText-103 + FineWeb/Pile at `block_size=1024–2048` without a single fp16 NaN.
2. **Step 2 — Solve In-Context Recall (`MQAR` + Induction Probe):** Benchmark two clean recall upgrades head-to-head on `WaveletLM v2`:
   - **Arm A (Pure Subquadratic):** Parallel **Gated DeltaNet** (decay + delta-rule state) replacing `AMB`.
   - **Arm B (1:7 Hybrid):** One causal attention layer every 7–8 spectral wavelet layers (testing whether `90%` wavelet + `10%` attention matches Transformer recall + PPL while keeping `0.8 MiB/tok` scaling and exact scale-axis interpretability).
3. **Step 3 — Safety & Interpretability Bridge (`OCV` + `PKMedit` on `WaveletLM v2`):**
   - Test **per-scale `OCV` behavioral steering** (steering *only* coarse scales `s0–s2` where the surprise spectrum showed semantics/boundaries live, leaving fine orthographic scales `s5–s7` untouched!) and **explicit L1 coefficient-basis coaxing** (measuring the ICA-ratio vs. BPB frontier).
   - Test mounting **`PKMDeck` factual memory** on `WaveletLM v2`'s invertible scale bands!
