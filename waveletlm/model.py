"""WaveletLM v2 — Lean Fully-Spectral Core (~400 lines).

Strips dead `ln2` / `zeros_like` compute and retired ablation branches from legacy `model.py`
(which remains untouched for archival checkpoints), while making every Phase 1 & Phase 2
breakthrough first-class:
  1. Exact causal depthwise `F.conv1d` K=33 wavelet crawl (2x+ faster, zero slice loop).
  2. `fp32`-guarded `LiftingWaveletReconstructV2` eliminating the sqrt(2)^L fp16 overflow cliff
     at deeper `levels` while keeping Adagrad/fp16 stability intact (respecting CLAUDE.md Rule #7).
  3. Optional attention-free, MLP-free `GatedDeltaNetBranch` for in-context KV recall
     (O(T) training, O(1) streaming state).
  4. First-class bit-exact O(1) ring-buffer streaming (`prefill_stream` / `forward_step`) +
     static-shape `CUDAGraphStreamRunner` for zero-overhead single-stream GPU decode.
  5. Exact-reconstruction per-scale steering hooks (`set_scale_steering`) + Study 2b explicit
     coefficient-L1 sparsity auxiliary loss (`coeff_l1_weight`).
  6. Zero-retrain weight importer `WaveletLMv2.from_v1_checkpoint()` loading any shipping v1
     fully-spectral Mini/Small/Medium checkpoint directly into v2!
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from waveletlm.deltanet import GatedDeltaNetBranch


@dataclass
class WaveletLMv2Config:
    vocab_size: int = 50257
    C: int = 512
    layers: int = 10
    levels: int = 7
    low_rank: int = 4
    wavelet_crawl: bool = True
    wavelet_crawl_k: int = 33
    lifting_hidden_mult: int = 1
    lifting_dropout: float = 0.0
    per_scale_mixer_widths: Optional[List[float]] = field(
        default_factory=lambda: [1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5]
    )
    cross_scale_gating: bool = True
    decompose_bypass: bool = True
    per_layer_embedding: bool = True
    learned_residual: bool = True
    wavelet_decomp_norm: bool = True
    wavelet_recon_norm: bool = True
    tie_embedding_to_lm_head: bool = True
    fp32_reconstruct: bool = True
    # Optional attention-free Gated DeltaNet associative recall branch
    deltanet_enabled: bool = False
    deltanet_dim: int = 128
    deltanet_heads: int = 4
    deltanet_layers: Optional[List[int]] = None  # None = all layers when enabled
    # Optional DeepSeek-Engram-style O(1) conditional memory lookup + zero-init residual gate
    engram_enabled: bool = False
    engram_dim: int = 64
    engram_vocab_buckets: int = 65536
    engram_layers: Optional[List[int]] = None  # None -> default early layers [1, 2]
    # Optional Zero-Init Salience-Weighted Multi-Scale decompose_bypass (O(T) train, O(1) stream, 0 attention!)
    salience_bypass: bool = False
    # Optional Recurrent Depth / Looped Wavelet Depth (zero-init loop gate for warm-start!)
    loop_start: int = -1
    loop_end: int = -1
    loop_steps: int = 1
    loop_random_train: bool = False
    # Dropouts & Study 2b L1 sparsity
    dropout_embedding: float = 0.18
    dropout_mixer: float = 0.09
    dropout_projection: float = 0.09
    dropout_lm_head: float = 0.216
    coeff_l1_weight: float = 0.0
    gradient_checkpointing: bool = False

    @classmethod
    def from_v1_config(cls, cfg: dict, vocab_size: int = 50257) -> "WaveletLMv2Config":
        return cls(
            vocab_size=vocab_size,
            C=int(cfg["C"]),
            layers=int(cfg["layers"]),
            levels=int(cfg["levels"]),
            low_rank=int(cfg.get("low_rank", 4)),
            wavelet_crawl=bool(cfg.get("wavelet_crawl", True)),
            wavelet_crawl_k=int(cfg.get("wavelet_crawl_k", 33)),
            lifting_hidden_mult=int(cfg.get("lifting_hidden_mult", 1)),
            lifting_dropout=float(cfg.get("lifting_dropout", 0.0)),
            per_scale_mixer_widths=cfg.get("per_scale_mixer_widths", None),
            cross_scale_gating=bool(cfg.get("cross_scale_gating", True)),
            decompose_bypass=bool(cfg.get("decompose_bypass", True)),
            per_layer_embedding=bool(cfg.get("per_layer_embedding", True)),
            learned_residual=bool(cfg.get("learned_residual", True)),
            wavelet_decomp_norm=bool(cfg.get("wavelet_decomp_norm", True)),
            wavelet_recon_norm=bool(cfg.get("wavelet_recon_norm", True)),
            tie_embedding_to_lm_head=bool(cfg.get("tie_embedding_to_lm_head", True)),
            dropout_embedding=float(cfg.get("dropout_embedding", 0.0)),
            dropout_mixer=float(cfg.get("dropout_mixer", 0.0)),
            dropout_projection=float(cfg.get("dropout_projection", 0.0)),
            dropout_lm_head=float(cfg.get("dropout_lm_head", 0.0)),
            coeff_l1_weight=float(cfg.get("coefficient_l1_weight", 0.0)),
            gradient_checkpointing=bool(cfg.get("gradient_checkpointing", False)),
        )


class LiftingWaveletDecomposeV2(nn.Module):
    """Causal à-trous lifting wavelet with exact depthwise conv1d crawl + O(1) ring step."""

    def __init__(self, levels: int, C: int, hidden_mult: int = 1, dropout: float = 0.0,
                 wavelet_crawl: bool = True, wavelet_crawl_k: int = 33):
        super().__init__()
        self.levels = levels
        self.C = C
        self.inv_sqrt2 = 0.7071067811865476
        self.dilations = [1 << l for l in range(levels)]
        self.wavelet_crawl = wavelet_crawl
        self.wavelet_crawl_k = wavelet_crawl_k

        if wavelet_crawl:
            if wavelet_crawl_k % 2 != 1:
                raise ValueError(f"wavelet_crawl_k must be odd, got {wavelet_crawl_k}")
            half = wavelet_crawl_k // 2
            self._crawl_offsets: List[List[int]] = []
            base_idxs: List[int] = []
            for l in range(levels):
                d = self.dilations[l]
                start = max(1, d - half)
                offs = list(range(start, start + wavelet_crawl_k))
                self._crawl_offsets.append(offs)
                base_idxs.append(offs.index(d))
            self.dilation_logits = nn.Parameter(torch.zeros(levels, wavelet_crawl_k))
            with torch.no_grad():
                for l, bi in enumerate(base_idxs):
                    self.dilation_logits.data[l, bi] = 5.0
            # Pre-register offset tensors for CUDA-graph-safe integer indexing
            for l, offs in enumerate(self._crawl_offsets):
                self.register_buffer(f"_offs_{l}", torch.tensor(offs, dtype=torch.long), persistent=False)

        hdim = C * hidden_mult
        self.predict_nets = nn.ModuleList()
        self.update_nets = nn.ModuleList()
        for _ in range(levels):
            p = nn.Sequential(nn.Linear(C, hdim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hdim, C))
            u = nn.Sequential(nn.Linear(C, hdim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hdim, C))
            with torch.no_grad():
                nn.init.eye_(p[0].weight); nn.init.zeros_(p[0].bias)
                nn.init.eye_(p[3].weight); nn.init.zeros_(p[3].bias)
                nn.init.eye_(u[0].weight); nn.init.zeros_(u[0].bias)
                u[3].weight.copy_(0.5 * torch.eye(C)); nn.init.zeros_(u[3].bias)
            self.predict_nets.append(p)
            self.update_nets.append(u)

    def max_lags(self) -> List[int]:
        if self.wavelet_crawl:
            return [offs[-1] for offs in self._crawl_offsets]
        return list(self.dilations)

    def _crawl_odd(self, cur: torch.Tensor, level: int) -> torch.Tensor:
        T = cur.shape[1]
        if self.wavelet_crawl:
            offs = self._crawl_offsets[level]
            min_d, max_d = offs[0], offs[-1]
            K = self.wavelet_crawl_k
            w = F.softmax(self.dilation_logits[level], dim=0).to(cur.dtype)
            x_ct = cur.transpose(1, 2)
            pad = F.pad(x_ct, (max_d, 0))[:, :, :T + max_d - min_d]
            k_w = w.flip(0).view(1, 1, K).expand(self.C, 1, K)
            return F.conv1d(pad, k_w, groups=self.C).transpose(1, 2)
        d = self.dilations[level]
        return F.pad(cur, (0, 0, d, 0))[:, :-d, :]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        details: List[torch.Tensor] = []
        cur = x
        for l in range(self.levels):
            odd = self._crawl_odd(cur, l)
            det = (odd - self.predict_nets[l](cur)) * self.inv_sqrt2
            cur = (cur + self.update_nets[l](det)) * self.inv_sqrt2
            details.append(det)
        return cur, details

    def forward_prefill(self, x: torch.Tensor):
        B, T, C = x.shape
        details: List[torch.Tensor] = []
        rings: List[torch.Tensor] = []
        cur = x
        for l in range(self.levels):
            md = self._crawl_offsets[l][-1] if self.wavelet_crawl else self.dilations[l]
            # Ring stored in chronological order [oldest..newest] for CUDA-graph-friendly shift-free
            # OR circular ptr; here we use a contiguous sliding window [B, md, C] where index
            # `md - lag` ALWAYS holds `cur[t - lag]` — zero Python ptr state inside CUDA graphs!
            ring = torch.zeros(B, md, C, device=cur.device, dtype=cur.dtype)
            take = min(T, md)
            if take > 0:
                ring[:, md - take:, :] = cur[:, T - take:, :]
            rings.append(ring)

            odd = self._crawl_odd(cur, l)
            det = (odd - self.predict_nets[l](cur)) * self.inv_sqrt2
            cur = (cur + self.update_nets[l](det)) * self.inv_sqrt2
            details.append(det)
        return cur, details, rings

    def forward_step(self, x_t: torch.Tensor, rings: List[torch.Tensor]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """CUDA-graph-safe O(1) lifting step on x_t [B, 1, C].
        Each ring [B, md, C] is maintained chronologically so lag `o` is ALWAYS at `md - o`
        (no Python pointer mutation -> 100% static tensor ops inside a captured CUDA Graph!)."""
        details: List[torch.Tensor] = []
        cur = x_t
        for l in range(self.levels):
            ring = rings[l]
            md = ring.shape[1]
            if self.wavelet_crawl:
                offs = self._crawl_offsets[l]
                min_d = offs[0]
                K = self.wavelet_crawl_k
                # Contiguous slice covering lags [max_d .. min_d] == indices [0 .. K-1]
                # index 0 = lag max_d, index K-1 = lag min_d -> weights.flip(0)!
                w = F.softmax(self.dilation_logits[l], dim=0).flip(0).to(cur.dtype)
                window = ring[:, :K, :]  # [B, K, C] contiguous — zero gather!
                odd = torch.einsum("k,bkc->bc", w, window).unsqueeze(1)
            else:
                odd = ring[:, 0:1, :]    # md == dilation, so index 0 is exact lag d!

            # Shift ring left by 1 and write current token at tail (in-place, graph-safe)
            if md > 1:
                ring[:, :-1, :].copy_(ring[:, 1:, :].clone())
            ring[:, -1:, :].copy_(cur)

            det = (odd - self.predict_nets[l](cur)) * self.inv_sqrt2
            cur = (cur + self.update_nets[l](det)) * self.inv_sqrt2
            details.append(det)
        return cur, details


class LiftingWaveletReconstructV2(nn.Module):
    """Exact inverse lifting cascade with optional fp32 guard preventing sqrt(2)^L fp16 overflow."""

    def __init__(self, decompose: LiftingWaveletDecomposeV2, fp32_reconstruct: bool = True):
        super().__init__()
        # Store shared decompose in a 1-tuple so PyTorch state_dict() does not
        # register a duplicate submodule alias for the shared lifting weights.
        self._decompose_ref = (decompose,)
        self.sqrt2 = 1.4142135623730951
        self.fp32_reconstruct = fp32_reconstruct

    @property
    def decompose(self) -> LiftingWaveletDecomposeV2:
        return self._decompose_ref[0]

    def forward(self, approx: torch.Tensor, details: List[torch.Tensor]) -> torch.Tensor:
        if self.fp32_reconstruct:
            orig_dtype = approx.dtype
            with torch.autocast(device_type=approx.device.type, enabled=False):
                cur = approx.float()
                for l in range(len(details) - 1, -1, -1):
                    det = details[l].float()
                    # Run shared update_net weights in fp32 without mutating stored params
                    u_net = self.decompose.update_nets[l]
                    h = F.linear(det, u_net[0].weight.float(), u_net[0].bias.float())
                    h = F.gelu(h)
                    upd = F.linear(h, u_net[3].weight.float(), u_net[3].bias.float())
                    cur = cur * self.sqrt2 - upd
            return cur.to(orig_dtype)
        cur = approx
        for l in range(len(details) - 1, -1, -1):
            cur = cur * self.sqrt2 - self.decompose.update_nets[l](details[l])
        return cur


class GatedSpectralMixerV2(nn.Module):
    """Per-scale SwiGLU spectral mixer with optional width bottleneck and rank-r residual."""

    def __init__(self, C: int, width: int, low_rank: int = 4):
        super().__init__()
        self.C = C
        self.width = width
        if width != C:
            self.proj_in = nn.Linear(C, width, bias=False)
            self.proj_out = nn.Linear(width, C, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.proj_in.weight, std=1.0 / math.sqrt(C))
                nn.init.normal_(self.proj_out.weight, std=1.0 / math.sqrt(width))
        else:
            self.proj_in = None
            self.proj_out = None

        self.mixer = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(width, width, bias=False)
        self.U = nn.Parameter(torch.empty(width, low_rank)) if low_rank > 0 else None
        self.V = nn.Parameter(torch.empty(width, low_rank)) if low_rank > 0 else None
        with torch.no_grad():
            self.mixer.weight.copy_(torch.eye(width) + torch.randn(width, width) * 1e-3)
            nn.init.normal_(self.gate.weight, std=0.02)
            if self.U is not None:
                nn.init.normal_(self.U, std=0.01)
                nn.init.normal_(self.V, std=0.01)

    def forward(self, x: torch.Tensor, gate_in: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.proj_in is not None:
            x = self.proj_in(x)
            if gate_in is not None:
                gate_in = self.proj_in(gate_in)
        gi = gate_in if gate_in is not None else x
        # Compute SwiGLU product in fp32 so large residual/gate_bias scales never overflow fp16 (65504),
        # while keeping the linear GEMMs in fast fp16 Tensor Cores.
        a = self.mixer(x)
        b = self.gate(gi)
        out = (a.float() * F.silu(b.float())).to(a.dtype)
        if self.U is not None:
            out = out + torch.matmul(torch.matmul(x, self.V), self.U.t())
        if self.proj_out is not None:
            out = self.proj_out(out)
        return out


class WaveletLMv2Block(nn.Module):
    """Fully-spectral v2 block: no dead ln2, no zeros_like, optional Gated DeltaNet + steering."""

    def __init__(self, cfg: WaveletLMv2Config, shared_lifting: LiftingWaveletDecomposeV2,
                 shared_reconstruct: LiftingWaveletReconstructV2, layer_idx: int):
        super().__init__()
        self.C = cfg.C
        self.levels = cfg.levels
        self.S = cfg.levels + 1
        self.layer_idx = layer_idx
        # Store shared lifting/reconstruct in 1-tuples so state_dict() only saves them ONCE
        # under `shared_lifting.*` instead of duplicating across all L blocks!
        self._lifting_ref = (shared_lifting,)
        self._reconstruct_ref = (shared_reconstruct,)

        self.ln1 = nn.LayerNorm(cfg.C)
        self.per_layer_embedding = cfg.per_layer_embedding
        if cfg.per_layer_embedding:
            self.embedding_residual_gamma = nn.Parameter(torch.full((cfg.C,), 0.1))

        self.decompose_bypass = cfg.decompose_bypass
        self.salience_bypass = bool(cfg.decompose_bypass and cfg.salience_bypass)
        if cfg.decompose_bypass:
            self.history_gains = nn.Parameter(torch.zeros(self.S, cfg.C))
            self.cross_layer_mix = nn.Linear(cfg.C, cfg.C, bias=False)
            with torch.no_grad():
                self.cross_layer_mix.weight.copy_(0.5 * torch.eye(cfg.C))
            if self.salience_bypass:
                # Zero-init linear salience scorer with bias = log(e - 1) so softplus(bias) == 1.0000
                # -> Step 0 is BIT-EXACT identical to uniform cumsum(x)/t for warm-start & stability!
                self.salience_proj = nn.Linear(cfg.C, self.S, bias=True)
                with torch.no_grad():
                    nn.init.zeros_(self.salience_proj.weight)
                    nn.init.constant_(self.salience_proj.bias, 0.541324854612918)

        self.wavelet_decomp_norm = cfg.wavelet_decomp_norm
        if cfg.wavelet_decomp_norm:
            self.decomp_norms = nn.ModuleList([nn.LayerNorm(cfg.C) for _ in range(self.S)])
        self.wavelet_recon_norm = cfg.wavelet_recon_norm
        if cfg.wavelet_recon_norm:
            self.recon_norms = nn.ModuleList([nn.LayerNorm(cfg.C) for _ in range(self.S)])

        self.cross_scale_gating = cfg.cross_scale_gating
        if cfg.cross_scale_gating:
            self.scale_routing = nn.Parameter(torch.eye(self.S))

        widths = (
            [max(1, int(cfg.C * w)) for w in cfg.per_scale_mixer_widths]
            if cfg.per_scale_mixer_widths is not None
            else [cfg.C] * self.S
        )
        if len(widths) != self.S:
            raise ValueError(f"per_scale_mixer_widths len {len(widths)} != S={self.S}")
        self.scale_mixers = nn.ModuleList([
            GatedSpectralMixerV2(cfg.C, widths[s], low_rank=cfg.low_rank) for s in range(self.S)
        ])
        self.scale_weights = nn.Parameter(torch.ones(self.S))
        self.dropout_mix = nn.Dropout(cfg.dropout_mixer)
        self.dropout_proj = nn.Dropout(cfg.dropout_projection)

        self.learned_residual = cfg.learned_residual
        if cfg.learned_residual:
            self.residual_alpha_spectral = nn.Parameter(torch.tensor(1.0))
            self.residual_alpha_out = nn.Parameter(torch.tensor(1.0))

        # Optional Gated DeltaNet associative branch
        use_dn = cfg.deltanet_enabled and (
            cfg.deltanet_layers is None or layer_idx in cfg.deltanet_layers
        )
        self.deltanet = (
            GatedDeltaNetBranch(cfg.C, dim=cfg.deltanet_dim, num_heads=cfg.deltanet_heads)
            if use_dn else None
        )

        # Optional DeepSeek-Engram-style O(1) conditional memory gate (ZERO-INIT for exact warm-start!)
        eg_layers = cfg.engram_layers if cfg.engram_layers is not None else [1, 2]
        self.engram_enabled = bool(cfg.engram_enabled and (layer_idx in eg_layers))
        if self.engram_enabled:
            self.engram_norm = nn.LayerNorm(cfg.engram_dim)
            self.engram_proj = nn.Linear(cfg.engram_dim, cfg.C, bias=False)
            self.engram_gate = nn.Linear(cfg.C, cfg.C, bias=True)
            self.engram_alpha = nn.Parameter(torch.zeros(1))
            with torch.no_grad():
                nn.init.normal_(self.engram_proj.weight, std=1.0 / math.sqrt(cfg.engram_dim))
                nn.init.zeros_(self.engram_gate.weight)
                nn.init.zeros_(self.engram_gate.bias)

        # Study 2b L1 aux & exact-reconstruction per-scale steering hooks
        self._l1_aux: Optional[torch.Tensor] = None
        self._coeff_l1_enabled = cfg.coeff_l1_weight > 0.0
        # Dict[scale_idx -> (unit_vec [C], alpha_float, mode 'add'|'ablate')]
        self._scale_steering: Dict[int, Tuple[torch.Tensor, float, str]] = {}

    @property
    def lifting(self) -> LiftingWaveletDecomposeV2:
        return self._lifting_ref[0]

    @property
    def reconstruct(self) -> LiftingWaveletReconstructV2:
        return self._reconstruct_ref[0]

    def set_scale_steering(self, scale_idx: int, vector: torch.Tensor, alpha: float = 1.0,
                           mode: str = "add") -> None:
        """Register an exact-reconstruction directional edit in wavelet coefficient space.
        mode='add': c_s <- c_s + alpha * v; mode='ablate': c_s <- c_s - alpha * (c_s . v) v."""
        v = F.normalize(vector.detach().float(), dim=-1)
        self._scale_steering[int(scale_idx)] = (v, float(alpha), mode)

    def clear_scale_steering(self) -> None:
        self._scale_steering.clear()

    def _spectral_body(self, x: torch.Tensor, approx: torch.Tensor, details: List[torch.Tensor],
                       gate_bias: Optional[torch.Tensor]) -> torch.Tensor:
        coeffs = torch.stack([approx] + details[::-1], dim=2)  # [B, T, S, C]
        if self.wavelet_decomp_norm:
            coeffs = torch.stack([self.decomp_norms[s](coeffs[:, :, s, :]) for s in range(self.S)], dim=2)

        if self._coeff_l1_enabled:
            self._l1_aux = coeffs.abs().mean()
        else:
            self._l1_aux = None

        if gate_bias is not None:
            coeffs = coeffs + gate_bias

        # Exact-reconstruction per-scale directional steering (zero SAE error)
        if self._scale_steering:
            c_list = list(coeffs.unbind(dim=2))
            for s_idx, (v, alpha, mode) in self._scale_steering.items():
                vt = v.to(device=coeffs.device, dtype=coeffs.dtype)
                if mode == "ablate":
                    proj = (c_list[s_idx] * vt).sum(dim=-1, keepdim=True) * vt
                    c_list[s_idx] = c_list[s_idx] - alpha * proj
                else:
                    c_list[s_idx] = c_list[s_idx] + alpha * vt
            coeffs = torch.stack(c_list, dim=2)

        routed = torch.einsum("rs,btsc->btrc", self.scale_routing, coeffs) if self.cross_scale_gating else None
        mixed = torch.stack([
            self.scale_mixers[s](coeffs[:, :, s, :], routed[:, :, s, :] if routed is not None else None)
            for s in range(self.S)
        ], dim=2)

        if self.wavelet_recon_norm:
            mixed = torch.stack([self.recon_norms[s](mixed[:, :, s, :]) for s in range(self.S)], dim=2)

        proc = [self.dropout_mix(mixed[:, :, s, :]) * self.scale_weights[s] for s in range(self.S)]
        recon = self.reconstruct(proc[0], proc[1:][::-1])

        if self.learned_residual:
            x = self.residual_alpha_out * (self.residual_alpha_spectral * x + self.dropout_proj(recon))
        else:
            x = x + self.dropout_proj(recon)
        return x

    def _apply_engram(self, x: torch.Tensor, mem_vec: Optional[torch.Tensor]) -> torch.Tensor:
        if self.engram_enabled and mem_vec is not None:
            m = self.engram_proj(self.engram_norm(mem_vec.to(x.dtype)))
            g = torch.sigmoid(self.engram_gate(x)) * self.engram_alpha.to(x.dtype)
            return x + g * m
        return x

    def forward(self, x: torch.Tensor, prev_state: Optional[torch.Tensor] = None,
                tok_emb: Optional[torch.Tensor] = None, mem_vec: Optional[torch.Tensor] = None):
        x = self._apply_engram(x, mem_vec)
        x_in = x
        cur_rm = None
        gate_bias = None
        if self.decompose_bypass:
            T = x.size(1)
            xf = x.float()
            if self.salience_bypass:
                w = F.softplus(self.salience_proj(x).float()).clamp(min=1e-4)  # [B, T, S]
                w_sum = torch.cumsum(w, dim=1)                                 # [B, T, S]
                wx_sum = torch.cumsum(xf.unsqueeze(2) * w.unsqueeze(-1), dim=1)  # [B, T, S, C]
                cur_rm_s = (wx_sum / w_sum.unsqueeze(-1)).to(x.dtype)          # [B, T, S, C]
                cur_rm = cur_rm_s.mean(dim=2)                                  # [B, T, C]
                ctx_s = cur_rm_s + self.cross_layer_mix(prev_state).unsqueeze(2) if prev_state is not None else cur_rm_s
                gate_bias = ctx_s * self.history_gains.view(1, 1, self.S, self.C)
            else:
                cur_rm = (torch.cumsum(xf, dim=1) / torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, -1, 1)).to(x.dtype)
                ctx = cur_rm + self.cross_layer_mix(prev_state) if prev_state is not None else cur_rm
                gate_bias = torch.stack([ctx * self.history_gains[s].view(1, 1, self.C) for s in range(self.S)], dim=2)

        if self.per_layer_embedding and tok_emb is not None:
            x = x + self.embedding_residual_gamma * tok_emb

        approx, details = self.lifting(self.ln1(x))
        x = self._spectral_body(x, approx, details, gate_bias)
        if self.deltanet is not None:
            x = x + self.deltanet(x_in)
        return x, cur_rm

    def forward_prefill(self, x: torch.Tensor, prev_state: Optional[torch.Tensor] = None,
                        tok_emb: Optional[torch.Tensor] = None, mem_vec: Optional[torch.Tensor] = None):
        x = self._apply_engram(x, mem_vec)
        x_in = x
        cur_rm = None
        gate_bias = None
        rm_sum = None
        w_sum_last = None
        if self.decompose_bypass:
            T = x.size(1)
            xf = x.float()
            if self.salience_bypass:
                w = F.softplus(self.salience_proj(x).float()).clamp(min=1e-4)  # [B, T, S]
                w_sum = torch.cumsum(w, dim=1)
                wx_sum = torch.cumsum(xf.unsqueeze(2) * w.unsqueeze(-1), dim=1)  # [B, T, S, C]
                rm_sum = wx_sum[:, -1:, :, :].contiguous()                     # [B, 1, S, C] fp32
                w_sum_last = w_sum[:, -1:, :].contiguous()                     # [B, 1, S] fp32
                cur_rm_s = (wx_sum / w_sum.unsqueeze(-1)).to(x.dtype)
                cur_rm = cur_rm_s.mean(dim=2)
                ctx_s = cur_rm_s + self.cross_layer_mix(prev_state).unsqueeze(2) if prev_state is not None else cur_rm_s
                gate_bias = ctx_s * self.history_gains.view(1, 1, self.S, self.C)
            else:
                rm_sum = xf.sum(dim=1, keepdim=True)  # [B, 1, C] fp32
                cur_rm = (torch.cumsum(xf, dim=1) / torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, -1, 1)).to(x.dtype)
                ctx = cur_rm + self.cross_layer_mix(prev_state) if prev_state is not None else cur_rm
                gate_bias = torch.stack([ctx * self.history_gains[s].view(1, 1, self.C) for s in range(self.S)], dim=2)

        if self.per_layer_embedding and tok_emb is not None:
            x = x + self.embedding_residual_gamma * tok_emb

        approx, details, rings = self.lifting.forward_prefill(self.ln1(x))
        x = self._spectral_body(x, approx, details, gate_bias)

        dn_state = None
        if self.deltanet is not None:
            dn_out, dn_state = self.deltanet(x_in, return_state=True)
            x = x + dn_out

        return x, cur_rm, {"rings": rings, "rm_sum": rm_sum, "w_sum": w_sum_last, "dn_state": dn_state}

    def forward_step(self, x_t: torch.Tensor, blk_cache: dict, t_count: torch.Tensor,
                     prev_state: Optional[torch.Tensor] = None,
                     tok_emb: Optional[torch.Tensor] = None, mem_vec: Optional[torch.Tensor] = None):
        """CUDA-graph-safe O(1) block step on x_t [B, 1, C]. `t_count` is a 1-element fp32 tensor."""
        x_t = self._apply_engram(x_t, mem_vec)
        x_in = x_t
        cur_rm = None
        gate_bias = None
        if self.decompose_bypass:
            if self.salience_bypass:
                w_t = F.softplus(self.salience_proj(x_t).float()).clamp(min=1e-4)  # [B, 1, S]
                blk_cache["w_sum"].add_(w_t)
                blk_cache["rm_sum"].add_(x_t.float().unsqueeze(2) * w_t.unsqueeze(-1))
                cur_rm_s = (blk_cache["rm_sum"] / blk_cache["w_sum"].unsqueeze(-1)).to(x_t.dtype)
                cur_rm = cur_rm_s.mean(dim=2)
                ctx_s = cur_rm_s + self.cross_layer_mix(prev_state).unsqueeze(2) if prev_state is not None else cur_rm_s
                gate_bias = ctx_s * self.history_gains.view(1, 1, self.S, self.C)
            else:
                blk_cache["rm_sum"].add_(x_t.float())
                cur_rm = (blk_cache["rm_sum"] / t_count).to(x_t.dtype)
                ctx = cur_rm + self.cross_layer_mix(prev_state) if prev_state is not None else cur_rm
                gate_bias = torch.stack([ctx * self.history_gains[s].view(1, 1, self.C) for s in range(self.S)], dim=2)

        if self.per_layer_embedding and tok_emb is not None:
            x_t = x_t + self.embedding_residual_gamma * tok_emb

        approx, details = self.lifting.forward_step(self.ln1(x_t), blk_cache["rings"])
        x_out = self._spectral_body(x_t, approx, details, gate_bias)

        if self.deltanet is not None:
            dn_out = self.deltanet.forward_step(x_in, blk_cache["dn_state"])
            x_out = x_out + dn_out

        return x_out, cur_rm


class WaveletLMv2(nn.Module):
    """Clean, fully-spectral WaveletLM v2 language model."""

    def __init__(self, cfg: WaveletLMv2Config):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.C)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=1.0 / math.sqrt(cfg.C))
        self.dropout_emb = nn.Dropout(cfg.dropout_embedding)
        self.dropout_lm = nn.Dropout(cfg.dropout_lm_head)

        self.shared_lifting = LiftingWaveletDecomposeV2(
            levels=cfg.levels, C=cfg.C, hidden_mult=cfg.lifting_hidden_mult,
            dropout=cfg.lifting_dropout, wavelet_crawl=cfg.wavelet_crawl,
            wavelet_crawl_k=cfg.wavelet_crawl_k,
        )
        self.shared_reconstruct = LiftingWaveletReconstructV2(
            self.shared_lifting, fp32_reconstruct=cfg.fp32_reconstruct
        )
        self.layers = nn.ModuleList([
            WaveletLMv2Block(cfg, self.shared_lifting, self.shared_reconstruct, i)
            for i in range(cfg.layers)
        ])
        self.final_ln = nn.LayerNorm(cfg.C)
        self.lm_head = nn.Linear(cfg.C, cfg.vocab_size, bias=False)
        if cfg.tie_embedding_to_lm_head:
            self.lm_head.weight = self.token_embedding.weight

        # Optional DeepSeek-Engram O(1) multi-gram lookup table (strictly causal, offloadable)
        if cfg.engram_enabled:
            self.engram_table = nn.Embedding(cfg.engram_vocab_buckets, cfg.engram_dim)
            nn.init.normal_(self.engram_table.weight, mean=0.0, std=0.02)
        else:
            self.engram_table = None

        # Optional Recurrent Depth / Looped Wavelet Depth (ZERO-INIT loop gate for warm-start!)
        if cfg.loop_start >= 0 and cfg.loop_end > cfg.loop_start:
            self.loop_gate = nn.Parameter(torch.zeros(1))
        else:
            self.loop_gate = None

    def _lookup_engram(self, idx: torch.Tensor, external_vecs: Optional[torch.Tensor] = None) -> Optional[torch.Tensor]:
        if not self.cfg.engram_enabled:
            return None
        B, T = idx.shape
        if self.engram_table is not None:
            M = self.cfg.engram_vocab_buckets
            i0 = idx.long()
            i1 = F.pad(i0[:, :-1], (1, 0), value=0)
            i2 = F.pad(i0[:, :-2], (2, 0), value=0)
            h1 = (i0 * 2654435761) % M
            h2 = (i1 * 1000003 + i0 * 97 + 17) % M
            h3 = (i2 * 1000033 + i1 * 1000003 + i0 * 97 + 31) % M
            vec = (self.engram_table(h1) + self.engram_table(h2) + self.engram_table(h3)) * (1.0 / 3.0)
            if external_vecs is not None:
                vec = vec + external_vecs.to(device=vec.device, dtype=vec.dtype)
            return vec
        return external_vecs

    @torch.no_grad()
    def expand_vocab_mean_init(self, new_vocab_size: int, merge_map: Dict[int, List[int]]) -> int:
        """In-place SuperBPE vocabulary expansion preserving exact pretrained rows 0..old_V-1
        and initializing every new superword row as the mean of its constituent GPT-2 subwords."""
        old_v = self.token_embedding.num_embeddings
        if new_vocab_size <= old_v:
            return 0
        dev = self.token_embedding.weight.device
        dt = self.token_embedding.weight.dtype
        old_w = self.token_embedding.weight.detach().clone()

        new_emb = nn.Embedding(new_vocab_size, self.cfg.C, device=dev, dtype=dt)
        new_emb.weight[:old_v].copy_(old_w)
        # Fallback mean for any unmapped ID
        global_mean = old_w.mean(dim=0)
        n_mapped = 0
        for new_id in range(old_v, new_vocab_size):
            parts = merge_map.get(new_id) or merge_map.get(str(new_id))
            if parts:
                valid = [p for p in parts if 0 <= int(p) < old_v]
                if valid:
                    new_emb.weight[new_id].copy_(old_w[valid].mean(dim=0))
                    n_mapped += 1
                    continue
            new_emb.weight[new_id].copy_(global_mean)

        self.token_embedding = new_emb
        old_head_w = None if self.cfg.tie_embedding_to_lm_head else self.lm_head.weight.detach().clone()
        new_head = nn.Linear(self.cfg.C, new_vocab_size, bias=False, device=dev, dtype=dt)
        if self.cfg.tie_embedding_to_lm_head:
            new_head.weight = self.token_embedding.weight
        else:
            new_head.weight[:old_v].copy_(old_head_w)
            h_mean = old_head_w.mean(dim=0)
            for new_id in range(old_v, new_vocab_size):
                parts = merge_map.get(new_id) or merge_map.get(str(new_id))
                valid = [p for p in parts if 0 <= int(p) < old_v] if parts else []
                new_head.weight[new_id].copy_(old_head_w[valid].mean(dim=0) if valid else h_mean)
        self.lm_head = new_head
        self.cfg.vocab_size = new_vocab_size
        return n_mapped

    def _run_layer(self, layer: WaveletLMv2Block, x: torch.Tensor, state: Optional[torch.Tensor],
                   ple: Optional[torch.Tensor], mem_vec: Optional[torch.Tensor]):
        if self.cfg.gradient_checkpointing and self.training:
            from torch.utils.checkpoint import checkpoint
            use_reent = layer.deltanet is not None
            return checkpoint(layer, x, state, ple, mem_vec, use_reentrant=use_reent)
        return layer(x, prev_state=state, tok_emb=ple, mem_vec=mem_vec)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None,
                memory_vecs: Optional[torch.Tensor] = None, loop_steps: Optional[int] = None):
        tok_emb = self.token_embedding(idx)
        x = self.dropout_emb(tok_emb)
        ple = tok_emb if self.cfg.per_layer_embedding else None
        mem_vec = self._lookup_engram(idx, memory_vecs)
        state = None

        ls = self.cfg.loop_start
        le = self.cfg.loop_end
        k_max = int(loop_steps) if loop_steps is not None else int(self.cfg.loop_steps)
        use_loop = (self.loop_gate is not None and 0 <= ls < le <= len(self.layers) and k_max > 1)

        if not use_loop:
            for layer in self.layers:
                x, state = self._run_layer(layer, x, state, ple, mem_vec)
        else:
            # 1. Prelude layers (0 .. loop_start-1)
            for layer in self.layers[:ls]:
                x, state = self._run_layer(layer, x, state, ple, mem_vec)
            # 2. Looped middle wavelet layers (Pass 0 = exact pretrained pass; Pass 1..K-1 = gated refinement!)
            k_run = k_max
            if self.training and self.cfg.loop_random_train and k_max > 1:
                k_run = int(torch.randint(1, k_max + 1, (1,)).item())
            for k in range(k_run):
                if k == 0:
                    for layer in self.layers[ls:le]:
                        x, state = self._run_layer(layer, x, state, ple, mem_vec)
                else:
                    x_loop, st_loop = x, state
                    for layer in self.layers[ls:le]:
                        x_loop, st_loop = self._run_layer(layer, x_loop, st_loop, ple, mem_vec)
                    g = torch.tanh(self.loop_gate).to(x.dtype)
                    x = x + g * (x_loop - x)
                    state = st_loop
            # 3. Coda layers (loop_end .. L-1)
            for layer in self.layers[le:]:
                x, state = self._run_layer(layer, x, state, ple, mem_vec)

        logits = self.lm_head(self.dropout_lm(self.final_ln(x)))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1).long())
            if self.cfg.coeff_l1_weight > 0.0:
                l1s = [l._l1_aux for l in self.layers if l._l1_aux is not None]
                if l1s:
                    loss = loss + self.cfg.coeff_l1_weight * (sum(l1s) / len(l1s))
        return logits, loss

    def prefill_stream(self, idx: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        tok_emb = self.token_embedding(idx)
        x = self.dropout_emb(tok_emb)
        ple = tok_emb if self.cfg.per_layer_embedding else None
        mem_vec = self._lookup_engram(idx, None)
        state = None
        layer_caches = []
        for layer in self.layers:
            x, state, blk_cache = layer.forward_prefill(x, prev_state=state, tok_emb=ple, mem_vec=mem_vec)
            layer_caches.append(blk_cache)
        t_count = torch.tensor([float(idx.size(1))], device=idx.device, dtype=torch.float32)
        B = idx.size(0)
        prev_toks = torch.zeros((B, 2), device=idx.device, dtype=torch.long)
        if idx.size(1) >= 1:
            prev_toks[:, 1] = idx[:, -1]
        if idx.size(1) >= 2:
            prev_toks[:, 0] = idx[:, -2]
        logits = self.lm_head(self.dropout_lm(self.final_ln(x[:, -1:, :])))
        return logits, {"layers": layer_caches, "t_count": t_count, "prev_toks": prev_toks}

    def forward_step(self, next_idx: torch.Tensor, cache: dict) -> torch.Tensor:
        """CUDA-graph-safe O(1) decode step on next_idx [B, 1]. Mutates cache in-place."""
        cache["t_count"].add_(1.0)
        t_count = cache["t_count"]
        tok_emb = self.token_embedding(next_idx)
        x = self.dropout_emb(tok_emb)
        ple = tok_emb if self.cfg.per_layer_embedding else None
        mem_vec = None
        if self.cfg.engram_enabled and self.engram_table is not None:
            M = self.cfg.engram_vocab_buckets
            i0 = next_idx.long()
            i1 = cache["prev_toks"][:, 1:2]
            i2 = cache["prev_toks"][:, 0:1]
            h1 = (i0 * 2654435761) % M
            h2 = (i1 * 1000003 + i0 * 97 + 17) % M
            h3 = (i2 * 1000033 + i1 * 1000003 + i0 * 97 + 31) % M
            mem_vec = (self.engram_table(h1) + self.engram_table(h2) + self.engram_table(h3)) * (1.0 / 3.0)
            cache["prev_toks"][:, 0].copy_(cache["prev_toks"][:, 1])
            cache["prev_toks"][:, 1].copy_(i0[:, 0])
        state = None
        for i, layer in enumerate(self.layers):
            x, state = layer.forward_step(x, cache["layers"][i], t_count, prev_state=state, tok_emb=ple, mem_vec=mem_vec)
        return self.lm_head(self.dropout_lm(self.final_ln(x)))

    @classmethod
    def from_v1_checkpoint(cls, ckpt_path: str, v1_config: dict, vocab_size: int = 50257,
                           device: str = "cpu", fp32_reconstruct: bool = True) -> "WaveletLMv2":
        """Load any shipping WaveletLM v1 fully-spectral checkpoint directly into WaveletLMv2
        (zero retraining; cleanly drops dead `ln2` and `scale_mask` keys)."""
        cfg = WaveletLMv2Config.from_v1_config(v1_config, vocab_size=vocab_size)
        cfg.fp32_reconstruct = fp32_reconstruct
        model = cls(cfg).to(device)

        raw = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = raw["model_state"] if (isinstance(raw, dict) and "model_state" in raw) else raw
        sd = {(k[10:] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}

        mapped = {}
        for k, v in sd.items():
            # Shared lifting weights live under layers.0.lifting_wavelet.* in v1
            if k.startswith("layers.0.lifting_wavelet."):
                mapped["shared_lifting." + k[len("layers.0.lifting_wavelet."):]] = v
                continue
            if ".lifting_wavelet." in k or ".lifting_reconstruct." in k:
                continue
            if ".ln2." in k or k.endswith(".scale_mask"):
                continue
            # Remap residual_alpha_mlp -> residual_alpha_out (the live beta scalar)
            k2 = k.replace(".residual_alpha_mlp", ".residual_alpha_out")
            # Remap PerScaleMixer inner `.mixer.mixer.` / `.mixer.gate.` / `.mixer.U` / `.mixer.V`
            k2 = k2.replace(".mixer.mixer.", ".mixer.")
            k2 = k2.replace(".mixer.gate.", ".gate.")
            k2 = k2.replace(".mixer.U", ".U")
            k2 = k2.replace(".mixer.V", ".V")
            mapped[k2] = v

        missing, unexpected = model.load_state_dict(mapped, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"v1->v2 load mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}")
        return model


class CUDAGraphStreamRunner:
    """Captures `WaveletLMv2.forward_step` into a static-shape CUDA Graph for minimal launch overhead."""

    def __init__(self, model: WaveletLMv2, use_amp: bool = True, amp_dtype: torch.dtype = torch.float16):
        self.model = model.eval()
        self.use_amp = use_amp
        self.amp_dtype = amp_dtype
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._static_tok: Optional[torch.Tensor] = None
        self._static_logits: Optional[torch.Tensor] = None
        self._cache: Optional[dict] = None

    @torch.no_grad()
    def prefill_and_capture(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        """Prefill prompt [1, T] and capture a static [1, 1] CUDA Graph over the live cache buffers."""
        device = prompt_ids.device
        with torch.autocast(device_type=device.type, dtype=self.amp_dtype, enabled=self.use_amp and device.type == "cuda"):
            first_logits, cache = self.model.prefill_stream(prompt_ids)
        self._cache = cache

        if device.type != "cuda":
            return first_logits

        # Snapshot live cache state before warmup/capture so graph capture does not advance state
        saved_t = cache["t_count"].clone()
        saved_layers = [
            {
                "rings": [r.clone() for r in lc["rings"]],
                "rm_sum": lc["rm_sum"].clone() if lc["rm_sum"] is not None else None,
                "w_sum": lc["w_sum"].clone() if lc.get("w_sum") is not None else None,
                "dn_state": (
                    {k: v.clone() for k, v in lc["dn_state"].items()}
                    if lc["dn_state"] is not None else None
                ),
            }
            for lc in cache["layers"]
        ]

        self._static_tok = torch.zeros((prompt_ids.size(0), 1), device=device, dtype=torch.long)

        # Warmup on side stream before CUDA Graph capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                with torch.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                    _ = self.model.forward_step(self._static_tok, self._cache)
        torch.cuda.current_stream().wait_stream(s)

        # Capture the static-shape step
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            with torch.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                self._static_logits = self.model.forward_step(self._static_tok, self._cache)

        # Restore exact post-prefill cache state
        cache["t_count"].copy_(saved_t)
        for lc, sv in zip(cache["layers"], saved_layers):
            for r, sr in zip(lc["rings"], sv["rings"]):
                r.copy_(sr)
            if lc["rm_sum"] is not None:
                lc["rm_sum"].copy_(sv["rm_sum"])
            if lc.get("w_sum") is not None and sv.get("w_sum") is not None:
                lc["w_sum"].copy_(sv["w_sum"])
            if lc["dn_state"] is not None:
                for k in lc["dn_state"]:
                    lc["dn_state"][k].copy_(sv["dn_state"][k])

        return first_logits

    @torch.no_grad()
    def step(self, next_tok: torch.Tensor, clone: bool = False) -> torch.Tensor:
        """Advance one token. Note: returns the reused static logits buffer unless `clone=True`."""
        if self._graph is not None:
            self._static_tok.copy_(next_tok)
            self._graph.replay()
            return self._static_logits.clone() if clone else self._static_logits
        out = self.model.forward_step(next_tok, self._cache)
        return out.clone() if clone else out
