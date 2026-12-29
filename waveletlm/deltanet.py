"""Attention-Free, MLP-Free Gated DeltaNet Associative Memory Branch for WaveletLM v2.

Directly solves both structural failure modes diagnosed in WaveletLM's 2026-07-31 AMB screen:
  1. Removes the Katharopoulos `den = (phi(q) . z)` denominator tradeoff entirely by using
     L2-normalized queries/keys (`||q_t||_2 = ||k_t||_2 = 1`) and RMSNorm'd values `v_t`.
  2. Adds the canonical depthwise causal `short_conv` (kernel_size=4) on q/k/v before the
     recurrence (standard in Gated DeltaNet / Mamba-2 / GLA) so adjacent KEY->VALUE pairs
     bind cleanly at the SAME timestep inside Layer 0!
  3. Replaces additive accumulation (`S += k v^T`, capacity <= d) with the error-correcting
     Gated Delta Rule (Yang et al., arXiv:2412.06464):

         S_t = alpha_t * S_{t-1} + beta_t * k_t (v_t - alpha_t * S_{t-1}^T k_t)^T
         y_t = S_t^T q_t

Properties:
  - 100% attention-free, 100% MLP-free, O(T) linear training time, O(1) streaming state
    (`[B, H, d_h, d_h]` + tiny `[B, 3, 3*dim]` conv ring buffer — CUDA-Graph safe!).
  - TorchScript-compiled fp32 inner scan eliminates Python per-timestep dispatch overhead
    during training while keeping bit-exact parity (~1e-6) with `forward_step`.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Bias-free RMSNorm in fp32 for bounded value/pre-norm conditioning."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


@torch.jit.script
def _gated_deltanet_scan_f32(
    q: torch.Tensor,      # [B, T, H, D] fp32
    k: torch.Tensor,      # [B, T, H, D] fp32
    v: torch.Tensor,      # [B, T, H, D] fp32
    alpha: torch.Tensor,  # [B, T, H] fp32
    beta: torch.Tensor,   # [B, T, H] fp32
    S: torch.Tensor,      # [B, H, D, D] fp32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """TorchScript-compiled fp32 Gated DeltaNet scan (zero Python loop dispatch overhead)."""
    B, T, H, D = q.shape
    q_t = q.transpose(0, 1).contiguous()           # [T, B, H, D]
    k_t = k.transpose(0, 1).contiguous()
    v_t = v.transpose(0, 1).contiguous()
    a_t = alpha.transpose(0, 1).unsqueeze(-1).unsqueeze(-1).contiguous()  # [T, B, H, 1, 1]
    b_t = beta.transpose(0, 1).unsqueeze(-1).contiguous()                 # [T, B, H, 1]

    outs = torch.empty((T, B, H, D), device=q.device, dtype=torch.float32)
    for t in range(T):
        kt = k_t[t]                                # [B, H, D]
        vt = v_t[t]                                # [B, H, D]
        qt = q_t[t]                                # [B, H, D]
        S_dec = S * a_t[t]                         # [B, H, D, D]
        # pred = S_dec^T k_t  -> matmul([B, H, 1, D], [B, H, D, D]) -> [B, H, D]
        pred = torch.matmul(kt.unsqueeze(-2), S_dec).squeeze(-2)
        err = b_t[t] * (vt - pred)                 # [B, H, D]
        S = S_dec + kt.unsqueeze(-1) * err.unsqueeze(-2)
        outs[t] = torch.matmul(qt.unsqueeze(-2), S).squeeze(-2)

    return outs.transpose(0, 1), S


class GatedDeltaNetBranch(nn.Module):
    """Multi-head Gated DeltaNet parallel residual branch with causal short_conv + O(1) stream."""

    def __init__(
        self,
        C: int,
        dim: int = 128,
        num_heads: int = 4,
        conv_kernel: int = 4,
        init_decay_bias: float = 3.0,
        init_beta_bias: float = 0.0,
        zero_init_out: bool = False,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"GatedDeltaNet dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.C = C
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.conv_kernel = conv_kernel

        self.in_norm = RMSNorm(C)
        self.qkv_proj = nn.Linear(C, 3 * dim, bias=False)
        # Depthwise causal short convolution over [q, k, v] (3*dim channels)
        # Enables single-layer KEY->VALUE binding across adjacent tokens!
        self.short_conv = nn.Conv1d(
            3 * dim, 3 * dim, kernel_size=conv_kernel, groups=3 * dim, bias=True
        )
        self.v_norm = RMSNorm(self.head_dim)
        self.alpha_proj = nn.Linear(C, num_heads, bias=True)
        self.beta_proj = nn.Linear(C, num_heads, bias=True)
        self.out_norm = RMSNorm(self.head_dim)
        self.out_proj = nn.Linear(dim, C, bias=False)

        self.reset_parameters(
            init_decay_bias=init_decay_bias,
            init_beta_bias=init_beta_bias,
            zero_init_out=zero_init_out,
        )

    def reset_parameters(
        self,
        init_decay_bias: float = 3.0,
        init_beta_bias: float = 0.0,
        zero_init_out: bool = False,
    ) -> None:
        std = 1.0 / math.sqrt(self.C)
        nn.init.normal_(self.qkv_proj.weight, std=std)
        nn.init.normal_(self.alpha_proj.weight, std=0.02)
        nn.init.constant_(self.alpha_proj.bias, init_decay_bias)  # sigmoid(3.0) ~= 0.953
        nn.init.normal_(self.beta_proj.weight, std=0.02)
        nn.init.constant_(self.beta_proj.bias, init_beta_bias)    # sigmoid(0.0) = 0.50
        if zero_init_out:
            nn.init.zeros_(self.out_proj.weight)
        else:
            # Small non-zero init so from-scratch q/k/v receive non-zero gradient on step 0
            nn.init.normal_(self.out_proj.weight, std=0.02)

    def _split_and_norm_qkv(self, qkv_conv: torch.Tensor):
        B, T, _ = qkv_conv.shape
        H, D = self.num_heads, self.head_dim
        q_raw, k_raw, v_raw = qkv_conv.split(self.dim, dim=-1)
        q = F.normalize(q_raw.view(B, T, H, D).float(), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k_raw.view(B, T, H, D).float(), p=2, dim=-1, eps=1e-6)
        v = self.v_norm(v_raw.view(B, T, H, D)).float()
        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Dict[str, torch.Tensor]] = None,
        return_state: bool = False,
    ):
        """Full sequence forward on x [B, T, C]."""
        B, T, _ = x.shape
        H, D = self.num_heads, self.head_dim
        K = self.conv_kernel

        xn = self.in_norm(x)
        qkv = self.qkv_proj(xn)                           # [B, T, 3*dim]
        # Causal depthwise conv1d
        qkv_ct = qkv.transpose(1, 2)                      # [B, 3*dim, T]
        qkv_pad = F.pad(qkv_ct, (K - 1, 0))
        qkv_c = F.silu(self.short_conv(qkv_pad)).transpose(1, 2)  # [B, T, 3*dim]

        conv_buf = None
        if return_state:
            # Snapshot trailing (K-1) raw qkv vectors for exact streaming step
            conv_buf = torch.zeros(B, K - 1, 3 * self.dim, device=x.device, dtype=qkv.dtype)
            take = min(T, K - 1)
            if take > 0:
                conv_buf[:, (K - 1) - take:, :] = qkv[:, T - take:, :]

        with torch.autocast(device_type=x.device.type, enabled=False):
            q, k, v = self._split_and_norm_qkv(qkv_c)
            alpha = torch.sigmoid(self.alpha_proj(xn).float())
            beta = torch.sigmoid(self.beta_proj(xn).float())
            S0 = (
                torch.zeros(B, H, D, D, device=x.device, dtype=torch.float32)
                if (state is None or state.get("S") is None)
                else state["S"].float()
            )
            y, S_last = _gated_deltanet_scan_f32(q, k, v, alpha, beta, S0)
            y = self.out_norm(y).reshape(B, T, self.dim)

        out = self.out_proj(y.to(self.out_proj.weight.dtype)).to(x.dtype)
        if return_state:
            return out, {"S": S_last, "conv_buf": conv_buf}
        return out

    def forward_step(
        self,
        x_t: torch.Tensor,
        dn_state: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """CUDA-Graph-safe bit-exact O(1) streaming step on x_t [B, 1, C].
        Mutates `dn_state['S']` and `dn_state['conv_buf']` in-place."""
        B = x_t.shape[0]
        K = self.conv_kernel

        xn = self.in_norm(x_t)
        qkv_t = self.qkv_proj(xn)                         # [B, 1, 3*dim]

        # Causal depthwise conv step using [conv_buf (K-1), qkv_t (1)] -> length K
        conv_buf = dn_state["conv_buf"]                   # [B, K-1, 3*dim]
        win = torch.cat([conv_buf, qkv_t], dim=1)         # [B, K, 3*dim]
        # Shift conv_buf in-place (graph-safe)
        if K > 2:
            conv_buf[:, :-1, :].copy_(conv_buf[:, 1:, :].clone())
        if K > 1:
            conv_buf[:, -1:, :].copy_(qkv_t)

        # Depthwise dot with short_conv.weight [3*dim, 1, K] + bias [3*dim]
        w_c = self.short_conv.weight.squeeze(1).transpose(0, 1).to(win.dtype)  # [K, 3*dim]
        qkv_c = F.silu((win * w_c.unsqueeze(0)).sum(dim=1, keepdim=True) + self.short_conv.bias.to(win.dtype))

        with torch.autocast(device_type=x_t.device.type, enabled=False):
            q, k, v = self._split_and_norm_qkv(qkv_c)
            alpha = torch.sigmoid(self.alpha_proj(xn).float())
            beta = torch.sigmoid(self.beta_proj(xn).float())
            S = dn_state["S"]
            kt, vt, qt = k[:, 0], v[:, 0], q[:, 0]
            at = alpha[:, 0].unsqueeze(-1).unsqueeze(-1)
            bt = beta[:, 0].unsqueeze(-1)

            S_dec = S * at
            pred = torch.matmul(kt.unsqueeze(-2), S_dec).squeeze(-2)
            err = bt * (vt - pred)
            S_new = S_dec + kt.unsqueeze(-1) * err.unsqueeze(-2)
            S.copy_(S_new)
            yt = torch.matmul(qt.unsqueeze(-2), S_new).squeeze(-2)
            y = self.out_norm(yt).reshape(B, 1, self.dim)

        return self.out_proj(y.to(self.out_proj.weight.dtype)).to(x_t.dtype)
