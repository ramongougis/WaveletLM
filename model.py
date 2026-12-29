# Copyright 2025-2026 Ramon Gougis
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# WaveletLM
# model.py

import os
import random
import warnings
import math
import datetime
from collections import OrderedDict

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore", message=r".*Online softmax is disabled.*")
warnings.filterwarnings("ignore", message=r".*Not enough SMs to use max_autotune_gemm.*")

import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm as parametrize_spectral_norm
from typing import List, Tuple, Dict, Optional
from torch.utils.checkpoint import checkpoint

# Structural-prior infrastructure for the lifting predict/update Linears.
# See tools/lifting_constraints.py for the StructuredLinear / MonarchLinear
# classes and the make_structural_mask / build_structured_lifting_linear /
# init_structured_lifting_linear / effective_param_count helpers.
from tools.lifting_constraints import (
    StructuredLinear,
    MonarchLinear,
    build_structured_lifting_linear,
    build_structured_mlp_linear,
    init_structured_lifting_linear,
    effective_param_count,
)

# ==============================================================================
# 1. UTILITIES
# ==============================================================================

def set_seed(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length()

def pad_features_to_pow2(x: torch.Tensor, C_pad: int):
    _, _, C = x.shape
    if C == C_pad:
        return x
    return F.pad(x, (0, C_pad - C))

# ==============================================================================
# 2. FREQUENCY SPACE - Fast Hadamard Transform
# ==============================================================================

def fwht_ortho_iterative(x: torch.Tensor) -> torch.Tensor:
    """Iterative 'Butterfly' FWHT. Memory efficient (N log N), but kernel-heavy.
    Best for very large dimensions (C >= 2048)."""
    y = x
    n = y.shape[-1]
    h = 1
    while h < n:
        y = y.reshape(y.shape[:-1] + (-1, 2, h))
        a, b = y.unbind(dim=-2)
        c1 = a + b
        c2 = a - b
        y = torch.stack([c1, c2], dim=-2)
        y = y.reshape(y.shape[:-3] + (-1,))
        h *= 2
    scale = torch.rsqrt(torch.tensor(n, device=x.device, dtype=x.dtype))
    return y * scale

class FastHadamardTransform(nn.Module):
    """Hybrid FWHT: matrix multiply for dim < 2048, iterative butterfly otherwise."""

    def __init__(self, dim, device=None, dtype=None):
        super().__init__()
        self.dim = dim
        self.use_matrix = (dim < 2048)
        if self.use_matrix:
            H = self._make_hadamard(dim) / math.sqrt(dim)
            self.register_buffer("H", H.to(device=device, dtype=dtype), persistent=False)
        else:
            self.register_buffer("H", None, persistent=False)

    def _make_hadamard(self, n):
        if n == 1:
            return torch.tensor([[1.0]])
        h = self._make_hadamard(n // 2)
        return torch.cat([
            torch.cat([h, h], dim=1),
            torch.cat([h, -h], dim=1)
        ], dim=0)

    def forward(self, x):
        if self.use_matrix:
            return torch.matmul(x, self.H)
        else:
            return fwht_ortho_iterative(x)


def _make_dht_matrix(n: int) -> torch.Tensor:
    """Orthonormal Discrete Hartley Transform: (1/√n)·cas(2πkj/n), where
    cas(x)=cos(x)+sin(x). The matrix is symmetric and orthogonal, hence
    self-inverse (M² = I)."""
    k = torch.arange(n, dtype=torch.float64).unsqueeze(1)
    j = torch.arange(n, dtype=torch.float64).unsqueeze(0)
    ang = 2.0 * math.pi * k * j / n
    M = (torch.cos(ang) + torch.sin(ang)) / math.sqrt(n)
    return M.to(torch.float32)


def _make_dct_matrix(n: int) -> torch.Tensor:
    """Orthonormal DCT-II matrix: a(k)·cos(π(2j+1)k/2n), a(0)=√(1/n),
    a(k>0)=√(2/n). Orthogonal but not symmetric, so its inverse is its
    transpose (the DCT-III)."""
    k = torch.arange(n, dtype=torch.float64).unsqueeze(1)
    j = torch.arange(n, dtype=torch.float64).unsqueeze(0)
    M = torch.cos(math.pi * (2.0 * j + 1.0) * k / (2.0 * n)) * math.sqrt(2.0 / n)
    M[0, :] = M[0, :] / math.sqrt(2.0)
    return M.to(torch.float32)


class MixerTransform(nn.Module):
    """Orthonormal transform occupying the per-scale mixer slot: forward()
    before the mixer, inverse() after. All variants are orthonormal
    (norm-preserving), so the alternatives are amplitude-matched to the default
    FWHT — the fair-comparison requirement for the mixer-transform ablation
    (README 'Mixer Transform Ablation'). Round-trip inverse(forward(x)) == x.

    The default 'fwht' is NOT routed through this class — the baseline path keeps
    using the existing FastHadamardTransform so it stays byte-identical. This
    class covers only the alternatives:
      - 'identity': no transform; the mixer operates in raw coefficient space.
        Tests whether the spectral basis matters at all (the linear part of the
        mixer is basis-absorbable, so this isolates the element-wise gate's
        dependence on basis: gate-frequencies vs gate-raw-channels).
      - 'dht'     : Discrete Hartley (self-inverse, orthonormal).
      - 'dct'     : DCT-II/III (orthonormal; inverse = transpose).
      - 'learned_butterfly': the only LEARNED variant — a butterfly lattice of
        2×2 rotations (the same log₂N-layer topology as the FWHT, but with
        learnable rotation angles instead of fixed ±1). Orthogonal by
        construction (a product of rotations), so exactly invertible (inverse =
        reverse the layers with negated angles). Lets gradient descent discover
        the optimal basis to gate in, rather than hand-picking one. Init at
        angles=0 → identity transform at start (gradients are live: dR/dθ|₀ ≠ 0),
        so it begins from no-transform and learns rotations only if they help.
        Note: rotation-only (det +1), so it spans a structured SO family — it
        does not exactly contain FWHT's reflections, but it contains identity and
        a rich orthogonal family, and adds only (log₂N · N/2) params.

    For the fixed variants, forward is x @ F, inverse is x @ Fᵀ (Fᵀ = F⁻¹ for
    orthonormal F). All transforms compute in fp32 then cast back, so the
    round-trip is as exact as the FWHT's — we don't want fp16 transform error
    confounding the basis comparison."""

    VALID = ("identity", "dht", "dct", "learned_butterfly")

    def __init__(self, dim: int, kind: str, device=None, dtype=None):
        super().__init__()
        self.kind = kind
        self.dim = dim
        if kind == "identity":
            self.register_buffer("F", None, persistent=False)
        elif kind == "dht":
            self.register_buffer("F", _make_dht_matrix(dim).to(device=device), persistent=False)
        elif kind == "dct":
            self.register_buffer("F", _make_dct_matrix(dim).to(device=device), persistent=False)
        elif kind == "learned_butterfly":
            if dim & (dim - 1) != 0:
                raise ValueError(f"learned_butterfly requires a power-of-2 dim, got {dim}")
            self.num_layers = int(math.log2(dim))
            # angles[ℓ] holds the n/2 rotation angles for butterfly layer ℓ
            # (stride 2^ℓ). Zero-init → identity at start; gradients are live
            # because dR/dθ|₀ = [[0,-1],[1,0]] ≠ 0.
            self.angles = nn.Parameter(
                torch.zeros(self.num_layers, dim // 2, device=device, dtype=dtype))
            self.register_buffer("F", None, persistent=False)
        else:
            raise ValueError(f"MixerTransform: unknown kind {kind!r} (expected one of {self.VALID})")

    def _butterfly(self, x, inverse: bool):
        """Apply the learned butterfly (or its inverse) in fp32. Forward runs
        layers 0..L-1 (stride 2^ℓ); inverse runs them in reverse with negated
        rotations, exactly undoing the forward."""
        n = self.dim
        y = x.float()
        ang = self.angles.float()
        layer_iter = range(self.num_layers - 1, -1, -1) if inverse else range(self.num_layers)
        for l in layer_iter:
            h = 1 << l
            th = ang[l].reshape(n // (2 * h), h)          # broadcasts over batch dims
            c, s = torch.cos(th), torch.sin(th)
            y = y.reshape(y.shape[:-1] + (n // (2 * h), 2, h))
            a, b = y.unbind(dim=-2)                         # each (..., n/(2h), h)
            if inverse:
                c1, c2 = c * a + s * b, -s * a + c * b      # R(-θ)
            else:
                c1, c2 = c * a - s * b, s * a + c * b       # R(θ)
            y = torch.stack([c1, c2], dim=-2)
            y = y.reshape(y.shape[:-3] + (n,))
        return y.to(x.dtype)

    def forward(self, x):
        if self.kind == "identity":
            return x
        if self.kind == "learned_butterfly":
            return self._butterfly(x, inverse=False)
        return torch.matmul(x.float(), self.F).to(x.dtype)

    def inverse(self, x):
        if self.kind == "identity":
            return x
        if self.kind == "learned_butterfly":
            return self._butterfly(x, inverse=True)
        return torch.matmul(x.float(), self.F.transpose(-2, -1)).to(x.dtype)

# ==============================================================================
# 3. WAVELET TRANSFORMS
# ==============================================================================

def causal_haar_decompose(x: torch.Tensor, levels: int) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Fixed causal Haar wavelet decomposition."""
    details: List[torch.Tensor] = []
    cur = x
    for level in range(levels):
        dilation = 1 << level
        padded = F.pad(cur, (0, 0, dilation, 0))
        past = padded[:, :-dilation, :]
        approx = (cur + past) * 0.70710678118
        detail = (cur - past) * 0.70710678118
        details.append(detail)
        cur = approx
    return cur, details

def causal_haar_reconstruct(approx: torch.Tensor, details: List[torch.Tensor]) -> torch.Tensor:
    """Inverse causal Haar: x[t] = (approx[t] + detail[t]) / sqrt(2)."""
    inv_sqrt2 = 0.7071067811865476
    cur = approx
    for level in range(len(details) - 1, -1, -1):
        cur = (cur + details[level]) * inv_sqrt2
    return cur

class DiagonalLowRankLinear(nn.Module):
    """Compressed Linear with W = diag(D) + U @ V parameterization.

    For an effective C×C weight matrix:
        D ∈ R^C       diagonal vector
        U ∈ R^(C×r)   low-rank left factor
        V ∈ R^(r×C)   low-rank right factor

    Total params: C + 2·C·r vs C² for full Linear. At C=2048, r=16:
    67,584 vs 4,194,304 (98.4% reduction). At C=2048, r=64: 264,192
    (93.7% reduction). Forward: y = x·D + (x · V^T) · U^T + b.
    """
    def __init__(self, dim, rank, bias=True, device=None, dtype=None):
        super().__init__()
        self.dim = dim
        self.rank = rank
        f = {'device': device, 'dtype': dtype}
        self.D = nn.Parameter(torch.zeros(dim, **f))
        self.U = nn.Parameter(torch.empty(dim, rank, **f))
        self.V = nn.Parameter(torch.empty(rank, dim, **f))
        if bias:
            self.bias = nn.Parameter(torch.zeros(dim, **f))
        else:
            self.register_parameter('bias', None)
        nn.init.normal_(self.U, std=0.01)
        nn.init.normal_(self.V, std=0.01)

    @torch.no_grad()
    def init_identity(self, scale: float = 1.0):
        """Set W = scale · I (D=scale, U=0, V=0). Used for haar lifting init."""
        self.D.fill_(scale)
        self.U.zero_()
        self.V.zero_()
        if self.bias is not None:
            self.bias.zero_()

    @torch.no_grad()
    def init_zero(self):
        """Set W = 0 (D=0, U=0, V=0). Used for zero lifting init."""
        self.D.zero_()
        self.U.zero_()
        self.V.zero_()
        if self.bias is not None:
            self.bias.zero_()

    @torch.no_grad()
    def init_random(self, std: float = 0.01):
        """Small-std random init across D, U, V."""
        nn.init.normal_(self.D, std=std)
        nn.init.normal_(self.U, std=std)
        nn.init.normal_(self.V, std=std)
        if self.bias is not None:
            self.bias.zero_()

    @torch.no_grad()
    def scale_by(self, factor: float):
        """Multiply D by factor in-place (for stab_lifting_level_scaling).
        Affects only the diagonal component; U/V correction left as-is."""
        self.D.mul_(factor)

    def forward(self, x):
        y = x * self.D
        y = y + (x @ self.V.transpose(-2, -1)) @ self.U.transpose(-2, -1)
        if self.bias is not None:
            y = y + self.bias
        return y


def _load_lifting_reference_weights(
    checkpoint_path: str,
) -> Dict[Tuple[int, str, int], torch.Tensor]:
    """Load a trained checkpoint and extract the lifting predict/update weights
    keyed by (level, role, lin_idx).

    Used by lifting_offdiag_structure='magnitude_topk' to rank off-diagonal
    positions by magnitude in the loaded reference. Returns a dict like
    {(0, 'predict', 0): tensor(C, C), (0, 'predict', 3): tensor(C, C),
     (0, 'update', 0): tensor(C, C), (0, 'update', 3): tensor(C, C),
     ...}
    Handles both `model_state` and `model` top-level keys, plus bare state-dict
    checkpoints.
    """
    import re
    import sys

    def _friendly_exit(reason: str):
        """Print a compact, multi-line warning explaining the bootstrapping
        dependency, list architecturally-portable alternatives, then exit.
        Both the warning and the alternatives go to stdout, which train.py
        captures into log.txt via its standard tee."""
        print()
        print("[Lifting] !!! magnitude_topk: reference checkpoint missing or invalid !!!")
        print(f"[Lifting]   Path:   {checkpoint_path!r}")
        print(f"[Lifting]   Reason: {reason}")
        print("[Lifting]")
        print("[Lifting]   magnitude_topk requires a pre-trained reference at the SAME architecture")
        print("[Lifting]   (matching C, levels, low_rank) to compute per-matrix masks. New scales,")
        print("[Lifting]   new architectures, and first-time runs cannot use it without first")
        print("[Lifting]   training an uncompressed reference (2-stage training).")
        print("[Lifting]")
        print("[Lifting]   Architecturally portable alternatives -- set lifting_offdiag_structure to:")
        print("[Lifting]     random_topk          random mask at matched density (bootstrap-free)")
        print("[Lifting]     upper_triangular     50% mask")
        print("[Lifting]     lower_triangular     50% mask")
        print("[Lifting]     block_diagonal       set lifting_block_size (e.g. 64 or 256)")
        print("[Lifting]     banded               set lifting_band_width (e.g. 64 or 256)")
        print("[Lifting]     monarch              set lifting_monarch_blocks (e.g. 32 or 64)")
        print("[Lifting]")
        print("[Lifting]   Or train an uncompressed reference first and point")
        print("[Lifting]   `lifting_offdiag_mask_checkpoint` at its best_model.pt.")
        print("[Lifting]   Exiting.")
        print()
        sys.exit(1)

    if not checkpoint_path:
        _friendly_exit("lifting_offdiag_mask_checkpoint is empty")
    if not os.path.isfile(checkpoint_path):
        _friendly_exit("file does not exist")
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception as e:
        _friendly_exit(f"torch.load failed: {type(e).__name__}: {e}")
    # Unwrap state_dict
    state_dict = ckpt
    if isinstance(ckpt, dict):
        for key in ("model_state", "model"):
            inner = ckpt.get(key)
            if isinstance(inner, dict) and inner:
                state_dict = inner
                break
    if not isinstance(state_dict, dict) or not all(
        isinstance(v, torch.Tensor) for v in state_dict.values()
    ):
        _friendly_exit("could not unwrap state_dict from checkpoint")
    # Match keys like:
    #   layers.0.lifting_wavelet.predict_nets.<L>.<lin>.weight
    #   layers.0.lifting_reconstruct.decompose.predict_nets.<L>.<lin>.weight
    # Pull the first match per (level, role, lin_idx) — under shared_lifting_weights
    # both paths reference the same tensor, so deduplication via dict is safe.
    pattern = re.compile(
        r"^.*?\.(?:lifting_wavelet|lifting_reconstruct\.decompose)"
        r"\.(?P<role>predict|update)_nets"
        r"\.(?P<level>\d+)\.(?P<lin>\d+)\.weight$"
    )
    out: Dict[Tuple[int, str, int], torch.Tensor] = {}
    for key, tensor in state_dict.items():
        m = pattern.match(key)
        if m is None:
            continue
        triple = (int(m.group("level")), m.group("role"), int(m.group("lin")))
        if triple not in out:
            out[triple] = tensor.detach().to(torch.float32)
    if not out:
        _friendly_exit(
            f"no lifting predict/update weights found "
            f"(sample keys: {list(state_dict.keys())[:5]})"
        )
    return out


def _lifting_compression_group(level: int, num_levels: int) -> int:
    """3-group level-sharing assignment for the compressed lifting cascade.

    For levels=7, returns groups derived from analyze_lifting.py's cross-level
    cosine matrix on the L=1 / 5-epoch winner — adjacent levels share more
    direction (cos 0.74-0.82) and fall into a 3-block pattern. For other
    levels values, splits evenly into 3 groups by index. Re-running
    analyze_lifting.py at a different `levels` is recommended before relying
    on the heuristic split for that configuration."""
    if num_levels <= 3:
        return level  # one group per level — no meaningful sharing
    if num_levels == 7:
        return 0 if level <= 1 else (1 if level <= 4 else 2)
    third = num_levels / 3.0
    return 0 if level < third else (1 if level < 2 * third else 2)


class LiftingWaveletDecompose(nn.Module):
    """Learnable wavelet decomposition via parameterized lifting scheme.

    Split → Predict → Update at each level, with causal dilated access.
    Perfect reconstruction guaranteed by construction.
    """

    def __init__(
        self,
        levels: int,
        C: int,
        hidden_mult: int = 1,
        init_wavelet: str = 'haar',
        dropout: float = 0.0,
        linear_only: bool = False,
        device=None,
        dtype=None,
        stab_lifting_level_scaling: bool = False,
        wavelet_crawl: bool = False,
        wavelet_crawl_k: int = 3,
        lifting_diaglowrank: bool = False,
        lifting_level_sharing: bool = False,
        # Structural / top-k off-diagonal priors (Option B unified flag).
        # When set, replaces the unconstrained Linear(C, C) in the lifting
        # predict/update Sequentials with a constrained variant. See
        # tools/lifting_constraints.py for the supported `lifting_offdiag_structure`
        # values and their per-structure parameters.
        lifting_offdiag_structure: str = "none",
        lifting_block_size: int = 64,
        lifting_band_width: int = 64,
        lifting_monarch_blocks: int = 32,
        lifting_offdiag_density: float = 0.0,
        lifting_offdiag_mask_seed: int = 1337,
        lifting_reference_weights: Optional[Dict[Tuple[int, str, int], torch.Tensor]] = None,
        dilation_schedule: Optional[List[int]] = None,
    ):
        super().__init__()
        self.levels = levels
        # Dilation ladder: dyadic 2^l by default; an explicit schedule (sorted
        # positive ints, len == levels) generalizes it — prime-power bases,
        # fine-densified or pruned ladders. Lifting invertibility is
        # dilation-agnostic (the update step inverts exactly per level).
        if dilation_schedule is not None:
            if len(dilation_schedule) != levels:
                raise ValueError(
                    f"dilation_schedule length {len(dilation_schedule)} != levels {levels}")
            if any(int(d) < 1 for d in dilation_schedule):
                raise ValueError(
                    f"dilation_schedule must be positive ints: {dilation_schedule}")
            self.dilations = [int(d) for d in dilation_schedule]
        else:
            self.dilations = [1 << l for l in range(levels)]
        self.C = C
        self.hidden_mult = hidden_mult
        self.init_wavelet = init_wavelet
        self.linear_only = linear_only
        self.wavelet_crawl = wavelet_crawl
        self.wavelet_crawl_k = wavelet_crawl_k
        self.lifting_diaglowrank = lifting_diaglowrank
        self.lifting_level_sharing = lifting_level_sharing
        self.lifting_offdiag_structure = lifting_offdiag_structure
        self.lifting_block_size = lifting_block_size
        self.lifting_band_width = lifting_band_width
        self.lifting_monarch_blocks = lifting_monarch_blocks
        self.lifting_offdiag_density = lifting_offdiag_density
        self.lifting_offdiag_mask_seed = lifting_offdiag_mask_seed

        # Mutual exclusion: structural priors are incompatible with the existing
        # diaglowrank / level_sharing / linear_only / hidden_mult>1 paths.
        if lifting_offdiag_structure not in (None, "none"):
            if lifting_diaglowrank or lifting_level_sharing:
                raise ValueError(
                    "lifting_offdiag_structure is mutually exclusive with "
                    "lifting_diaglowrank and lifting_level_sharing."
                )
            if linear_only or hidden_mult != 1:
                raise ValueError(
                    "lifting_offdiag_structure requires linear_only=False "
                    "and hidden_mult=1 (the analyzed lifting configuration)."
                )

        # Compression validity: only supports the standard hidden_mult=1, non-
        # linear-only path. Other configurations weren't covered by the
        # analyze_lifting.py study and would need their own analysis.
        if (lifting_diaglowrank or lifting_level_sharing) and (
            linear_only or hidden_mult != 1
        ):
            raise ValueError(
                "lifting_diaglowrank / lifting_level_sharing require "
                "linear_only=False and hidden_mult=1 (the analyzed config)."
            )

        # Per-matrix-type ranks from analyze_lifting.py: three diagonal-dominant
        # types (avg diag energy 71-76%, cross-level cos 0.74-0.77) compress at
        # r=16. The outlier update_nets[L].3 (48.7% diag energy, 0.54 cross-
        # level cos) needs r=64 and is never level-shared.
        PREDICT_RANK = 16
        UPDATE_0_RANK = 16
        UPDATE_3_RANK = 64
        self._diaglowrank_ranks = (PREDICT_RANK, PREDICT_RANK, UPDATE_0_RANK, UPDATE_3_RANK)
        if wavelet_crawl:
            if wavelet_crawl_k % 2 != 1:
                raise ValueError(f"wavelet_crawl_k must be odd, got {wavelet_crawl_k}")
            # Precompute K distinct positive-integer offsets per level. At level 0
            # base_dilation=1 and a symmetric ±half spread would underflow into 0,
            # so we shift the window upward to keep all K offsets distinct and >=1.
            # The init biases the softmax toward whichever offset == base_dilation.
            half = wavelet_crawl_k // 2
            self._crawl_offsets = []
            base_idx_per_level = []
            for level in range(levels):
                base = self.dilations[level]
                min_off = max(1, base - half)
                offsets = list(range(min_off, min_off + wavelet_crawl_k))
                self._crawl_offsets.append(offsets)
                base_idx_per_level.append(offsets.index(base))
            self.dilation_logits = nn.Parameter(
                torch.zeros(levels, wavelet_crawl_k, device=device, dtype=dtype)
            )
            with torch.no_grad():
                for level, base_idx in enumerate(base_idx_per_level):
                    self.dilation_logits.data[level, base_idx] = 5.0

        hidden_dim = C * hidden_mult

        self.predict_nets = nn.ModuleList()
        self.update_nets = nn.ModuleList()

        # Compressed-lifting paths share three of four matrix types across level
        # groups (predict.0, predict.3, update.0). update.3 is per-level always.
        # Pre-build the shared module pool keyed by group when level_sharing.
        if lifting_diaglowrank and lifting_level_sharing:
            unique_groups = sorted({
                _lifting_compression_group(l, levels) for l in range(levels)
            })
            shared_lifting_modules = {
                g: {
                    'predict_0': DiagonalLowRankLinear(C, PREDICT_RANK, bias=True, device=device, dtype=dtype),
                    'predict_3': DiagonalLowRankLinear(C, PREDICT_RANK, bias=True, device=device, dtype=dtype),
                    'update_0':  DiagonalLowRankLinear(C, UPDATE_0_RANK, bias=True, device=device, dtype=dtype),
                }
                for g in unique_groups
            }
            # Init shared modules once (subsequent level reuses don't re-init)
            for g in unique_groups:
                pm = shared_lifting_modules[g]
                if init_wavelet == 'haar':
                    pm['predict_0'].init_identity(1.0)
                    pm['predict_3'].init_identity(1.0)
                    pm['update_0'].init_identity(1.0)
                elif init_wavelet == 'zero':
                    pm['predict_0'].init_zero()
                    pm['predict_3'].init_zero()
                    pm['update_0'].init_zero()
                elif init_wavelet == 'random':
                    pm['predict_0'].init_random()
                    pm['predict_3'].init_random()
                    pm['update_0'].init_random()
        else:
            shared_lifting_modules = None

        for level in range(levels):
            if linear_only:
                # Compression validity check above ensures linear_only is False
                # when compression is on, so this path is the original behavior.
                predict = nn.Linear(C, C, device=device, dtype=dtype)
                update = nn.Linear(C, C, device=device, dtype=dtype)

                if init_wavelet == 'haar':
                    nn.init.eye_(predict.weight)
                    nn.init.zeros_(predict.bias)
                    update.weight.data.copy_(0.5 * torch.eye(
                        C, device=device,
                        dtype=dtype if dtype else torch.float32))
                    nn.init.zeros_(update.bias)
                elif init_wavelet == 'zero':
                    nn.init.zeros_(predict.weight)
                    nn.init.zeros_(predict.bias)
                    nn.init.zeros_(update.weight)
                    nn.init.zeros_(update.bias)
                elif init_wavelet == 'random':
                    # Small-std random init for multi-basis diversity. Default Kaiming
                    # can cause NaN through the signal path in multi-basis mode; a tighter
                    # std with zero bias keeps the second wavelet's contribution bounded.
                    nn.init.normal_(predict.weight, std=0.01)
                    nn.init.zeros_(predict.bias)
                    nn.init.normal_(update.weight, std=0.01)
                    nn.init.zeros_(update.bias)
            elif lifting_diaglowrank:
                # Compressed Sequential: replace the two Linear(C, C) layers
                # at indices 0 and 3 with DiagonalLowRankLinear modules.
                if lifting_level_sharing:
                    g = _lifting_compression_group(level, levels)
                    predict_0 = shared_lifting_modules[g]['predict_0']
                    predict_3 = shared_lifting_modules[g]['predict_3']
                    update_0  = shared_lifting_modules[g]['update_0']
                else:
                    predict_0 = DiagonalLowRankLinear(C, PREDICT_RANK, bias=True, device=device, dtype=dtype)
                    predict_3 = DiagonalLowRankLinear(C, PREDICT_RANK, bias=True, device=device, dtype=dtype)
                    update_0  = DiagonalLowRankLinear(C, UPDATE_0_RANK, bias=True, device=device, dtype=dtype)
                # update[3] is the analyzer-flagged outlier — never shared, rank=64
                update_3 = DiagonalLowRankLinear(C, UPDATE_3_RANK, bias=True, device=device, dtype=dtype)

                predict = nn.Sequential(predict_0, nn.GELU(), nn.Dropout(dropout), predict_3)
                update  = nn.Sequential(update_0,  nn.GELU(), nn.Dropout(dropout), update_3)

                # Init for non-shared modules: shared modules were init'd above.
                if not lifting_level_sharing:
                    if init_wavelet == 'haar':
                        predict_0.init_identity(1.0)
                        predict_3.init_identity(1.0)
                        update_0.init_identity(1.0)
                    elif init_wavelet == 'zero':
                        predict_0.init_zero()
                        predict_3.init_zero()
                        update_0.init_zero()
                    elif init_wavelet == 'random':
                        predict_0.init_random()
                        predict_3.init_random()
                        update_0.init_random()
                # update_3 (per-level outlier) — init regardless of sharing
                if init_wavelet == 'haar':
                    update_3.init_identity(0.5)  # matches existing 0.5*I haar init for update[3]
                elif init_wavelet == 'zero':
                    update_3.init_zero()
                elif init_wavelet == 'random':
                    update_3.init_random()
            elif lifting_offdiag_structure not in (None, "none"):
                # Structural / top-k off-diagonal prior path. Replaces the four
                # Linear(C, C) in predict/update Sequentials with constrained
                # variants from tools/lifting_constraints.py. The validity
                # check at the top of __init__ ensures hidden_mult=1 (so
                # hidden_dim == C and these Linears are square).
                def _build_lifting_linear(role: str, lin_idx: int):
                    ref_w = None
                    if (
                        lifting_offdiag_structure == "magnitude_topk"
                        and lifting_reference_weights is not None
                    ):
                        ref_w = lifting_reference_weights.get((level, role, lin_idx))
                        if ref_w is None:
                            raise ValueError(
                                f"magnitude_topk: missing reference weight for "
                                f"(level={level}, role={role}, lin_idx={lin_idx}). "
                                f"Available keys: {sorted(lifting_reference_weights.keys())}"
                            )
                    return build_structured_lifting_linear(
                        C, C, lifting_offdiag_structure,
                        block_size=lifting_block_size,
                        band_width=lifting_band_width,
                        monarch_blocks=lifting_monarch_blocks,
                        reference_weight=ref_w,
                        density=lifting_offdiag_density,
                        seed=lifting_offdiag_mask_seed,
                        device=device, dtype=dtype,
                    )
                predict_0 = _build_lifting_linear("predict", 0)
                predict_3 = _build_lifting_linear("predict", 3)
                update_0  = _build_lifting_linear("update",  0)
                update_3  = _build_lifting_linear("update",  3)

                predict = nn.Sequential(predict_0, nn.GELU(), nn.Dropout(dropout), predict_3)
                update  = nn.Sequential(update_0,  nn.GELU(), nn.Dropout(dropout), update_3)

                # Haar-style init: predict_0/predict_3/update_0 → I, update_3 → 0.5*I.
                init_structured_lifting_linear(predict_0, init_wavelet, scale=1.0)
                init_structured_lifting_linear(predict_3, init_wavelet, scale=1.0)
                init_structured_lifting_linear(update_0,  init_wavelet, scale=1.0)
                init_structured_lifting_linear(
                    update_3, init_wavelet,
                    scale=0.5 if init_wavelet == "haar" else 1.0,
                )
            else:
                predict = nn.Sequential(
                    nn.Linear(C, hidden_dim, device=device, dtype=dtype),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, C, device=device, dtype=dtype),
                )
                update = nn.Sequential(
                    nn.Linear(C, hidden_dim, device=device, dtype=dtype),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, C, device=device, dtype=dtype),
                )

                if init_wavelet == 'haar':
                    nn.init.eye_(predict[0].weight[:C, :])
                    if hidden_mult > 1:
                        nn.init.normal_(predict[0].weight[C:, :], std=0.01)
                    nn.init.zeros_(predict[0].bias)
                    nn.init.eye_(predict[3].weight[:, :C])
                    if hidden_mult > 1:
                        nn.init.normal_(predict[3].weight[:, C:], std=0.01)
                    nn.init.zeros_(predict[3].bias)

                    nn.init.eye_(update[0].weight[:C, :])
                    if hidden_mult > 1:
                        nn.init.normal_(update[0].weight[C:, :], std=0.01)
                    nn.init.zeros_(update[0].bias)
                    nn.init.zeros_(update[3].weight)
                    update[3].weight.data[:, :C] = 0.5 * torch.eye(
                        C, device=device, dtype=dtype if dtype else torch.float32)
                    if hidden_mult > 1:
                        nn.init.normal_(update[3].weight[:, C:], std=0.01)
                    nn.init.zeros_(update[3].bias)

                elif init_wavelet == 'zero':
                    nn.init.zeros_(predict[3].weight)
                    nn.init.zeros_(predict[3].bias)
                    nn.init.zeros_(update[3].weight)
                    nn.init.zeros_(update[3].bias)
                elif init_wavelet == 'random':
                    # Small-std random init for multi-basis diversity; see comment above.
                    # Targets both Linear layers in the Sequential (predict[0] and predict[3]).
                    nn.init.normal_(predict[0].weight, std=0.01)
                    nn.init.zeros_(predict[0].bias)
                    nn.init.normal_(predict[3].weight, std=0.01)
                    nn.init.zeros_(predict[3].bias)
                    nn.init.normal_(update[0].weight, std=0.01)
                    nn.init.zeros_(update[0].bias)
                    nn.init.normal_(update[3].weight, std=0.01)
                    nn.init.zeros_(update[3].bias)

            if stab_lifting_level_scaling:
                # Damp higher-level (longer-range) interactions where signal-to-noise
                # is weaker. Equivalent to predict_scale = update_scale = 1/(1 + 0.1*l).
                lvl_scale = 1.0 / (1.0 + level * 0.1)
                with torch.no_grad():
                    if linear_only:
                        predict.weight.data.mul_(lvl_scale)
                        update.weight.data.mul_(lvl_scale)
                    elif lifting_diaglowrank:
                        # update[3] is per-level — safe to scale every iteration.
                        # predict[3] is shared across a level group when
                        # lifting_level_sharing — scaling it per-level would
                        # compound across levels in the same group, so only
                        # scale once per group (the first level).
                        update[3].scale_by(lvl_scale)
                        if (not lifting_level_sharing) or (
                            level == 0 or
                            _lifting_compression_group(level, levels) !=
                            _lifting_compression_group(level - 1, levels)
                        ):
                            predict[3].scale_by(lvl_scale)
                    elif lifting_offdiag_structure not in (None, "none"):
                        # StructuredLinear has .weight (mask is reapplied at forward);
                        # MonarchLinear has .scale_by() that scales the L factor.
                        for net in (predict, update):
                            mod = net[3]
                            if isinstance(mod, MonarchLinear):
                                mod.scale_by(lvl_scale)
                            else:
                                mod.weight.data.mul_(lvl_scale)
                    else:
                        predict[3].weight.data.mul_(lvl_scale)
                        update[3].weight.data.mul_(lvl_scale)

            self.predict_nets.append(predict)
            self.update_nets.append(update)

        self.inv_sqrt2 = 0.7071067811865476

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        details: List[torch.Tensor] = []
        cur = x

        for level in range(self.levels):
            base_dilation = self.dilations[level]
            T = cur.shape[1]

            if self.wavelet_crawl:
                K = self.wavelet_crawl_k
                offsets = self._crawl_offsets[level]  # K contiguous positive ints
                weights = F.softmax(self.dilation_logits[level], dim=0).to(cur.dtype)
                min_d, max_d = offsets[0], offsets[-1]
                # Exact causal depthwise 1D convolution:
                # odd[t] = sum_{k=0..K-1} w[k] * cur[t - (min_d + k)]
                # Replaces K full-tensor Python slice/mul/add ops per level with
                # a single fused depthwise conv1d (bit-equivalent to fp32 1e-6).
                C_cur = cur.shape[2]
                x_ct = cur.transpose(1, 2)
                padded = F.pad(x_ct, (max_d, 0))[:, :, :T + max_d - min_d]
                w = weights.flip(0).view(1, 1, K).expand(C_cur, 1, K)
                odd = F.conv1d(padded, w, groups=C_cur).transpose(1, 2)
            else:
                padded = F.pad(cur, (0, 0, base_dilation, 0))
                odd = padded[:, :-base_dilation, :]

            even = cur

            predicted = self.predict_nets[level](even)
            detail = (odd - predicted) * self.inv_sqrt2

            update = self.update_nets[level](detail)
            approx = (even + update) * self.inv_sqrt2

            details.append(detail)
            cur = approx

        return cur, details

    def max_lags(self) -> List[int]:
        """Maximum causal lag (ring-buffer length) required at each level."""
        if self.wavelet_crawl:
            return [self._crawl_offsets[level][-1] for level in range(self.levels)]
        return [int(self.dilations[level]) for level in range(self.levels)]

    def forward_prefill_cache(self, x: torch.Tensor):
        """Vectorized prefill forward that also snapshots per-level ring buffers
        for bit-exact O(1)-per-token streaming decode."""
        B, T, C_cur = x.shape
        details: List[torch.Tensor] = []
        rings: List[torch.Tensor] = []
        ptrs: List[int] = []
        cur = x

        for level in range(self.levels):
            base_dilation = self.dilations[level]
            max_d = self._crawl_offsets[level][-1] if self.wavelet_crawl else int(base_dilation)

            # Snapshot trailing max_d vectors of cur (left-padded with zeros if T < max_d)
            # so index (0 - lag) % max_d == max_d - lag holds cur[:, T - lag, :].
            ring = torch.zeros(B, max_d, C_cur, device=cur.device, dtype=cur.dtype)
            take = min(T, max_d)
            if take > 0:
                ring[:, max_d - take:, :] = cur[:, T - take:, :]
            rings.append(ring)
            ptrs.append(0)

            if self.wavelet_crawl:
                K = self.wavelet_crawl_k
                offsets = self._crawl_offsets[level]
                weights = F.softmax(self.dilation_logits[level], dim=0).to(cur.dtype)
                min_d = offsets[0]
                x_ct = cur.transpose(1, 2)
                padded = F.pad(x_ct, (max_d, 0))[:, :, :T + max_d - min_d]
                w = weights.flip(0).view(1, 1, K).expand(C_cur, 1, K)
                odd = F.conv1d(padded, w, groups=C_cur).transpose(1, 2)
            else:
                padded = F.pad(cur, (0, 0, base_dilation, 0))
                odd = padded[:, :-base_dilation, :]

            even = cur
            predicted = self.predict_nets[level](even)
            detail = (odd - predicted) * self.inv_sqrt2
            update = self.update_nets[level](detail)
            approx = (even + update) * self.inv_sqrt2

            details.append(detail)
            cur = approx

        return cur, details, rings, ptrs

    def forward_step(self, x_t: torch.Tensor, rings: List[torch.Tensor], ptrs: List[int]):
        """O(1)-per-token causal lifting step on x_t of shape [B, 1, C].
        Reads exact historical lags from per-level ring buffers and advances ptrs in-place."""
        details: List[torch.Tensor] = []
        cur = x_t  # [B, 1, C]

        for level in range(self.levels):
            ring = rings[level]  # [B, max_d, C]
            md = ring.shape[1]
            ptr = ptrs[level]

            if self.wavelet_crawl:
                offsets = self._crawl_offsets[level]
                weights = F.softmax(self.dilation_logits[level], dim=0).to(cur.dtype)
                idxs = [(ptr - o) % md for o in offsets]
                gathered = ring[:, idxs, :]  # [B, K, C]
                odd = torch.einsum('k,bkc->bc', weights, gathered).unsqueeze(1)
            else:
                d = self.dilations[level]
                odd = ring[:, (ptr - d) % md, :].unsqueeze(1)

            # Push current input into ring at ptr (evicting lag max_d + 1)
            ring[:, ptr, :] = cur.squeeze(1)
            ptrs[level] = (ptr + 1) % md

            even = cur
            predicted = self.predict_nets[level](even)
            detail = (odd - predicted) * self.inv_sqrt2
            update = self.update_nets[level](detail)
            approx = (even + update) * self.inv_sqrt2

            details.append(detail)
            cur = approx

        return cur, details

class LiftingWaveletReconstruct(nn.Module):
    """Inverse lifting wavelet transform. Shares P/U networks with Decompose."""

    def __init__(self, decompose_module: LiftingWaveletDecompose):
        super().__init__()
        self.decompose = decompose_module
        self.inv_sqrt2 = 0.7071067811865476
        self.sqrt2 = 1.4142135623730951

    def forward(self, approx: torch.Tensor, details: List[torch.Tensor]) -> torch.Tensor:
        cur = approx
        num_levels = len(details)
        for level in range(num_levels - 1, -1, -1):
            detail = details[level]
            update = self.decompose.update_nets[level](detail)
            cur = cur * self.sqrt2 - update
        return cur

class MultiBasisLiftingWavelet(nn.Module):
    """K parallel learnable lifting wavelets with per-scale learned blending.

    Each constituent wavelet runs in parallel; outputs are blended scale-by-scale
    via softmax(basis_weights). Init biases the softmax toward wavelet 0 so
    initial behavior matches a single wavelet (other bases learn into use).
    """

    def __init__(self, levels: int, C: int, hidden_mult: int, inits: List[str],
                 dropout: float, linear_only: bool, device=None, dtype=None,
                 stab_lifting_level_scaling: bool = False,
                 wavelet_crawl: bool = False, wavelet_crawl_k: int = 3):
        super().__init__()
        self.K = len(inits)
        self.levels = levels
        self.wavelets = nn.ModuleList([
            LiftingWaveletDecompose(
                levels=levels, C=C, hidden_mult=hidden_mult,
                init_wavelet=init, dropout=dropout, linear_only=linear_only,
                device=device, dtype=dtype,
                stab_lifting_level_scaling=stab_lifting_level_scaling,
                wavelet_crawl=wavelet_crawl, wavelet_crawl_k=wavelet_crawl_k,
            ) for init in inits
        ])
        self.basis_weights = nn.Parameter(
            torch.zeros(self.K, levels + 1, device=device, dtype=dtype)
        )
        with torch.no_grad():
            self.basis_weights.data[0, :] = 10.0

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        outs = [w(x) for w in self.wavelets]
        weights = F.softmax(self.basis_weights, dim=0)  # (K, levels+1)
        approx = sum(weights[k, 0] * outs[k][0] for k in range(self.K))
        num_levels = len(outs[0][1])
        details = [
            sum(weights[k, lvl + 1] * outs[k][1][lvl] for k in range(self.K))
            for lvl in range(num_levels)
        ]
        return approx, details

class MultiBasisLiftingReconstruct(nn.Module):
    """K parallel reconstruction paths blended with the multi-basis softmax weights.

    Each constituent wavelet's reconstruct is applied to the (mixer-processed)
    coefficients, then outputs are blended with the same softmax over basis_weights
    as decomposition (using the approx-level row, since reconstruction starts from approx).
    """

    def __init__(self, multi_basis: MultiBasisLiftingWavelet):
        super().__init__()
        self.multi_basis = multi_basis  # weight source (no extra params)
        self.reconstructs = nn.ModuleList([
            LiftingWaveletReconstruct(w) for w in multi_basis.wavelets
        ])

    def forward(self, approx: torch.Tensor, details: List[torch.Tensor]) -> torch.Tensor:
        outs = [r(approx, details) for r in self.reconstructs]
        weights = F.softmax(self.multi_basis.basis_weights, dim=0)
        return sum(weights[k, 0] * outs[k] for k in range(self.multi_basis.K))

# ==============================================================================
# 4. SPECTRAL MIXER
# ==============================================================================

_MIXER_GATE_ACTIVATIONS = {
    "sigmoid": torch.sigmoid,
    "silu": F.silu,
    "gelu": F.gelu,
    "relu": F.relu,
}

class CoefficientShrinkage(nn.Module):
    """Kiruluta's learnable coefficient operation, applied directly to the
    stacked wavelet coefficients (B, T, S, Cp) with per-scale, per-channel
    parameters:  phi(z) = gamma * sign(z) * relu(|z| - lambda) * cos(theta).

    - lambda >= 0 via softplus; lam_raw init -10 -> softplus ~= 4.5e-5, an
      effectively-zero threshold at start.
    - gamma init 1, theta init 0 -> phi(z) ~= z at init (identity up to the
      ~1e-5 threshold), so insertion is a safe perturbation that learns away
      from identity — same philosophy as the mixer / routing identity inits.
    - On REAL coefficients cos(theta) reduces to a bounded gain redundant with
      gamma; kept for fidelity to the WLM formulation (true phase belongs to
      the complex-mixer variant, where this module is not wired).
    - Soft-thresholding is the proximal operator of an l1 penalty on the
      coefficients (Donoho-Johnstone wavelet shrinkage), i.e. a learned
      sparsity prior — the regularization reading of this experiment.

    Modes (config `coefficient_shrinkage`): 'pre' (before the mixer), 'post'
    (after the mixer), 'replace' (phi IS the coefficient computation; the
    per-scale mixers and cross-scale routing are not allocated at all).
    """

    def __init__(self, S: int, Cp: int, device=None, dtype=None):
        super().__init__()
        self.lam_raw = nn.Parameter(torch.full((S, Cp), -10.0, device=device, dtype=dtype))
        self.gamma = nn.Parameter(torch.ones(S, Cp, device=device, dtype=dtype))
        self.theta = nn.Parameter(torch.zeros(S, Cp, device=device, dtype=dtype))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        lam = F.softplus(self.lam_raw)
        return self.gamma * torch.sign(z) * F.relu(z.abs() - lam) * torch.cos(self.theta)

class GatedSpectralMixer(nn.Module):
    def __init__(self, Cp: int, num_blocks: int, rank: int = 4, eps: float = 1e-3,
                 use_mixer_gate: bool = True, mixer_gate_activation: str = "sigmoid",
                 add_bias: bool = False, device=None, dtype=None,
                 stab_spectral_norm: bool = False,
                 stab_mixer_eps_scaling: bool = False):
        super().__init__()
        self.Cp = Cp
        self.use_mixer_gate = use_mixer_gate
        if stab_mixer_eps_scaling:
            eps = eps / math.sqrt(Cp)
        self.mixer = nn.Linear(Cp, Cp, bias=False, device=device, dtype=dtype)
        if use_mixer_gate:
            if mixer_gate_activation not in _MIXER_GATE_ACTIVATIONS:
                raise ValueError(f"Unknown mixer_gate_activation: {mixer_gate_activation!r}. "
                                 f"Options: {list(_MIXER_GATE_ACTIVATIONS.keys())}")
            self.gate_activation = _MIXER_GATE_ACTIVATIONS[mixer_gate_activation]
            self.gate = nn.Linear(Cp, Cp, bias=False, device=device, dtype=dtype)

        if rank > 0:
            self.U = nn.Parameter(torch.empty(Cp, rank, device=device, dtype=dtype))
            self.V = nn.Parameter(torch.empty(Cp, rank, device=device, dtype=dtype))
        else:
            self.U = None
            self.V = None

        if add_bias:
            self.bias = nn.Parameter(torch.zeros(Cp, device=device, dtype=dtype))
        else:
            self.bias = None

        self.reset_parameters(eps)

        if stab_spectral_norm:
            # Constrain mixer to ||W||_2 = 1 (largest singular value); prevents
            # signal amplification through the mixer that drove NaN at depth/LR.
            self.mixer = parametrize_spectral_norm(self.mixer)

    def reset_parameters(self, eps=1e-3):
        with torch.no_grad():
            self.mixer.weight.data.copy_(torch.eye(self.Cp, device=self.mixer.weight.device))
            self.mixer.weight.data.add_(torch.randn_like(self.mixer.weight) * eps)
            if self.use_mixer_gate:
                nn.init.normal_(self.gate.weight, std=0.02)
            if self.U is not None:
                nn.init.normal_(self.U, std=0.01)
                nn.init.normal_(self.V, std=0.01)

    def forward(self, X_spec: torch.Tensor, gate_input: torch.Tensor = None,
                cached_gate: torch.Tensor = None, return_gate: bool = False):
        signal = self.mixer(X_spec)
        gate = None
        if self.use_mixer_gate:
            if cached_gate is not None:
                gate = cached_gate  # reuse a gate computed on an earlier step
            else:
                gi = gate_input if gate_input is not None else X_spec
                gate = self.gate_activation(self.gate(gi))
            out = signal * gate
        else:
            out = signal
        if self.U is not None:
            mid = torch.matmul(X_spec, self.V)
            out = out + torch.matmul(mid, self.U.t())
        if self.bias is not None:
            out = out + self.bias
        if return_gate:
            return out, gate
        return out

class PerScaleMixer(nn.Module):
    """Wraps GatedSpectralMixer with Cp <-> width projections for asymmetric
    per-scale capacity. When width == Cp, projections are skipped (no overhead)."""

    def __init__(self, Cp: int, width: int, num_blocks: int = 1, rank: int = 4,
                 eps: float = 1e-3, use_mixer_gate: bool = True,
                 mixer_gate_activation: str = "sigmoid", add_bias: bool = False,
                 device=None, dtype=None,
                 stab_spectral_norm: bool = False,
                 stab_mixer_eps_scaling: bool = False):
        super().__init__()
        self.Cp = Cp
        self.width = width
        if width != Cp:
            self.proj_in = nn.Linear(Cp, width, bias=False, device=device, dtype=dtype)
            self.proj_out = nn.Linear(width, Cp, bias=False, device=device, dtype=dtype)
            with torch.no_grad():
                nn.init.normal_(self.proj_in.weight, std=1.0 / math.sqrt(Cp))
                nn.init.normal_(self.proj_out.weight, std=1.0 / math.sqrt(width))
        else:
            self.proj_in = None
            self.proj_out = None
        self.mixer = GatedSpectralMixer(
            Cp=width, num_blocks=num_blocks, rank=rank, eps=eps,
            use_mixer_gate=use_mixer_gate, mixer_gate_activation=mixer_gate_activation,
            add_bias=add_bias, device=device, dtype=dtype,
            stab_spectral_norm=stab_spectral_norm,
            stab_mixer_eps_scaling=stab_mixer_eps_scaling,
        )

    def forward(self, X: torch.Tensor, gate_input: torch.Tensor = None,
                cached_gate: torch.Tensor = None, return_gate: bool = False):
        if self.proj_in is not None:
            X = self.proj_in(X)
            if gate_input is not None:
                gate_input = self.proj_in(gate_input)
        out = self.mixer(X, gate_input=gate_input,
                         cached_gate=cached_gate, return_gate=return_gate)
        if return_gate:
            Y, gate = out
            if self.proj_out is not None:
                Y = self.proj_out(Y)
            return Y, gate
        if self.proj_out is not None:
            out = self.proj_out(out)
        return out

# ==============================================================================
# 5. FEED-FORWARD (MLP)
# ==============================================================================

class FeedForward(nn.Module):
    def __init__(self, C, expansion=2, dropout_mlp=0.0, hidden_layers=2,
                 stab_ff_scaling: bool = False,
                 mlp_offdiag_structure: str = "none",
                 mlp_block_size: int = 64,
                 mlp_band_width: int = 64,
                 mlp_pq_density: float = 0.1,
                 mlp_pq_mode: str = "structural"):
        super().__init__()
        hidden_dim = C * expansion

        def _make_linear(in_f, out_f):
            if mlp_offdiag_structure in (None, "none"):
                return nn.Linear(in_f, out_f)
            return build_structured_mlp_linear(
                in_f, out_f, mlp_offdiag_structure,
                block_size=mlp_block_size,
                band_width=mlp_band_width,
                pq_density=mlp_pq_density,
                pq_mode=mlp_pq_mode,
                tile_C=C,
                outer_dim=hidden_dim,
            )

        layers = []
        layers.append(_make_linear(C, hidden_dim))
        for _ in range(hidden_layers - 2):
            layers.append(nn.GELU())
            layers.append(_make_linear(hidden_dim, hidden_dim))
        if hidden_layers >= 2:
            layers.append(nn.GELU())
        layers.append(_make_linear(hidden_dim, C))
        layers.append(nn.Dropout(dropout_mlp))
        self.net = nn.Sequential(*layers)
        final_linear = self.net[-2]
        with torch.no_grad():
            if stab_ff_scaling:
                # Xavier-like: keep variance constant regardless of hidden_dim.
                # Replaces fixed 0.02 which doesn't scale with MLP expansion.
                final_linear.weight.mul_(1.0 / math.sqrt(hidden_dim))
            else:
                final_linear.weight.mul_(0.02)
            final_linear.bias.zero_()
            if hasattr(final_linear, '_struct_mask'):
                final_linear.weight.mul_(final_linear._struct_mask)

    def forward(self, x):
        return self.net(x)

# ==============================================================================
# 5b. PRODUCT KEY MEMORY (PKM)
# ==============================================================================

class ProductKeyMemory(nn.Module):
    """Product Key Memory (Lample et al. 2019).

    Splits the query into two halves, each matched against a codebook of
    sqrt(num_keys) sub-keys. The top-k product scores index into a value
    table of num_keys entries. This gives O(2*sqrt(num_keys)) lookup cost
    instead of O(num_keys).
    """

    def __init__(self, C: int, num_keys: int = 529, pkm_top_k: int = 32,
                 pkm_heads: int = 1, device=None, dtype=None):
        super().__init__()
        self.C = C
        self.num_keys = num_keys
        self.top_k = pkm_top_k
        self.heads = pkm_heads
        self.head_dim = C // pkm_heads

        # Sub-key size: sqrt(num_keys) entries per half
        self.sub_keys = int(math.sqrt(num_keys))
        assert self.sub_keys ** 2 == num_keys, \
            f"num_keys ({num_keys}) must be a perfect square"

        half_dim = self.head_dim // 2
        # Per-half top-k is clamped to sub_keys (can't retrieve more than exist)
        self.half_k = min(self.top_k, self.sub_keys)

        # Query projection: input -> two half-queries per head
        self.query_proj = nn.Linear(C, pkm_heads * self.head_dim, bias=False,
                                    device=device, dtype=dtype)

        # Two codebooks of sub-keys per head
        self.keys_a = nn.Parameter(
            torch.randn(pkm_heads, self.sub_keys, half_dim,
                        device=device, dtype=dtype) * 0.02)
        self.keys_b = nn.Parameter(
            torch.randn(pkm_heads, self.sub_keys, half_dim,
                        device=device, dtype=dtype) * 0.02)

        # Value table: num_keys entries per head, each maps to head_dim
        self.values = nn.EmbeddingBag(
            num_keys * pkm_heads, C, mode='sum',
            device=device, dtype=dtype)
        nn.init.normal_(self.values.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # Project to queries: [B, T, heads, head_dim]
        q = self.query_proj(x).view(B, T, self.heads, self.head_dim)

        # Split each query into two halves
        half = self.head_dim // 2
        q_a = q[..., :half]  # [B, T, heads, half]
        q_b = q[..., half:]  # [B, T, heads, half]

        # Score against sub-key codebooks: [B, T, heads, sub_keys]
        scores_a = torch.einsum('bthd,hsd->bths', q_a, self.keys_a)
        scores_b = torch.einsum('bthd,hsd->bths', q_b, self.keys_b)

        # Top-k from each half (clamped to sub_keys)
        top_a_scores, top_a_idx = scores_a.topk(self.half_k, dim=-1)  # [B,T,H,hk]
        top_b_scores, top_b_idx = scores_b.topk(self.half_k, dim=-1)

        # Product scores: all hk*hk combinations -> top-k of those
        prod_scores = top_a_scores.unsqueeze(-1) + top_b_scores.unsqueeze(-2)
        prod_scores_flat = prod_scores.view(B, T, self.heads, -1)  # [B,T,H,hk*hk]

        # Combined indices: a_idx * sub_keys + b_idx
        prod_idx = (top_a_idx.unsqueeze(-1) * self.sub_keys +
                    top_b_idx.unsqueeze(-2))
        prod_idx_flat = prod_idx.view(B, T, self.heads, -1)

        # Select final top-k from hk*hk candidates
        final_top_k = min(self.top_k, prod_scores_flat.size(-1))
        final_scores, final_pos = prod_scores_flat.topk(final_top_k, dim=-1)
        final_idx = prod_idx_flat.gather(-1, final_pos)

        # Softmax weights over final top-k
        weights = F.softmax(final_scores.float(), dim=-1).to(x.dtype)

        # Offset indices per head for the shared EmbeddingBag
        head_offsets = torch.arange(self.heads, device=x.device) * self.num_keys
        final_idx = final_idx + head_offsets.view(1, 1, -1, 1)

        # Weighted lookup: flatten for EmbeddingBag
        flat_idx = final_idx.reshape(-1, final_top_k)
        flat_w = weights.reshape(-1, final_top_k)

        out = self.values(flat_idx, per_sample_weights=flat_w)  # [B*T*H, C]
        out = out.view(B, T, self.heads, C)

        # Sum across heads
        return out.sum(dim=2)  # [B, T, C]

# ==============================================================================
# 5b. FAST-WEIGHT PRODUCT KEY MEMORY (FwPKM)
# ==============================================================================

class _RMSNorm(nn.Module):
    """Bias-free RMSNorm. Mirrors Qwen3NextMemRMSNorm (reference qwen3_next_mem.py:410-427)."""

    def __init__(self, C, eps=1e-6, device=None, dtype=None):
        super().__init__()
        self.eps = eps
        # ZERO-init, gain applied as (1 + weight). Identical to ones-init * weight at
        # step 0, but NOT under weight decay: theirs decays the gain toward 1, a ones-init
        # would decay it toward 0. Reference: qwen3_next_mem.py:413 (zeros) and :422
        # ((1.0 + weight)), with the init hook at :1477-1479.
        self.weight = nn.Parameter(torch.zeros(C, device=device, dtype=dtype))

    def forward(self, x):
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).to(x.dtype)


class FastWeightPKM(nn.Module):
    """Fast-weight Product Key Memory — ported to match the SakanaAI reference implementation
    (`fast-weight-product-key-memory`, src/models/fwpkm/fwpkm.py + qwen3_next_mem.py).

    Every method below mirrors a named method there; the residual differences are catalogued
    in plans/fwpkm_reference_comparison.md. The correspondence, ours -> theirs:
        get_fw_named_params  -> fwpkm.py:97      score_transform     -> fwpkm.py:105
        marginal_entropy     -> fwpkm.py:117     retrieve_values     -> fwpkm.py:149
        compute_mem_loss     -> fwpkm.py:200     compute_addr_loss   -> fwpkm.py:233
        update_fw_param      -> fwpkm.py:266     update_fw           -> fwpkm.py:274
        compute_qk_scores    -> fwpkm.py:853     get_indices         -> fwpkm.py:871
        forward chunk loop   -> fwpkm.py:395 (forward_wo_past)
    The projections/norms/gate that the reference keeps in its decoder layer
    (qwen3_next_mem.py:1032-1084, applied 1197-1330) live inside this module instead — same
    operations in the same order, encapsulated rather than spread across the block.

    FAST WEIGHTS RESET PER FORWARD BY DEFAULT, exactly as the reference does: both
    forward_wo_past (fwpkm.py:427) and forward_w_past (fwpkm.py:616) re-seed from
    get_fw_named_params(), and their past_key_values (fwpkm.py:788) carries only leftover
    TOKENS, never weights. `persist_state=True` opts into carrying the evolved weights across
    calls — our own adaptation, needed because our windows are 256 tokens against their 32K,
    and the ONLY intentional structural divergence.
    """

    def __init__(self, C: int, num_keys: int = 5625, top_k: int = 32,
                 heads: int = 1, chunk_size: int = 64, idw_eps: float = 1e-3,
                 lookahead: int = 1, learning_rate: float = 1.0, weight_decay: float = 0.0,
                 addr_loss_weight: float = 1.0, second_order: bool = True,
                 persist_state: bool = False, compress_value: str = "zero_mean",
                 grad_clip: bool = False, fp32_fw: bool = True,
                 score_temperature: float = 1.0, device=None, dtype=None):
        super().__init__()
        self.subsize = int(math.isqrt(num_keys))
        if self.subsize ** 2 != num_keys:
            raise ValueError(f"num_keys ({num_keys}) must be a perfect square")
        if self.subsize < top_k:
            raise ValueError(f"sqrt(num_keys)={self.subsize} < top_k={top_k}: per-half top-k "
                             "would clamp, testing a narrower lookup than configured")
        self.size = num_keys
        self.C, self.heads, self.topk = C, heads, top_k
        self.k_dim = C                       # per-head query width (reference: mem_k_dim)
        self.v_dim = C                       # reference: mem_v_dim
        self.chunk_size, self.idw_eps, self.lookahead = chunk_size, idw_eps, lookahead
        self.learning_rate, self.weight_decay = learning_rate, weight_decay
        self.addr_loss_weight, self.second_order = addr_loss_weight, second_order
        self.persist_state, self.compress_value = persist_state, compress_value
        self.grad_clip, self.fp32_fw = grad_clip, fp32_fw
        self.score_temperature = score_temperature
        self.fast_updates = True             # train.py's benchmark guard toggles THIS name

        # --- slow weights: reference keeps these in the decoder layer ---
        self.norm_q = _RMSNorm(C, device=device, dtype=dtype)   # qwen3_next_mem.py:1034
        self.norm_v = _RMSNorm(C, device=device, dtype=dtype)   # :1039
        self.norm_g = _RMSNorm(C, device=device, dtype=dtype)   # :1080
        self.norm_o = _RMSNorm(C, device=device, dtype=dtype)   # :1083
        self.proj_q = nn.Linear(C, heads * self.k_dim, bias=False, device=device, dtype=dtype)
        self.proj_v = nn.Linear(C, self.v_dim, bias=False, device=device, dtype=dtype)
        self.proj_g = nn.Linear(C, 8, bias=False, device=device, dtype=dtype)  # :1081, mean()'d
        self.proj_o = nn.Linear(self.v_dim, C, bias=False, device=device, dtype=dtype)

        # --- fast weights. Shapes and init copy fwpkm.py:87-95 exactly. Note VALUES ARE
        # SHARED ACROSS HEADS there (size, v_dim), not (size*heads, v_dim). ---
        self.keys = nn.Parameter(torch.zeros(2 * heads * self.subsize, self.k_dim // 2,
                                             device=device, dtype=dtype))
        self.values = nn.Parameter(torch.zeros(self.size, self.v_dim, device=device, dtype=dtype))
        self.reset_parameters()

        self._state = None                   # persisted fast weights, when persist_state
        self._addr_aux = None                # last chunk's addressing loss, for logging

    def reset_parameters(self):
        """fwpkm.py:90-96 — uniform keys, normal values."""
        bound = 1 / math.sqrt(self.k_dim)
        nn.init.uniform_(self.keys, a=-bound, b=bound)
        nn.init.normal_(self.values, mean=0, std=self.v_dim ** -0.5)

    def reset_fast_weights(self):
        self._state = None
        self._addr_aux = None

    def get_fw_named_params(self):
        """fwpkm.py:97-104."""
        d = OrderedDict()
        for n, p in (("keys", self.keys), ("values", self.values)):
            d[n] = p.float() if self.fp32_fw else p
        return d

    def score_transform(self, scores):
        """fwpkm.py:105-116 (softmax branch)."""
        return F.softmax(scores / self.score_temperature, dim=-1).type_as(scores)

    def compute_marginal_entropy(self, M, epsilon=1e-8):
        """fwpkm.py:117-147. Mask non-top-k to -inf, softmax over the FULL subsize, mean the
        rows into a marginal, return its entropy."""
        if self.addr_loss_weight == 0.0:
            return torch.tensor(0.0, device=M.device, dtype=M.dtype)
        topk_values, _ = torch.topk(M, self.topk, dim=1)
        threshold = topk_values[:, -1].unsqueeze(1)
        M = torch.where(M >= threshold, M, torch.full_like(M, float("-inf"))).float()
        P = F.softmax(M, dim=1)
        P_bar = torch.mean(P, dim=0)
        return -torch.sum(P_bar * torch.log(P_bar + epsilon))

    def compute_qk_scores(self, q, k):
        """fwpkm.py:853-869, IDW branch: -log(1e-3 + ||q-k||^2) via cdist."""
        q_perm = q.permute(1, 0, 2)
        dists = torch.cdist(q_perm, k, p=2).permute(1, 0, 2)
        return -torch.log(self.idw_eps + dists.pow(2))

    def get_indices(self, query, keys):
        """fwpkm.py:871-934. query (BT,heads,k_dim); keys (2*heads*subsize, k_dim//2)."""
        BT, topk, half = query.size(0), self.topk, self.k_dim // 2
        keys = keys.view(self.heads, 2, -1, half)
        s1 = self.compute_qk_scores(query[:, :, :half], keys[:, 0])
        s2 = self.compute_qk_scores(query[:, :, half:], keys[:, 1])
        t1, i1 = s1.topk(topk, dim=2)
        t2, i2 = s2.topk(topk, dim=2)
        all_scores = (t1.view(BT, self.heads, topk, 1) + t2.view(BT, self.heads, 1, topk)
                      ).view(BT, self.heads, topk ** 2)
        all_indices = (i1.view(BT, self.heads, topk, 1) * self.subsize
                       + i2.view(BT, self.heads, 1, topk)).view(BT, self.heads, topk ** 2)
        scores, best = torch.topk(all_scores, k=topk, dim=2, sorted=True)
        return scores, all_indices.gather(2, best), i1, i2, s1, s2

    def retrieve_values(self, query, fw):
        """fwpkm.py:149-198. Values are shared across heads; the sum runs over heads*topk."""
        B, T = query.shape[:2]
        scores, indices, i1, i2, s1, s2 = self.get_indices(
            query.reshape(B * T, self.heads, self.k_dim), fw["keys"])
        normed = self.score_transform(scores.view(B * T, self.heads * self.topk))
        flat = indices.view(B * T, self.heads * self.topk)
        vals = (fw["values"][flat] * normed.unsqueeze(-1)).sum(1)     # == xformers_embedding_bag
        return dict(retrieved=vals, indices=indices, normed_scores=normed,
                    sub_indices1=i1, sub_indices2=i2, all_sub_scores1=s1, all_sub_scores2=s2)

    def compute_mem_loss(self, hyp, ref, loss_weights=None):
        """fwpkm.py:200-231. Per-example MSE meaned over features, optionally gate-weighted."""
        losses = F.mse_loss(hyp, ref, reduction="none").mean(dim=-1)
        if loss_weights is not None:
            losses = losses * loss_weights
        return losses

    def compute_addr_loss(self, s1, s2):
        """fwpkm.py:233-264."""
        s1 = s1.reshape(-1, self.subsize)
        s2 = s2.reshape(-1, self.subsize)
        return self.addr_loss_weight * (-self.compute_marginal_entropy(s1)
                                        - self.compute_marginal_entropy(s2))

    def update_fw_param(self, p, g, lr, wd):
        """fwpkm.py:266-273, SGD with decoupled weight decay."""
        return p - lr * (g + wd * p)

    def update_fw(self, fw, num_samples, indices, mem_loss, addr_loss):
        """fwpkm.py:274-368. Autograd on the LOCAL losses, with create_graph in training so
        the LM loss can differentiate through the update (second-order TTT)."""
        mem_loss = mem_loss * 0.5                                     # fwpkm.py:299
        cg = self.second_order and self.training
        if addr_loss is not None:
            # retain_graph=True is REQUIRED, not optional. These local grads traverse the
            # OUTER graph (q/v come from the slow projections), and with create_graph=False
            # autograd would free it here — the subsequent LM-loss backward then dies with
            # "Trying to backward through the graph a second time". create_graph=True
            # implies retain, which is why the reference never needs it (their
            # create_graph=self.training is always True in training); we must be explicit
            # so the second_order=False fallback works too.
            addr_grads = torch.autograd.grad(addr_loss, tuple(fw.values()),
                                             create_graph=cg, retain_graph=True,
                                             allow_unused=True)
        else:
            addr_grads = [None] * len(fw)
        mem_grads = torch.autograd.grad(mem_loss, fw["values"], create_graph=cg,
                                        retain_graph=True)
        grads = [mem_grads[0] if n == "values" else addr_grads[i]
                 for i, n in enumerate(fw.keys())]

        scaled = []
        for n, g in zip(fw.keys(), grads):
            if n == "values":
                # fwpkm.py:333-347: undo the mean-reductions to recover a SUM, then divide
                # each row by how many times it was read this chunk (consensus writing).
                g = g * (num_samples * self.v_dim * self.topk * self.heads)
                binc = torch.bincount(indices.reshape(-1), minlength=self.size).to(g.dtype)
                binc[binc == 0] = 1.0
                g = g / binc.unsqueeze(-1)
            scaled.append(g)
        if self.grad_clip:
            scaled = [None if g is None else torch.clamp(g, -1.0, 1.0) for g in scaled]

        out = OrderedDict()
        for i, n in enumerate(fw.keys()):
            out[n] = (fw[n] if scaled[i] is None else
                      self.update_fw_param(fw[n], scaled[i], self.learning_rate, self.weight_decay))
        return out

    @staticmethod
    def _zero_mean(x):
        """qwen3_next_mem.py:1154-1157 — the `zero_mean` value compression their shipped
        config enables. Applied to v BEFORE the module there, so BOTH the gated-residual
        path and the memorisation target see the normalised value."""
        return (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-6)

    @torch.compiler.disable(recursive=True)
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """EAGER BY DECREE. The fast-weight update calls torch.autograd.grad with
        create_graph=True (second-order TTT, matching the reference), and aot_autograd
        raises "torch.compile with aot_autograd does not currently support double backward"
        the first time the outer .backward() reaches it — FWPKM2 died exactly there on
        2026-07-28. Excluding this module from compilation keeps the double backward in
        eager, where it is supported, while the rest of the network stays compiled. Same
        pattern the codebase already uses for the causal scans below (model.py:1497+).
        Cost is contained because FwPKM lives in only 2 of 10 layers."""
        B, T, _ = h.shape
        q = self.proj_q(self.norm_q(h)).view(B, T, self.heads * self.k_dim)
        v = self.proj_v(self.norm_v(h))
        if self.compress_value == "zero_mean":
            v = self._zero_mean(v)
        g = torch.sigmoid(self.proj_g(self.norm_g(h)).mean(-1, keepdim=True))  # :1146-1147
        if self.fp32_fw:
            q, v = q.float(), v.float()

        if self.persist_state and self._state is not None:
            # Re-attach. Carried state is stored DETACHED so no graph spans optimizer steps,
            # but the local losses below still differentiate w.r.t. it, so it must require
            # grad again on entry. Only reachable when persist_state is on — our divergence.
            fw = OrderedDict((k, t.detach().requires_grad_(True))
                             for k, t in self._state.items())
        else:
            fw = self.get_fw_named_params()
        outs = []
        with torch.enable_grad():
            for c0 in range(0, T, self.chunk_size):
                c1 = min(c0 + self.chunk_size, T)
                ret = self.retrieve_values(q[:, c0:c1].reshape(B, c1 - c0, -1), fw)
                hyp = ret["retrieved"].view(B, c1 - c0, -1)
                outs.append(hyp)
                # APPLY-then-UPDATE: this chunk was read with the PREVIOUS chunk's weights.
                if not self.fast_updates or (c1 - c0) <= self.lookahead:
                    continue
                la = self.lookahead
                upd_hyp = hyp[:, :-la] if la else hyp
                upd_ref = v[:, c0 + la:c1] if la else v[:, c0:c1]
                upd_w = g[:, c0:c1].squeeze(-1)[:, :-la] if la else g[:, c0:c1].squeeze(-1)
                mem_losses = self.compute_mem_loss(
                    upd_hyp.reshape(-1, upd_hyp.size(-1)),
                    upd_ref.reshape(-1, upd_ref.size(-1)), upd_w.reshape(-1))
                addr = self.compute_addr_loss(ret["all_sub_scores1"], ret["all_sub_scores2"])
                # Keep it a TENSOR: float() forces a device sync and a Dynamo graph break
                # ("Graph break from `Tensor.item()`", observed 2026-07-28). Nothing in the
                # training loop reads this per-step; it is diagnostic only.
                self._addr_aux = addr.detach()
                fw = self.update_fw(fw, B * (c1 - c0), ret["indices"],
                                    mem_losses.mean(), addr)
        if self.persist_state:
            self._state = OrderedDict((k, t.detach()) for k, t in fw.items())

        vhat = torch.cat(outs, dim=1).to(h.dtype)
        o = g.to(h.dtype) * vhat + (1 - g.to(h.dtype)) * v.to(h.dtype)   # :1305-1310
        return self.proj_o(self.norm_o(o))                               # :1316-1317


# ==============================================================================
# 6. DECOMPOSE BYPASS - Running Mean
# ==============================================================================

@torch.compiler.disable
def _compute_running_mean(x: torch.Tensor, prev_mean: torch.Tensor = None,
                          prev_count: int = 0) -> torch.Tensor:
    """Causal running mean along the time dimension.

    Cumsum is done in fp32 even when the input is fp16, mirroring how the
    sister `_compute_data_dependent_ema` casts its scan to fp32. Without
    the cast, fp16's max representable value (~65504) is exceeded once
    T grows past a few thousand positions for residual values of magnitude
    > ~4 — exactly the regime we hit at deeper `levels` and/or longer T.
    Symptom if it triggers during training: gate_bias_scales becomes inf,
    contaminating logits and corrupting weights at the next optimizer step
    (visible as a training NaN). This was a latent risk at our configs but
    has not been definitively confirmed as the cause of any specific NaN;
    fixing preventively because the fp32 cast is essentially free.

    Decorated with @torch.compiler.disable to avoid cumsum compilation issues."""
    T = x.size(1)
    orig_dtype = x.dtype
    x_f32 = x.float()
    if prev_mean is not None and prev_count > 0:
        prev_sum = prev_mean.float().unsqueeze(1) * prev_count
        history_sum = torch.cumsum(x_f32, dim=1) + prev_sum
        divisors = torch.arange(prev_count + 1, prev_count + T + 1,
                                device=x.device, dtype=torch.float32).view(1, -1, 1)
    else:
        history_sum = torch.cumsum(x_f32, dim=1)
        divisors = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).view(1, -1, 1)
    return (history_sum / divisors).to(orig_dtype)

@torch.compiler.disable
def _compute_data_dependent_ema(x: torch.Tensor,
                                gate_weight: torch.Tensor,
                                gate_bias: torch.Tensor,
                                prev_ema: torch.Tensor = None) -> torch.Tensor:
    T = x.size(1)
    alphas = torch.sigmoid(F.linear(x, gate_weight, gate_bias))  # [B, T, C]

    # Cast scan state to fp32
    A = alphas.float()
    B_out = ((1.0 - alphas) * x).float()

    if prev_ema is not None:
        B_out = B_out.clone()
        B_out[:, 0] = B_out[:, 0] + alphas[:, 0].float() * prev_ema.float()

    # Slice-based scan
    step = 1
    while step < T:
        new_A = A.clone()
        new_B = B_out.clone()
        A_shifted = A[:, :T - step]
        B_shifted = B_out[:, :T - step]
        # Compose: outer = current (later position), inner = shifted (earlier)
        new_A[:, step:] = A[:, step:] * A_shifted
        new_B[:, step:] = A[:, step:] * B_shifted + B_out[:, step:]
        A = new_A
        B_out = new_B
        step *= 2

    return B_out.to(x.dtype)

@torch.compiler.disable
def _compute_multipole_ssm(x: torch.Tensor,
                           decay: torch.Tensor,
                           mix: torch.Tensor,
                           prev_state: torch.Tensor = None):
    """Multi-pole diagonal SSM summary (S4D-style) for the decompose-bypass
    context. P parallel EMAs with learned, time-invariant per-channel decay
    rates, combined per channel — a strict generalization of
    `_compute_data_dependent_ema` (which is the P=1, data-dependent case) to a
    bank of poles spanning multiple timescales:

        a_{c,p}   = decay[c, p]                         in (0, 1)
        h_{t,c,p} = a * h_{t-1,c,p} + (1 - a) * x_{t,c}  (unit-DC-gain EMA)
        o_{t,c}   = sum_p mix[c, p] * h_{t,c,p}

    Args:
        x:     [B, T, C]
        decay: [C, P] per-channel per-pole decay in (0, 1)
        mix:   [C, P] per-channel per-pole output weights
        prev_state: optional [B, C, P] carried pole state h_{-1} (cross-window).
    Returns:
        (out [B, T, C], last_state [B, C, P]).

    Same log-depth associative scan and fp32 accumulation as the single-pole
    EMA; batched over the pole axis P. Decays are time-invariant, so the scan's
    A factor is constant over time (a special case of the general scan).
    """
    B, T, C = x.shape
    P = decay.shape[1]
    x_f32 = x.float()
    a = decay.to(torch.float32).view(1, 1, C, P)            # [1,1,C,P]
    Bo = (1.0 - a) * x_f32.unsqueeze(-1)                     # [B,T,C,P]
    A = a.expand(B, T, C, P).clone()
    if prev_state is not None:
        Bo = Bo.clone()
        Bo[:, 0] = Bo[:, 0] + a[:, 0] * prev_state.float()  # h_0 = a*h_{-1} + (1-a)x_0

    step = 1
    while step < T:
        new_A = A.clone()
        new_B = Bo.clone()
        A_shifted = A[:, :T - step]
        B_shifted = Bo[:, :T - step]
        new_A[:, step:] = A[:, step:] * A_shifted
        new_B[:, step:] = A[:, step:] * B_shifted + Bo[:, step:]
        A = new_A
        Bo = new_B
        step *= 2

    out = torch.einsum('btcp,cp->btc', Bo, mix.to(torch.float32))
    last_state = Bo[:, -1]                                   # [B,C,P]
    return out.to(x.dtype), last_state

# ==============================================================================
# 7. WaveletLM BLOCK
# ==============================================================================

class WaveletLMBlock(nn.Module):
    def __init__(
        self,
        C: int,
        levels: int = 3,
        low_rank: int = 4,
        mlp_expansion: int = 2,
        mlp_layers: int = 2,
        dropout_projection: float = 0.0,
        dropout_mixer: float = 0.0,
        dropout_mlp: float = 0.0,
        device=None,
        dtype=None,
        decompose_bypass: bool = True,
        decompose_bypass_ema: bool = False,
        decompose_bypass_ssm: bool = False,
        decompose_bypass_ssm_poles: int = 4,
        decompose_bypass_ssm_cross_window: bool = False,
        wavelet_mode: str = "lifting",
        lifting_hidden_mult: int = 1,
        lifting_init: str = "haar",
        lifting_dropout: float = 0.0,
        lifting_linear_only: bool = False,
        skip_proj_out: bool = False,
        learned_residual: bool = False,
        disable_residual: bool = False,
        shared_lifting_module: 'LiftingWaveletDecompose' = None,
        shared_lifting_reconstruct: nn.Module = None,
        complex_mixer_activation: str = "split",
        complex_gate_activation: str = "softplus",
        complex_mixer: bool = False,
        untied_reconstruction: bool = False,
        multi_basis_lifting: bool = False,
        multi_basis_inits: List[str] = None,
        cross_scale_gating: bool = False,
        per_scale_mixer_widths: List[float] = None,
        num_layers: int = 1,
        stab_spectral_norm: bool = False,
        stab_ff_scaling: bool = False,
        stab_proj_out_scaling: bool = False,
        stab_mixer_eps_scaling: bool = False,
        stab_lifting_level_scaling: bool = False,
        wavelet_crawl: bool = False,
        wavelet_crawl_k: int = 3,
        use_mixer_gate: bool = True,
        mixer_gate_activation: str = "silu",
        pkm_enabled: bool = False,
        pkm_num_keys: int = 529,
        pkm_top_k: int = 32,
        pkm_heads: int = 1,
        fwpkm_enabled: bool = False,
        layer_idx: int = 0,
        fwpkm_chunk_size: int = 64,
        fwpkm_num_keys: int = 529,
        fwpkm_top_k: int = 32,
        fwpkm_lookahead: int = 1,
        fwpkm_lr: float = 1.0,
        fwpkm_weight_decay: float = 0.0,
        fwpkm_addr_loss_weight: float = 1.0,
        fwpkm_second_order: bool = True,
        fwpkm_persist_state: bool = False,
        fwpkm_compress_value: str = "zero_mean",
        fwpkm_grad_clip: bool = False,
        fwpkm_idw_eps: float = 1e-3,
        fwpkm_layers: Optional[List[int]] = None,
        fwpkm_heads: int = 1,
        mixer_depth: int = 1,
        mixer_depth_stabilizers: bool = False,
        mixer_depth_residuals: bool = False,
        mixer_recurrence_steps: int = 1,
        mixer_recurrence_inference_steps: int = 0,
        mixer_recurrence_distinct_mixer_count: int = 1,
        mixer_recurrence_residuals: bool = True,
        mixer_recurrence_cache_gate: bool = False,
        mixer_recurrence_dense: bool = False,
        mixer_recurrence_dense_normalize: bool = False,
        per_layer_embedding: bool = False,
        fht_input_cap_enabled: bool = False,
        fht_input_cap_value: float = 1000.0,
        fht_thue_morse_signflips: bool = False,
        fht_thue_morse_increment: int = 21,
        mixer_transform: str = "fwht",
        coefficient_shrinkage: str = "off",
        mixer_mom_enabled: bool = False,
        mixer_mom_experts: int = 4,
        mixer_mom_topk: int = 2,
        associative_bypass_enabled: bool = False,
        associative_bypass_dim: int = 64,
        associative_bypass_cross_layer: bool = False,
        associative_bypass_per_scale: bool = False,
        associative_bypass_feature_map: str = "elu1",
        lifting_diaglowrank: bool = False,
        lifting_level_sharing: bool = False,
        mlp_offdiag_structure: str = "none",
        mlp_block_size: int = 64,
        mlp_band_width: int = 64,
        mlp_pq_density: float = 0.1,
        mlp_pq_mode: str = "structural",
        lifting_offdiag_structure: str = "none",
        lifting_block_size: int = 64,
        lifting_band_width: int = 64,
        lifting_monarch_blocks: int = 32,
        lifting_offdiag_density: float = 0.0,
        lifting_offdiag_mask_seed: int = 1337,
        lifting_reference_weights: Optional[Dict[Tuple[int, str, int], torch.Tensor]] = None,
        wavelet_decomp_norm: bool = False,
        wavelet_recon_norm: bool = False,
    ):
        super().__init__()
        self.C = C
        self.levels = levels
        # Power-of-2 channel padding is needed ONLY by transforms defined on a
        # 2^n axis: the FWHT and the learned butterfly. For identity/dht/dct the
        # mixer, lifting, and LayerNorms are all width-agnostic, so C is left
        # unconstrained and the pad is skipped entirely (Cp = C). A power-of-2 C
        # (e.g. the C=1024 headline) is unaffected either way.
        self._needs_pow2 = mixer_transform in ("fwht", "learned_butterfly")
        self.Cp = next_pow2(C) if self._needs_pow2 else C
        self.decompose_bypass = decompose_bypass
        self.wavelet_mode = wavelet_mode
        self.fht_input_cap_enabled = fht_input_cap_enabled
        self.fht_input_cap_value = fht_input_cap_value
        self.fht_thue_morse_signflips = fht_thue_morse_signflips
        # Built on a valid 2^n axis regardless of Cp: it is only ever applied on
        # the fwht / complex paths (where Cp == next_pow2(C)); for the non-pow2
        # transforms it is constructed but unused. Kept always-present so the
        # module structure (and existing checkpoints) stay unchanged.
        self.fht = FastHadamardTransform(next_pow2(C), device=device, dtype=dtype)

        # Mixer-transform ablation: the orthonormal transform occupying the
        # per-scale mixer slot (forward before the mixer, inverse after). Default
        # 'fwht' keeps using self.fht above so the baseline path is byte-identical
        # (mixer_transform stays None). Alternatives ('identity', 'dht', 'dct')
        # are orthonormal too, so they are amplitude-matched for a fair basis
        # comparison. See README 'Mixer Transform Ablation'. Only wired into the
        # real path; mutually exclusive with the complex paths and the FWHT-
        # specific Thue-Morse signflips (which assume the Hadamard basis).
        self.mixer_transform_kind = mixer_transform
        if mixer_transform == "fwht":
            self.mixer_transform = None
        elif mixer_transform in MixerTransform.VALID:
            if fht_thue_morse_signflips:
                raise ValueError(
                    "mixer_transform != 'fwht' is incompatible with "
                    "fht_thue_morse_signflips (sign pattern assumes the Hadamard basis)")
            self.mixer_transform = MixerTransform(self.Cp, mixer_transform,
                                                  device=device, dtype=dtype)
        else:
            raise ValueError(
                f"Unknown mixer_transform {mixer_transform!r}; expected 'fwht' or "
                f"one of {MixerTransform.VALID}")

        # Permuted Thue-Morse ±1 pattern for breaking spectral bias on FWHT
        # input (and symmetrically post-invFWHT). counter += odd_increment per
        # element, sign = +1 if popcount(counter) is even, -1 if odd. Per
        # O'Connor's "Fast Transforms for Neural Networks" — random/sub-random
        # sign flips at the boundary between structured signals (wavelet
        # coefficients) and the FWHT prevent residual stream's natural axes
        # from aligning with specific Walsh basis modes. Buffer is tiny (Cp
        # fp32 = 8 KiB at Cp=2048), no learnable parameters.
        if fht_thue_morse_signflips:
            counter = 0
            signs = []
            mask = 0xFFFFFFFF  # 32-bit wraparound
            for _ in range(self.Cp):
                signs.append(1.0 if (bin(counter).count("1") & 1) == 0 else -1.0)
                counter = (counter + fht_thue_morse_increment) & mask
            sign_tensor = torch.tensor(
                signs,
                dtype=dtype if dtype is not None else torch.float32,
                device=device,
            )
            self.register_buffer("fht_signs", sign_tensor, persistent=False)

        # Wavelet decomposition
        if wavelet_mode == "lifting":
            if multi_basis_lifting and shared_lifting_module is not None:
                raise ValueError("multi_basis_lifting is incompatible with shared_lifting_weights")

            if multi_basis_lifting:
                inits = multi_basis_inits if multi_basis_inits else ["haar", "random"]
                self.lifting_wavelet = MultiBasisLiftingWavelet(
                    levels=levels, C=self.Cp, hidden_mult=lifting_hidden_mult,
                    inits=inits, dropout=lifting_dropout,
                    linear_only=lifting_linear_only, device=device, dtype=dtype,
                    stab_lifting_level_scaling=stab_lifting_level_scaling,
                    wavelet_crawl=wavelet_crawl,
                    wavelet_crawl_k=wavelet_crawl_k,
                )
            elif shared_lifting_module is not None:
                self.lifting_wavelet = shared_lifting_module
            else:
                self.lifting_wavelet = LiftingWaveletDecompose(
                    levels=levels,
                    C=self.Cp,
                    hidden_mult=lifting_hidden_mult,
                    init_wavelet=lifting_init,
                    dropout=lifting_dropout,
                    linear_only=lifting_linear_only,
                    device=device,
                    dtype=dtype,
                    stab_lifting_level_scaling=stab_lifting_level_scaling,
                    wavelet_crawl=wavelet_crawl,
                    wavelet_crawl_k=wavelet_crawl_k,
                    lifting_diaglowrank=lifting_diaglowrank,
                    lifting_level_sharing=lifting_level_sharing,
                    lifting_offdiag_structure=lifting_offdiag_structure,
                    lifting_block_size=lifting_block_size,
                    lifting_band_width=lifting_band_width,
                    lifting_monarch_blocks=lifting_monarch_blocks,
                    lifting_offdiag_density=lifting_offdiag_density,
                    lifting_offdiag_mask_seed=lifting_offdiag_mask_seed,
                    lifting_reference_weights=lifting_reference_weights,
                )

            # Complex wavelet path (invertible only): the shared module is a
            # complex decompose returning FULL complex (approx_r, approx_i,
            # details), paired with a TIED reconstruct (reuses decompose's update
            # nets), preserving Reconstruct∘Decompose=I. The block runs a
            # dedicated complex spectral forward (_forward_complex_invertible).
            # Mutual-exclusion with recurrence/subband/untied/multi-basis/2D/
            # crawl is enforced at model construction (see WaveletLM.__init__).
            self.is_complex_wavelet = shared_lifting_reconstruct is not None
            self.is_complex_invertible = self.is_complex_wavelet  # only construction
            # Option C: real wavelet, complex MIXER (independent of the complex
            # wavelet basis; mutually exclusive, enforced at model construction).
            self.is_complex_mixer = bool(complex_mixer)
            if self.is_complex_wavelet:
                self.lifting_wavelet = shared_lifting_module
                self.lifting_reconstruct = shared_lifting_reconstruct
            if self.is_complex_wavelet or self.is_complex_mixer:
                self.complex_mixer_activation = complex_mixer_activation
                self.complex_gate_activation = complex_gate_activation

            # Detect 2D wavelet "subband" mode via duck typing (avoids hard
            # import dep on tools/two_d_wavelets.py). In subband mode the
            # wavelet emits more details per joint level (3 sub-bands instead
            # of 1), so the per-scale mixer and decompose-bypass machinery
            # need to size to the larger S_effective. Other modes (off,
            # passthrough, internal) keep the standard 1D S = levels + 1.
            self.is_subband_mode = (
                getattr(self.lifting_wavelet, 'mode', None) == 'subband'
            )
            if self.is_subband_mode:
                self.s_effective = self.lifting_wavelet.subband_num_scales
            else:
                self.s_effective = self.levels + 1

            # Reconstruct path. In subband mode the 2D wavelet handles its own
            # reconstruct (via LiftingWavelet2D.reconstruct_subband) because it
            # needs to invert both the T-axis and B-axis lifting cascades with
            # the proper sub-band layout. The standard LiftingWaveletReconstruct
            # only handles 1D inversion. For all other modes (off, passthrough,
            # internal), the standard reconstruct path applies.
            if self.is_complex_wavelet:
                pass  # lifting_reconstruct already set to the shared complex reconstruct
            elif self.is_subband_mode:
                self.lifting_reconstruct = None  # handled by self.lifting_wavelet directly
            elif untied_reconstruction:
                # Asymmetric: reconstruction has its own predict/update networks,
                # breaking the strict-invertibility constraint of classical wavelets.
                if multi_basis_lifting:
                    inits = multi_basis_inits if multi_basis_inits else ["haar", "random"]
                    self.lifting_reconstruct_wavelet = MultiBasisLiftingWavelet(
                        levels=levels, C=self.Cp, hidden_mult=lifting_hidden_mult,
                        inits=inits, dropout=lifting_dropout,
                        linear_only=lifting_linear_only, device=device, dtype=dtype,
                    )
                    self.lifting_reconstruct = MultiBasisLiftingReconstruct(self.lifting_reconstruct_wavelet)
                else:
                    self.lifting_reconstruct_wavelet = LiftingWaveletDecompose(
                        levels=levels,
                        C=self.Cp,
                        hidden_mult=lifting_hidden_mult,
                        init_wavelet=lifting_init,
                        dropout=lifting_dropout,
                        linear_only=lifting_linear_only,
                        device=device,
                        dtype=dtype,
                        stab_lifting_level_scaling=stab_lifting_level_scaling,
                        lifting_diaglowrank=lifting_diaglowrank,
                        lifting_level_sharing=lifting_level_sharing,
                        lifting_offdiag_structure=lifting_offdiag_structure,
                        lifting_block_size=lifting_block_size,
                        lifting_band_width=lifting_band_width,
                        lifting_monarch_blocks=lifting_monarch_blocks,
                        lifting_offdiag_density=lifting_offdiag_density,
                        lifting_offdiag_mask_seed=lifting_offdiag_mask_seed,
                        lifting_reference_weights=lifting_reference_weights,
                    )
                    self.lifting_reconstruct = LiftingWaveletReconstruct(self.lifting_reconstruct_wavelet)
            else:
                if multi_basis_lifting:
                    self.lifting_reconstruct = MultiBasisLiftingReconstruct(self.lifting_wavelet)
                else:
                    self.lifting_reconstruct = LiftingWaveletReconstruct(self.lifting_wavelet)

        # Decompose bypass projections
        self.decompose_bypass_ema = decompose_bypass_ema and decompose_bypass
        if self.decompose_bypass:
            # Size to s_effective so subband mode's expanded scale count
            # (3*b_levels + (L - b_levels) + 1) gets its own per-scale gains.
            self.history_gains = nn.Parameter(
                torch.zeros(self.s_effective, self.C, device=device, dtype=dtype)
            )
            self.cross_layer_mix = nn.Linear(
                self.C, self.C, bias=False, device=device, dtype=dtype
            )
            with torch.no_grad():
                w = self.cross_layer_mix.weight
                w.zero_()
                eye_sz = min(self.C, self.C)
                eye = 0.5 * torch.eye(eye_sz, device=w.device, dtype=w.dtype)
                w[:eye_sz, :eye_sz] += eye

            if self.decompose_bypass_ema:
                # Data-dependent EMA gate: α_t = σ(W·x_t + b). Init so initial
                # behavior approximates "no forgetting" — bias=0 gives α=0.5
                # per-channel (50% retention), letting the gate learn from there.
                self.ema_gate = nn.Linear(
                    self.C, self.C, bias=True, device=device, dtype=dtype
                )
                with torch.no_grad():
                    self.ema_gate.weight.zero_()   # start with α = σ(b) = σ(0) = 0.5
                    self.ema_gate.bias.zero_()

            # Multi-pole diagonal SSM: P parallel EMAs at learned per-channel
            # decay rates, replacing the cumulative-mean / single-EMA summary.
            # decay a = exp(-softplus(theta)) in (0,1); output o = sum_p G·h_p.
            self.decompose_bypass_ssm = decompose_bypass_ssm
            if self.decompose_bypass_ssm:
                P = int(decompose_bypass_ssm_poles)
                self.ssm_poles = P
                # Init P poles at geometrically-spaced timescales tau in [1, T~256]
                # via decay a = exp(-1/tau); theta = softplus^{-1}(-ln a).
                taus = torch.logspace(0, math.log10(256.0), P)
                a_targets = torch.exp(-1.0 / taus).clamp(1e-4, 1 - 1e-4)
                theta_per_pole = torch.log(torch.expm1(-torch.log(a_targets)))
                self.ssm_theta = nn.Parameter(
                    theta_per_pole.view(1, P).expand(self.C, P).contiguous().to(device=device, dtype=dtype)
                )
                # Output mix init uniform (1/P): start as an average of the
                # pole states ≈ the multi-scale running mean it replaces.
                self.ssm_G = nn.Parameter(
                    torch.full((self.C, P), 1.0 / P, device=device, dtype=dtype)
                )
                # Cross-window pole-state carry: when on, the final pole state
                # h_{T-1} [B,C,P] is carried across window boundaries so the
                # long poles integrate beyond the 256-token block. v1 carry is
                # forward-only (detached each window) — a multi-timescale
                # recurrent memory that propagates information but isn't trained
                # across windows via BPTT (that's a follow-up). Requires
                # sequential batching to be meaningful, and gradient
                # checkpointing OFF (the carry is mutated inside forward, which
                # a checkpoint recompute would corrupt).
                self.decompose_bypass_ssm_cross_window = decompose_bypass_ssm_cross_window
            else:
                self.decompose_bypass_ssm_cross_window = False
        else:
            self.decompose_bypass_ssm = False
            self.decompose_bypass_ssm_cross_window = False
        # Block-local cross-window SSM pole-state carry [B,C,P] (None until set).
        self._ssm_carry = None

        # Spectral mixers: one per scale, optionally stacked with mixer_depth.
        # In subband mode, S = 3*b_levels + (L - b_levels) + 1 (more sub-bands
        # per joint level); otherwise S = L + 1 (the standard 1D scale count).
        S = self.s_effective
        self.mixer_depth = mixer_depth

        # Mixer recurrence — apply the mixer stage multiple times between FWHT
        # and iFWHT, exploiting that Decompose/Reconstruct are inverses (so
        # identity cancels except for the mixer body). Two parameters control:
        #   N = mixer_recurrence_steps                — outer loop count
        #   K = mixer_recurrence_distinct_mixer_count — distinct per-scale
        #                                               mixer banks per cycle
        # Semantics: a single "cycle" applies bank 0, bank 1, ..., bank K-1
        # in sequence. The cycle is repeated N times. Total mixer applications
        # per block = N * K. K=1: one shared bank reused N times (no extra
        # params). K>1: K independent banks (K-1 extra mixer-only banks
        # allocated); the K-sequence repeats N times.
        #
        # mixer_recurrence_residuals: when True (default), each mixer
        # application inside the recurrence loop adds a residual connection
        # (Y_step = X_step + mixer(X_step)) to prevent representation collapse
        # over many recurrent steps (cf. ALBERT, Universal Transformers).
        # Only applied when N*K > 1 — preserves baseline behavior when no
        # recurrence is active (default N=K=1).
        self.mixer_recurrence_steps = int(mixer_recurrence_steps)
        # Inference-time outer-step override ("train deep, infer shallow"). 0 =
        # disabled (use trained depth). When > 0 and in eval mode, the forward
        # runs this many outer recurrence steps instead of mixer_recurrence_steps,
        # clamped to [1, trained]. Eval-only: training depth is never affected.
        self.mixer_recurrence_inference_steps = int(mixer_recurrence_inference_steps)
        self.mixer_recurrence_distinct_mixer_count = int(mixer_recurrence_distinct_mixer_count)
        self.mixer_recurrence_residuals = bool(mixer_recurrence_residuals)
        # Approximation: compute the (cross-scale) gate once on the first
        # recurrence cycle and reuse it for cycles 2..N, eliminating the
        # W_gate matmul + routing einsum on all but the first cycle. Halves
        # per-step matmul cost at K=1. Only meaningful when N*K > 1.
        self.mixer_recurrence_cache_gate = bool(mixer_recurrence_cache_gate)
        # Needed by the gate-cache guard in forward() (only read when
        # mixer_recurrence_cache_gate is True; short-circuiting hid the
        # missing attribute until the first cache-gate run).
        self.use_mixer_gate = bool(use_mixer_gate)
        if self.mixer_recurrence_steps < 1:
            raise ValueError(
                f"mixer_recurrence_steps must be >= 1, got {self.mixer_recurrence_steps}"
            )
        if self.mixer_recurrence_distinct_mixer_count < 1:
            raise ValueError(
                "mixer_recurrence_distinct_mixer_count must be >= 1, "
                f"got {self.mixer_recurrence_distinct_mixer_count}"
            )
        # N and K are independent under the new nested-loop semantics.
        # Constraints below apply when recurrence is actually active.
        recurrence_active = (
            self.mixer_recurrence_steps > 1
            or self.mixer_recurrence_distinct_mixer_count > 1
        )
        if recurrence_active:
            if self.mixer_recurrence_distinct_mixer_count > 1 and mixer_depth != 1:
                raise ValueError(
                    "mixer_recurrence_distinct_mixer_count > 1 requires "
                    f"mixer_depth == 1 (got mixer_depth={mixer_depth}); K-distinct "
                    "banks are only allocated for the depth-1 mixer path."
                )
            if untied_reconstruction:
                raise ValueError(
                    "Mixer recurrence is mutually exclusive with "
                    "untied_reconstruction: recurrence relies on "
                    "Reconstruct ∘ Decompose = I, which untied breaks."
                )

        # Auto-expand per_scale_mixer_widths when user provided a 1D-length
        # list (L+1 entries) but subband mode requires the larger expanded
        # list. The expansion triples the widths at joint-level positions to
        # cover (LH, HL, HH) sub-bands with the same per-channel width as
        # the original 1D detail entry. See
        # tools/two_d_wavelets.py:expand_per_scale_widths_for_subband.
        if (
            self.is_subband_mode
            and per_scale_mixer_widths is not None
            and len(per_scale_mixer_widths) == levels + 1
        ):
            per_scale_mixer_widths = self.lifting_wavelet.expand_per_scale_widths_for_subband(
                list(per_scale_mixer_widths)
            )

        # Kiruluta coefficient shrinkage (lambda/gamma/theta): 'off'|'pre'|'post'|'replace'.
        # 'pre'/'post' insert phi around the mixer; 'replace' swaps the entire
        # per-scale mixer stack for phi (mixers + routing not allocated).
        # Real-path only (complex paths hard-error at model construction).
        if coefficient_shrinkage not in ("off", "pre", "post", "replace"):
            raise ValueError(
                f"coefficient_shrinkage must be one of off|pre|post|replace, got {coefficient_shrinkage!r}")
        self.coefficient_shrinkage = coefficient_shrinkage
        if coefficient_shrinkage == "replace":
            if mixer_depth != 1 or (self.mixer_recurrence_steps * self.mixer_recurrence_distinct_mixer_count) > 1:
                raise ValueError(
                    "coefficient_shrinkage='replace' requires mixer_depth=1 and no mixer recurrence.")
        if coefficient_shrinkage != "off":
            self.coeff_shrink = CoefficientShrinkage(S, self.Cp, device=device, dtype=dtype)

        # Cross-scale gating (routing mode): learned (S, S) routing matrix that
        # mixes scales' inputs before each per-scale gate. Init to identity so
        # behavior matches today's per-scale gating at start. (Not allocated
        # under shrinkage 'replace' — there is no gate to route.)
        self.cross_scale_gating = cross_scale_gating and coefficient_shrinkage != "replace"
        if self.cross_scale_gating:
            self.scale_routing = nn.Parameter(
                torch.eye(S, device=device, dtype=dtype)
            )

        # Mixture-of-Mixers (MoM): a shared per-layer pool of E full-width
        # experts with a learned STATIC per-scale top-k router — capacity
        # sharing across scales instead of dedicated per-scale mixers
        # (plans/mixture_of_mixers.md). Router is a parameter, not
        # data-dependent: routing is per-scale, constant within a step.
        self.mixer_mom_enabled = mixer_mom_enabled
        self.mixer_mom_topk = mixer_mom_topk
        self._mom_aux = None
        # Study 2b: L1 sparsity penalty on the post-decomp-norm coefficients — the
        # EXACT tensor coeff_dump.py captures and ica_test.py measures. L1 in a FIXED
        # basis is the axis-alignment pressure Finding 10 showed is absent. Gated so
        # runs that don't use it pay nothing.
        self._l1_aux = None
        self.coefficient_l1_enabled = False
        if mixer_mom_enabled and coefficient_shrinkage == "replace":
            raise ValueError("mixer_mom is incompatible with coefficient_shrinkage='replace'")
        if mixer_mom_enabled and mixer_depth != 1:
            raise ValueError("mixer_mom requires mixer_depth=1")
        if mixer_mom_enabled and mixer_mom_topk > mixer_mom_experts:
            raise ValueError("mixer_mom_topk cannot exceed mixer_mom_experts")

        # Associative-memory bypass (plans/associative_memory_bypass.md): the ONE
        # optional linear-attention addition. A low-rank causal linear-attention
        # state supplies the content-addressable RETRIEVAL the recall diagnostic
        # showed is missing (KEY->VALUE binds at the source but never routes to
        # the query). d x d state (d = associative_bypass_dim), NOT C x C: project
        # x -> q,k,v in R^d, accumulate S = sum k(x)v, retrieve y = q.S (unnormalized),
        # up-project y -> C. No softmax, no O(T^2), no KV cache (the sense in which
        # SSMs are "attention-free"). Identity-at-init (zero-init up-projection +
        # beta gain), so it is a clean ablation AND a bolt-on adapter. Off by default.
        self.associative_bypass_enabled = associative_bypass_enabled
        # Cross-layer AMB memory (depth-wise recall highway); requires the AMB itself.
        self.associative_bypass_cross_layer = (
            bool(associative_bypass_cross_layer) and bool(associative_bypass_enabled))
        # Per-scale write: inject the associative read into COEFFICIENT space (one
        # learned gain per scale) instead of the reconstructed residual.
        self.associative_bypass_per_scale = (
            bool(associative_bypass_per_scale) and bool(associative_bypass_enabled))
        if associative_bypass_enabled:
            if complex_mixer:
                raise ValueError(
                    "associative_bypass requires the real forward path (complex_mixer off)")
            d = int(associative_bypass_dim)
            self.assoc_dim = d
            # Nonneg feature map phi for q,k. "elu1" = elu(x)+1 (ORIGINAL): strictly
            # positive but carries a ~1.0 DC floor per dim -> q·k has a large (d≈64)
            # constant offset -> the read collapses toward an UNSELECTIVE running mean
            # of values (redundant with decompose_bypass; fights the spectral stack as
            # its gain grows -> the epoch-2 loss stall). "relu2" = relu(x)^2 (Based /
            # Zoology): nonneg with NO constant floor -> unmatched keys -> ~0 -> genuine
            # content-addressed retrieval. Denominator still clamp_min-guarded.
            self.assoc_feature_map = str(associative_bypass_feature_map)
            # Pre-norm on the AMB's input: read the residual's DIRECTION, not its
            # (deep-stack-growing) magnitude. Without it, the AMB reads a growing
            # residual and writes back into it -> read->residual->read feedback that
            # ran away in fp16 (native run NaN'd ~step 500 even with the bounded read).
            self.assoc_ln = nn.LayerNorm(C, device=device, dtype=dtype)
            self.assoc_q = nn.Linear(C, d, bias=False, device=device, dtype=dtype)
            self.assoc_k = nn.Linear(C, d, bias=False, device=device, dtype=dtype)
            self.assoc_v = nn.Linear(C, d, bias=False, device=device, dtype=dtype)
            self.assoc_out = nn.Linear(d, C, bias=False, device=device, dtype=dtype)
            nn.init.zeros_(self.assoc_out.weight)   # identity at init; learns first
            self.assoc_beta = nn.Parameter(torch.ones(1, device=device, dtype=dtype))
            if self.associative_bypass_per_scale:
                # One gain per scale, applied AFTER scale_weights so beta_s is a clean,
                # directly-readable "how much did the AMB write into scale s" statistic
                # (uncontaminated by the scale weight). Replaces the single full-width
                # post-reconstruction write, which smears the AMB across all scales at
                # once and is the one part of the block with no scale index — the gap
                # in WaveletLM's per-scale attribution story when the AMB is on.
                # Identity-at-init still exact: assoc_out is zero-init, so every scale
                # receives exactly 0 regardless of beta_s. S scalars/layer (~80 total).
                self.assoc_beta_scale = nn.Parameter(
                    torch.ones(S, device=device, dtype=dtype))
            if self.assoc_feature_map in ("softplus_s", "leakyrelu"):
                # Learnable sharpness INSIDE softplus: normalize(softplus(s*Wx)). Because
                # softplus is non-homogeneous, s does NOT cancel under L2-norm (an OUTER
                # scalar temperature would). softplus(s*z)/s -> relu(z) as s->inf, so s
                # interpolates uniform(~running mean, softplus_l2's failure) -> selective
                # (~relu_l2) while staying STRICTLY POSITIVE (never exact-zero -> no
                # normalize-gradient blowup that crashed relu_l2/relu2_l2). exp() keeps
                # s>0; init s=4 (sim: unrelated cos 0.86->0.46). s=exp(log_s) per layer
                # is a directly readable "how content-addressed is this layer" statistic.
                self.assoc_log_s = nn.Parameter(
                    torch.full((1,), math.log(4.0), device=device, dtype=dtype))
            if self.associative_bypass_cross_layer:
                # Depth-wise recall highway: each block's AMB reads
                #   assoc_ln(x + gamma * previous_block_AMB_output)
                # so the associative read compounds across depth instead of only
                # seeing the previous read after the residual has diluted it. The
                # previous output is 0 at init (zero-init out_proj), so this is exact
                # identity-at-init for any gamma; small init lets it ramp in.
                self.assoc_gamma = nn.Parameter(torch.full((C,), 0.1, device=device, dtype=dtype))

        if coefficient_shrinkage == "replace":
            pass  # phi IS the coefficient computation — no mixers allocated
        elif mixer_mom_enabled:
            self.mom_experts = nn.ModuleList([
                GatedSpectralMixer(
                    Cp=self.Cp, num_blocks=1, rank=low_rank,
                    use_mixer_gate=use_mixer_gate,
                    mixer_gate_activation=mixer_gate_activation,
                    add_bias=False,
                    device=device, dtype=dtype,
                    stab_spectral_norm=stab_spectral_norm,
                    stab_mixer_eps_scaling=stab_mixer_eps_scaling,
                )
                for _ in range(mixer_mom_experts)
            ])
            # Zero-init: uniform gates at step 0; top-k tie-break is stable
            # (torch.topk is deterministic), so early routing is arbitrary but
            # fixed until the router learns preferences.
            self.mom_router = nn.Parameter(
                torch.zeros(S, mixer_mom_experts, device=device, dtype=dtype))
        elif mixer_depth == 1:
            if per_scale_mixer_widths is not None:
                if len(per_scale_mixer_widths) != S:
                    raise ValueError(
                        f"per_scale_mixer_widths must have length S={S}, "
                        f"got {len(per_scale_mixer_widths)}"
                    )
                widths = [max(1, int(self.Cp * w)) for w in per_scale_mixer_widths]
                self.scale_mixers = nn.ModuleList([
                    PerScaleMixer(
                        Cp=self.Cp, width=widths[s], num_blocks=1, rank=low_rank,
                        use_mixer_gate=use_mixer_gate,
                        mixer_gate_activation=mixer_gate_activation,
                        add_bias=False,
                        device=device, dtype=dtype,
                        stab_spectral_norm=stab_spectral_norm,
                        stab_mixer_eps_scaling=stab_mixer_eps_scaling,
                    )
                    for s in range(S)
                ])
            else:
                # Exactly today's code — single set of mixers, no LN, no bias
                self.scale_mixers = nn.ModuleList([
                    GatedSpectralMixer(
                        Cp=self.Cp, num_blocks=1, rank=low_rank,
                        use_mixer_gate=use_mixer_gate,
                        mixer_gate_activation=mixer_gate_activation,
                        add_bias=False,
                        device=device, dtype=dtype,
                        stab_spectral_norm=stab_spectral_norm,
                        stab_mixer_eps_scaling=stab_mixer_eps_scaling,
                    )
                    for _ in range(S)
                ])

            # Mixer recurrence with K > 1: allocate (K - 1) additional mixer
            # banks. Bank 0 is self.scale_mixers; banks 1..K-1 live in
            # self.scale_mixers_recurrent_extra[0..K-2]. The K-sequence (bank
            # 0, 1, ..., K-1) repeats N times in forward(). K=1 allocates
            # nothing — the same single bank is reused N times.
            if self.mixer_recurrence_distinct_mixer_count > 1:
                extra_banks = []
                for _ in range(self.mixer_recurrence_distinct_mixer_count - 1):
                    if per_scale_mixer_widths is not None:
                        widths_extra = [max(1, int(self.Cp * w)) for w in per_scale_mixer_widths]
                        bank = nn.ModuleList([
                            PerScaleMixer(
                                Cp=self.Cp, width=widths_extra[s], num_blocks=1, rank=low_rank,
                                use_mixer_gate=use_mixer_gate,
                                mixer_gate_activation=mixer_gate_activation,
                                add_bias=False,
                                device=device, dtype=dtype,
                                stab_spectral_norm=stab_spectral_norm,
                                stab_mixer_eps_scaling=stab_mixer_eps_scaling,
                            )
                            for s in range(S)
                        ])
                    else:
                        bank = nn.ModuleList([
                            GatedSpectralMixer(
                                Cp=self.Cp, num_blocks=1, rank=low_rank,
                                use_mixer_gate=use_mixer_gate,
                                mixer_gate_activation=mixer_gate_activation,
                                add_bias=False,
                                device=device, dtype=dtype,
                                stab_spectral_norm=stab_spectral_norm,
                                stab_mixer_eps_scaling=stab_mixer_eps_scaling,
                            )
                            for _ in range(S)
                        ])
                    extra_banks.append(bank)
                self.scale_mixers_recurrent_extra = nn.ModuleList(extra_banks)
        else:
            # Depth > 1: intermediate steps get LN + bias, final step gets neither
            self.mixer_depth_stabilizers = mixer_depth_stabilizers
            self.mixer_depth_residuals = mixer_depth_residuals
            self.mixer_depth_norms = nn.ModuleList([
                nn.ModuleList([nn.LayerNorm(self.Cp, device=device, dtype=dtype) for _ in range(S)])
                for _ in range(mixer_depth - 1)
            ])
            self.scale_mixers_by_depth = nn.ModuleList([
                nn.ModuleList([
                    GatedSpectralMixer(
                        Cp=self.Cp, num_blocks=1, rank=low_rank,
                        eps=1e-3 / (d + 1) if mixer_depth_stabilizers else 1e-3,
                        use_mixer_gate=use_mixer_gate,
                        mixer_gate_activation=mixer_gate_activation,
                        add_bias=(d < mixer_depth - 1),
                        stab_spectral_norm=stab_spectral_norm,
                        stab_mixer_eps_scaling=stab_mixer_eps_scaling,
                        device=device, dtype=dtype,
                    )
                    for _ in range(S)
                ])
                for d in range(mixer_depth)
            ])
            if mixer_depth_stabilizers:
                # Per-depth learnable scalars for stability (intermediate steps only)
                # beta_d: scales LN output before feeding to mixer (input magnitude)
                # alpha_d: scales mixer output (output magnitude)
                # Both initialized to 1/D so combined initial effect is 1/D² per step
                D = mixer_depth - 1  # number of intermediate steps
                self.mixer_depth_betas = nn.ParameterList([
                    nn.Parameter(torch.tensor(1.0 / mixer_depth, device=device, dtype=dtype))
                    for _ in range(D)
                ])
                self.mixer_depth_alphas = nn.ParameterList([
                    nn.Parameter(torch.tensor(1.0 / mixer_depth, device=device, dtype=dtype))
                    for _ in range(D)
                ])

        self.scale_weights = nn.Parameter(
            torch.full((S,), 1.0, device=device, dtype=dtype)
        )

        # Per-scale MASK (all-ones = no-op). Set by WaveletLMBlockMoE when
        # block_moe_scale_ladder is on, so expert k reconstructs from only the COARSEST
        # scales — the resolution half of the span/detail tradeoff the multiresolution-MoE
        # proposal is built on (plans/multiresolution_moe.md). A buffer, not a parameter:
        # the ladder is a fixed architectural assignment, not something the model may undo.
        self.register_buffer("scale_mask",
                             torch.ones(S, device=device, dtype=dtype), persistent=True)
        # Static flag so the mask multiply is ABSENT from the traced graph unless a ladder
        # is actually assigned. Perf regression guard: added 2026-07-27 after Micro (C=256)
        # ran 1.8x SLOWER than D0 (C=512). This model is launch-overhead-bound on a
        # CPU-quota-limited pod, so 80 extra elementwise ops/forward (8 scales x 10 layers)
        # are not free even when they multiply by 1.0. WaveletLMBlockMoE flips this when it
        # assigns a ladder; every other config keeps D0's exact hot path.
        self._scale_masked = False
        # Indices whose mixers are SKIPPED outright (set only by the MoE scale ladder).
        # Python frozenset of ints, so the check below is static at trace time — no
        # tensor reads, no graph breaks.
        self._masked_scales = frozenset()

        self.skip_proj_out = skip_proj_out and (self.Cp == self.C)
        if not self.skip_proj_out:
            self.proj_out = nn.Linear(self.Cp, self.C)
            with torch.no_grad():
                if disable_residual:
                    # No-residual: keep proj_out at its default ~O(1) init. The
                    # near-zero "spectral epsilon" inits below are a residual-regime
                    # trick — they start the spectral sublayer as a tiny perturbation
                    # to the carried residual. With no residual the spectral output
                    # IS the signal, so a 1e-3 init starves it to ~1e-3, and ln2's
                    # backward (1/std) then amplifies gradients ~100-300x per layer
                    # → the NaN observed in the first disable_residual run. Default
                    # nn.Linear init (~1/sqrt(fan_in)) keeps the spectral output O(1).
                    pass
                elif stab_proj_out_scaling:
                    # GPT-2-style residual scaling: 1/sqrt(C * num_layers) keeps
                    # the residual stream from growing through L layers.
                    self.proj_out.weight.mul_(1.0 / math.sqrt(self.C * num_layers))
                else:
                    self.proj_out.weight.mul_(1e-3)
                self.proj_out.bias.zero_()

        self.learned_residual = learned_residual
        # disable_residual: TRUE no-residual ablation. Removes the cross-layer carry
        # entirely (x <- f(x), no `+ x`) in every forward path, unlike learned_residual=False
        # which keeps the residual and only drops the learned alpha. Tests whether the
        # residual STREAM is the load-bearing depth mechanism. Takes precedence over
        # learned_residual; the alpha params are not created when disabled (avoids unused
        # params under DDP).
        self.disable_residual = disable_residual
        if learned_residual and not disable_residual:
            self.residual_alpha_spectral = nn.Parameter(torch.tensor(1.0, device=device, dtype=dtype))
            self.residual_alpha_mlp = nn.Parameter(torch.tensor(1.0, device=device, dtype=dtype))

        self.per_layer_embedding = per_layer_embedding
        if per_layer_embedding:
            self.embedding_residual_gamma = nn.Parameter(torch.zeros(C, device=device, dtype=dtype))

        self.ln1 = nn.LayerNorm(self.C)
        self.ln2 = nn.LayerNorm(self.C)

        self.wavelet_decomp_norm = wavelet_decomp_norm
        self.wavelet_recon_norm = wavelet_recon_norm
        S = self.s_effective
        if wavelet_decomp_norm:
            self.decomp_norms = nn.ModuleList([
                nn.LayerNorm(self.Cp, device=device, dtype=dtype) for _ in range(S)
            ])
        if wavelet_recon_norm:
            self.recon_norms = nn.ModuleList([
                nn.LayerNorm(self.Cp, device=device, dtype=dtype) for _ in range(S)
            ])
        # Complex-coupled norms (invertible complex wavelet only): jointly
        # normalize (re, im) per scale, replacing the per-part real LayerNorm in
        # the complex spectral pass. The per-part real norm normalizes re and im
        # independently and lets their JOINT magnitude drift (the magnitude the
        # tied reconstruct amplifies over levels) — the observed NaN source.
        # ComplexLayerNorm whitens the 2D (re, im) covariance instead. Built only
        # when complex is active, so the real path's norms are untouched.
        # Coupled complex norms are needed by BOTH the complex-wavelet invertible
        # path and the Option C complex-mixer path (same complex spectral pass).
        if getattr(self, "is_complex_invertible", False) or getattr(self, "is_complex_mixer", False):
            from tools.complex_wavelets import ComplexLayerNorm
            if wavelet_decomp_norm:
                self.decomp_norms_complex = nn.ModuleList([
                    ComplexLayerNorm(self.Cp, device=device, dtype=dtype) for _ in range(S)
                ])
            if wavelet_recon_norm:
                self.recon_norms_complex = nn.ModuleList([
                    ComplexLayerNorm(self.Cp, device=device, dtype=dtype) for _ in range(S)
                ])
        # Option C: per-scale learned real↔complex projections around the mixer.
        if getattr(self, "is_complex_mixer", False):
            from tools.complex_wavelets import RealToComplexProjection
            self.complex_mixer_proj = nn.ModuleList([
                RealToComplexProjection(self.Cp, device=device, dtype=dtype) for _ in range(S)
            ])

        # Per-step normalization *between* mixer applications during any
        # recurrence (N*K > 1). The recurrence runs inside the FWHT/iFWHT span,
        # where coefficients are ~sqrt(Cp) amplified; chaining residual-mixer
        # steps unnormalized lets magnitude grow until fp16 overflows. Two
        # failure modes observed, both fixed by this norm:
        #   - K > 1 (distinct banks): N=2 K=2 NaN'd by step 750.
        #   - high N (shared bank): N=5 K=1 overflowed at step 1 (loss=nan at
        #     lr=0, forward-pass overflow) and then diverged (loss climbing).
        # N=2 K=1 survived without it only because 2 steps don't accumulate
        # enough magnitude — not a guarantee. Scoped to N*K > 1 so it covers
        # both depth and bank-diversity; auto-enabled, no config flag.
        # Same per-scale LayerNorm(Cp) as the wavelet norms above; applied
        # between each pair of applications (N*K − 1 invocations), with the
        # final step left unnormalized so wavelet_recon_norm (after iFWHT)
        # remains the single boundary norm on the way out.
        total_mixer_apps = (self.mixer_recurrence_steps
                            * self.mixer_recurrence_distinct_mixer_count)
        if total_mixer_apps > 1:
            self.mixer_step_norms = nn.ModuleList([
                nn.LayerNorm(self.Cp, device=device, dtype=dtype) for _ in range(S)
            ])
        else:
            self.mixer_step_norms = None

        # DenseNet-style recurrence (depth-weighted averaging over steps): each
        # application's input is a learned weighted combination of all prior
        # states rather than just "latest + X0". The state list starts as [X0]
        # and grows by one per application, so at application t (0..M-1) it holds
        # states 0..t (state 0 = X0, state j = X^(j)). A is M x M lower-
        # triangular; row t weights states 0..t. Init reproduces the input-
        # anchored residual exactly — A[t, t]=1 (latest = old current_spec) and
        # A[t, 0]=1 for t>=1 (the X0 anchor; for t=0 latest and anchor coincide
        # at index 0, weight 1) — so dense at init is byte-identical to the
        # anchored loop and learns away from there. See plans/dense_recurrence.md.
        self.mixer_recurrence_dense = bool(mixer_recurrence_dense)
        self.mixer_recurrence_dense_normalize = bool(mixer_recurrence_dense_normalize)
        if self.mixer_recurrence_dense and total_mixer_apps > 1:
            M = total_mixer_apps
            A0 = torch.zeros(M, M, device=device, dtype=dtype)
            for t in range(M):
                A0[t, t] = 1.0              # latest state X^(t) (= old current_spec)
                if t >= 1:
                    A0[t, 0] = 1.0          # the initial input X0 (anchor)
            self.recur_dense_A = nn.Parameter(A0)
        else:
            self.recur_dense_A = None

        self.use_mlp = mlp_expansion > 0
        if self.use_mlp:
            self.ffwd = FeedForward(self.C, expansion=mlp_expansion,
                                    dropout_mlp=dropout_mlp, hidden_layers=mlp_layers,
                                    stab_ff_scaling=stab_ff_scaling,
                                    mlp_offdiag_structure=mlp_offdiag_structure,
                                    mlp_block_size=mlp_block_size,
                                    mlp_band_width=mlp_band_width,
                                    mlp_pq_density=mlp_pq_density,
                                    mlp_pq_mode=mlp_pq_mode)

        self.pkm_enabled = pkm_enabled
        if pkm_enabled:
            self.pkm = ProductKeyMemory(
                self.C, num_keys=pkm_num_keys, pkm_top_k=pkm_top_k,
                pkm_heads=pkm_heads, device=device, dtype=dtype)

        # SELECTIVE PLACEMENT (reference cfg `fwpkm_layers: [2, 10]`, applied at
        # qwen3_next_mem.py:1031 `if layer_idx in config.fwpkm_layers`). Their 12-layer stack
        # puts FwPKM in 2 layers and a slow-weight PKM in layer 6 (`pkm_layers: [6]`), so the
        # memory is sparse in depth, not present everywhere. An empty/None list means EVERY
        # layer, which is what we did before and costs 5x more parameters and state.
        # DEFAULT [2, 6]: start at layer 2, every 4 layers after. On our 10-layer stack
        # (indices 0..9) the next rung, 10, does not exist — their 12-layer stack has room
        # for [2, 6, 10], ours does not, so the same rule terminates at 6.
        self.layer_idx = layer_idx
        if fwpkm_layers:
            fwpkm_enabled = fwpkm_enabled and (layer_idx in set(fwpkm_layers))
        self.fwpkm_enabled = fwpkm_enabled
        if fwpkm_enabled:
            self.fwpkm = FastWeightPKM(
                self.C, num_keys=fwpkm_num_keys, top_k=fwpkm_top_k,
                heads=fwpkm_heads, chunk_size=fwpkm_chunk_size,
                lookahead=fwpkm_lookahead, learning_rate=fwpkm_lr,
                weight_decay=fwpkm_weight_decay,
                addr_loss_weight=fwpkm_addr_loss_weight,
                second_order=fwpkm_second_order,
                persist_state=fwpkm_persist_state,
                compress_value=fwpkm_compress_value,
                grad_clip=fwpkm_grad_clip, idw_eps=fwpkm_idw_eps,
                device=device, dtype=dtype)
            # FwPKM is its OWN SUBLAYER AHEAD OF THE MIXER (paper Fig. 1; reference
            # qwen3_next_mem.py:1358 with fwpkm_before_attn). NO extra LayerNorm and NO
            # alpha gain here: the reference feeds RAW hidden states to the module, whose
            # own per-projection RMSNorms do the normalising (fw_q_norm/fw_v_norm/fw_g_norm,
            # :1226/:1234/:1146), and adds the result straight to the residual (:1320).
            # We previously wrapped it in ln_fwpkm AND scaled by alpha_fwpkm — a double
            # normalisation plus a learned gain the reference does not have. Both removed.

        # Learned scalars for memory module combination
        if self.use_mlp:
            self.alpha_mlp = nn.Parameter(torch.tensor(1.0, device=device, dtype=dtype))
        if pkm_enabled:
            self.alpha_pkm = nn.Parameter(torch.tensor(1.0, device=device, dtype=dtype))

        self.dropout_proj = nn.Dropout(dropout_projection)
        self.dropout_mix = nn.Dropout(dropout_mixer)

        # FwPKM per-layer representation caching
        self._cache_h2 = False
        self._cached_h2 = None

    def _spectral_stack(self, stacked_coeffs, S):
        """Single-pass spectral transform on one real (B,T,S,Cp) coefficient
        tensor: decomp_norm -> FWHT -> per-scale mixer (one application, no
        recurrence) -> iFWHT -> recon_norm. Used by the invertible complex
        forward on the real and imaginary parts separately. Mirrors the N=K=1
        case of the main forward; recurrence/dense/gate-cache are excluded for
        the complex path so they are intentionally absent here."""
        if self.wavelet_decomp_norm:
            stacked_coeffs = torch.stack(
                [self.decomp_norms[s](stacked_coeffs[:, :, s, :]) for s in range(S)], dim=2)
        if self.fht_thue_morse_signflips:
            stacked_coeffs = stacked_coeffs * self.fht_signs
        if self.fht_input_cap_enabled:
            stacked_coeffs = stacked_coeffs.clamp(-self.fht_input_cap_value, self.fht_input_cap_value)
        spec = self.fht(stacked_coeffs)
        # Single mixer application (mixer_depth==1 enforced for complex).
        if self.cross_scale_gating:
            routed = torch.einsum('rs,btsd->btrd', self.scale_routing, spec)
        else:
            routed = None
        mixed_by_scale = []
        for s in range(S):
            Xs = spec[:, :, s, :]
            if s in self._masked_scales:
                # LADDER SKIP (2026-07-28). This band's contribution is zeroed downstream
                # by scale_mask, so running its mixer is dead compute — and on this model
                # the binding cost is KERNEL COUNT (41,726/step measured, 69% dispatch),
                # not FLOPs. Substituting zeros is FUNCTIONALLY IDENTICAL: gate routing
                # reads pre-mixer spec (never mixer outputs), and the mask already blocks
                # both the forward contribution and the gradient. Verified by smoke test:
                # bit-identical logits, zero grads on skipped mixers.
                mixed_by_scale.append(torch.zeros_like(Xs))
                continue
            Gs = routed[:, :, s, :] if routed is not None else None
            Ys = self.scale_mixers[s](Xs, gate_input=Gs)
            mixed_by_scale.append(Ys)
        mixed_spec = torch.stack(mixed_by_scale, dim=2)
        if self.fht_input_cap_enabled:
            mixed_spec = mixed_spec.clamp(-self.fht_input_cap_value, self.fht_input_cap_value)
        mixed_all = self.fht(mixed_spec)
        if self.wavelet_recon_norm:
            mixed_all = torch.stack(
                [self.recon_norms[s](mixed_all[:, :, s, :]) for s in range(S)], dim=2)
        if self.fht_thue_morse_signflips:
            mixed_all = mixed_all * self.fht_signs
        return mixed_all

    def _spectral_stack_complex(self, coeffs_r, coeffs_i, S):
        """Complex (split) spectral pass: like _spectral_stack but the decomp and
        recon norms are ComplexLayerNorm applied JOINTLY to (re, im) — coupling
        the two parts so their joint magnitude is bounded (the per-part real norm
        does not, which is the NaN source). FWHT and the (real) per-scale mixer
        then run on each part independently (split-complex). Returns (re, im).
        Used only by the invertible complex forward; the real _spectral_stack is
        untouched."""
        # Joint complex decomp-norm, per scale.
        if self.wavelet_decomp_norm:
            nr, ni = [], []
            for s in range(S):
                r, i = self.decomp_norms_complex[s](
                    coeffs_r[:, :, s, :], coeffs_i[:, :, s, :])
                nr.append(r); ni.append(i)
            coeffs_r = torch.stack(nr, dim=2)
            coeffs_i = torch.stack(ni, dim=2)
        if self.fht_thue_morse_signflips:
            coeffs_r = coeffs_r * self.fht_signs
            coeffs_i = coeffs_i * self.fht_signs
        if self.fht_input_cap_enabled:
            coeffs_r = coeffs_r.clamp(-self.fht_input_cap_value, self.fht_input_cap_value)
            coeffs_i = coeffs_i.clamp(-self.fht_input_cap_value, self.fht_input_cap_value)
        spec_r = self.fht(coeffs_r)
        spec_i = self.fht(coeffs_i)
        # Single real mixer application per part (mixer_depth==1 for complex).
        # Cross-scale gate routing is computed per part from that part's spectrum.
        def _mix(spec):
            if self.cross_scale_gating:
                routed = torch.einsum('rs,btsd->btrd', self.scale_routing, spec)
            else:
                routed = None
            out = []
            for s in range(S):
                Gs = routed[:, :, s, :] if routed is not None else None
                if s in self._masked_scales:
                    out.append(torch.zeros_like(spec[:, :, s, :]))   # ladder skip (see real path)
                    continue
                out.append(self.scale_mixers[s](spec[:, :, s, :], gate_input=Gs))
            return torch.stack(out, dim=2)
        mixed_r = _mix(spec_r)
        mixed_i = _mix(spec_i)
        if self.fht_input_cap_enabled:
            mixed_r = mixed_r.clamp(-self.fht_input_cap_value, self.fht_input_cap_value)
            mixed_i = mixed_i.clamp(-self.fht_input_cap_value, self.fht_input_cap_value)
        mixed_r = self.fht(mixed_r)
        mixed_i = self.fht(mixed_i)
        # Joint complex recon-norm, per scale.
        if self.wavelet_recon_norm:
            nr, ni = [], []
            for s in range(S):
                r, i = self.recon_norms_complex[s](
                    mixed_r[:, :, s, :], mixed_i[:, :, s, :])
                nr.append(r); ni.append(i)
            mixed_r = torch.stack(nr, dim=2)
            mixed_i = torch.stack(ni, dim=2)
        if self.fht_thue_morse_signflips:
            mixed_r = mixed_r * self.fht_signs
            mixed_i = mixed_i * self.fht_signs
        return mixed_r, mixed_i

    def _forward_complex_invertible(self, x, prev_state=None, token_embeddings=None):
        """Forward for the invertible complex wavelet. Carries full complex
        coefficients through the spectral stack and uses the tied complex
        reconstruct, preserving Reconstruct∘Decompose=I. Phase is mixed per
        `complex_mixer_activation`: 'split' runs the real spectral stack on re
        and im independently (split-complex); 'modulus_phase' mixes the magnitude
        and re-applies the preserved phase."""
        from tools.complex_wavelets import modulus_phase_gate, complex_magnitude

        if self.per_layer_embedding and token_embeddings is not None:
            x = x + self.embedding_residual_gamma * token_embeddings
        if self.fwpkm_enabled:
            # residual = x; x = residual + FwPKM(x)   (reference qwen3_next_mem.py:1209/:1320)
            # Raw x in: the module's own RMSNorms normalise each projection input.
            x = x + self.fwpkm(x)
        h = self.ln1(x)
        h = pad_features_to_pow2(h, self.Cp)

        # Complex decompose -> full (re, im) coefficients.
        approx_r, approx_i, details = self.lifting_wavelet(h)
        S = self.s_effective

        def _stack(ar, dets, idx):
            top_down = [ar] + [d[idx] for d in dets][::-1]
            return torch.stack(top_down, dim=2)  # [B,T,S,Cp]
        coeffs_r = _stack(approx_r, details, 0)
        coeffs_i = _stack(approx_i, details, 1)

        if self.complex_mixer_activation == "modulus_phase":
            # Joint-norm the (re, im) coefficients first (bounds joint magnitude),
            # then mix the magnitude through the real spectral stack and re-apply
            # the preserved phase. mag is the shift-invariant quantity.
            if self.wavelet_decomp_norm:
                nr, ni = [], []
                for s in range(S):
                    r, i = self.decomp_norms_complex[s](
                        coeffs_r[:, :, s, :], coeffs_i[:, :, s, :])
                    nr.append(r); ni.append(i)
                coeffs_r = torch.stack(nr, dim=2)
                coeffs_i = torch.stack(ni, dim=2)
            mag = complex_magnitude(coeffs_r, coeffs_i)
            mixed_mag = self._spectral_stack(mag, S)
            new_r, new_i = modulus_phase_gate(
                coeffs_r, coeffs_i, mixed_mag, gate=self.complex_gate_activation)
        else:  # "split": joint-normed complex spectral pass on (re, im)
            new_r, new_i = self._spectral_stack_complex(coeffs_r, coeffs_i, S)

        # Per-scale dropout + scale weights (applied to both parts identically).
        def _post(mixed_all):
            mixed_list = list(mixed_all.unbind(dim=2))
            out = []
            for idx, m in enumerate(mixed_list):
                _sw = (self.scale_weights[idx] * self.scale_mask[idx]
                       if self._scale_masked else self.scale_weights[idx])
                out.append(self.dropout_mix(m) * _sw)
            return out
        proc_r = _post(new_r)
        proc_i = _post(new_i)
        # Back to (approx, details) complex form for the tied reconstruct.
        ar_p, ai_p = proc_r[0], proc_i[0]
        det_r = proc_r[1:][::-1]
        det_i = proc_i[1:][::-1]
        dets_complex = [(dr, di) for dr, di in zip(det_r, det_i)]
        rec_r, _rec_i = self.lifting_reconstruct(ar_p, ai_p, dets_complex)
        reconstructed_padded = rec_r  # take real part at block output

        if self.skip_proj_out:
            projected = reconstructed_padded
        else:
            projected = self.proj_out(reconstructed_padded)
        if self.disable_residual:
            x = self.dropout_proj(projected)
        elif self.learned_residual:
            x = self.residual_alpha_spectral * x + self.dropout_proj(projected)
        else:
            x = x + self.dropout_proj(projected)

        h2 = self.ln2(x)
        mem_out = torch.zeros_like(h2)
        if self.use_mlp:
            mem_out = mem_out + self.alpha_mlp * self.ffwd(h2)
        if self.pkm_enabled:
            mem_out = mem_out + self.alpha_pkm * self.pkm(h2)
        if self.disable_residual:
            x = mem_out
        elif self.learned_residual:
            x = self.residual_alpha_mlp * x + mem_out
        else:
            x = x + mem_out
        return x, None

    def _forward_complex_mixer(self, x, prev_state=None, token_embeddings=None):
        """Option C: REAL wavelet, COMPLEX mixer. Real decompose → per-scale
        learned up-projection to (re, im) → complex spectral pass (split or
        modulus_phase) → per-scale down-projection to real → real reconstruct.
        The real wavelet's exact invertibility is untouched; the complex
        machinery lives entirely on the coefficients between decompose and
        reconstruct. mixer_depth=1, no recurrence (hard-errored at construction)."""
        from tools.complex_wavelets import modulus_phase_gate, complex_magnitude

        if self.per_layer_embedding and token_embeddings is not None:
            x = x + self.embedding_residual_gamma * token_embeddings
        if self.fwpkm_enabled:
            # residual = x; x = residual + FwPKM(x)   (reference qwen3_next_mem.py:1209/:1320)
            # Raw x in: the module's own RMSNorms normalise each projection input.
            x = x + self.fwpkm(x)
        h = self.ln1(x)
        h = pad_features_to_pow2(h, self.Cp)

        # REAL decompose -> real (approx, details).
        if self.wavelet_mode == "lifting":
            approx, details = self.lifting_wavelet(h)
        else:
            approx, details = causal_haar_decompose(h, self.levels)
        S = self.s_effective
        coeffs_top_down = [approx] + details[::-1]
        stacked = torch.stack(coeffs_top_down, dim=2)  # [B,T,S,Cp] real

        # Per-scale learned up-projection real -> (re, im).
        up_r, up_i = [], []
        for s in range(S):
            r, i = self.complex_mixer_proj[s].project_up(stacked[:, :, s, :])
            up_r.append(r); up_i.append(i)
        coeffs_r = torch.stack(up_r, dim=2)
        coeffs_i = torch.stack(up_i, dim=2)

        # Complex spectral pass (reuses the invertible path's machinery).
        if self.complex_mixer_activation == "modulus_phase":
            if self.wavelet_decomp_norm:
                nr, ni = [], []
                for s in range(S):
                    r, i = self.decomp_norms_complex[s](
                        coeffs_r[:, :, s, :], coeffs_i[:, :, s, :])
                    nr.append(r); ni.append(i)
                coeffs_r = torch.stack(nr, dim=2); coeffs_i = torch.stack(ni, dim=2)
            mag = complex_magnitude(coeffs_r, coeffs_i)
            mixed_mag = self._spectral_stack(mag, S)
            new_r, new_i = modulus_phase_gate(
                coeffs_r, coeffs_i, mixed_mag, gate=self.complex_gate_activation)
        else:  # split
            new_r, new_i = self._spectral_stack_complex(coeffs_r, coeffs_i, S)

        # Per-scale learned down-projection (re, im) -> real.
        down = []
        for s in range(S):
            down.append(self.complex_mixer_proj[s].project_down(
                new_r[:, :, s, :], new_i[:, :, s, :]))
        mixed_all = torch.stack(down, dim=2)  # [B,T,S,Cp] real

        # Per-scale dropout + scale weights, then REAL reconstruct.
        mixed_list = list(mixed_all.unbind(dim=2))
        _sm = self._scale_masked
        processed = [self.dropout_mix(m) * (self.scale_weights[idx] * self.scale_mask[idx]
                                            if _sm else self.scale_weights[idx])
                     for idx, m in enumerate(mixed_list)]
        approx_proc = processed[0]
        details_proc = processed[1:][::-1]
        if self.wavelet_mode == "lifting":
            reconstructed_padded = self.lifting_reconstruct(approx_proc, details_proc)
        else:
            reconstructed_padded = causal_haar_reconstruct(approx_proc, details_proc)

        if self.skip_proj_out:
            projected = reconstructed_padded
        else:
            projected = self.proj_out(reconstructed_padded)
        if self.disable_residual:
            x = self.dropout_proj(projected)
        elif self.learned_residual:
            x = self.residual_alpha_spectral * x + self.dropout_proj(projected)
        else:
            x = x + self.dropout_proj(projected)

        h2 = self.ln2(x)
        mem_out = torch.zeros_like(h2)
        if self.use_mlp:
            mem_out = mem_out + self.alpha_mlp * self.ffwd(h2)
        if self.pkm_enabled:
            mem_out = mem_out + self.alpha_pkm * self.pkm(h2)
        if self.disable_residual:
            x = mem_out
        elif self.learned_residual:
            x = self.residual_alpha_mlp * x + mem_out
        else:
            x = x + mem_out
        return x, None

    def _assoc_retrieve(self, x0, assoc_prev=None):
            """Causal linear-attention associative memory (Katharopoulos linear-transformer read).
            """
            # 1. Perform normalization and residual connections in the active model dtype.
            # This keeps the initial operations matching your model's current precision (e.g., bf16/fp16).
            if self.associative_bypass_cross_layer and assoc_prev is not None:
                # Cast assoc_prev to match x0's dtype to prevent cross-precision addition errors
                x0 = x0 + self.assoc_gamma * assoc_prev.to(x0.dtype)  
                
            x0 = self.assoc_ln(x0)  # pre-norm

            # 2. Project q, k, and v outside the disabled autocast block.
            # This allows PyTorch AMP to accelerate these projections on Tensor Cores (fp16/bf16)
            # and avoids PyTorch's "expected mat1 and mat2 to have same dtype" error.
            q_proj = self.assoc_q(x0)
            k_proj = self.assoc_k(x0)
            v_proj = self.assoc_v(x0)

            # 3. Enter the FP32 block for high-precision attention math and cumulative sums
            with torch.autocast(device_type=x0.device.type, enabled=False):
                # Upcast the projections safely to FP32
                q_proj = q_proj.float()
                k_proj = k_proj.float()
                v_proj = v_proj.float()

                if self.assoc_feature_map == "relu2":
                    q = F.relu(q_proj).square()
                    k = F.relu(k_proj).square()
                elif self.assoc_feature_map == "relu_l2":
                    q = F.normalize(F.relu(q_proj), dim=-1, eps=1e-6)
                    k = F.normalize(F.relu(k_proj), dim=-1, eps=1e-6)
                elif self.assoc_feature_map == "sigmoid_l2":
                    q = F.normalize(torch.sigmoid(q_proj), dim=-1, eps=1e-6)
                    k = F.normalize(torch.sigmoid(k_proj), dim=-1, eps=1e-6)
                elif self.assoc_feature_map == "softplus_l2":
                    q = F.normalize(F.softplus(q_proj), dim=-1, eps=1e-6)
                    k = F.normalize(F.softplus(k_proj), dim=-1, eps=1e-6)
                elif self.assoc_feature_map == "softplus_s":
                    s = self.assoc_log_s.float().exp()  # Ensure the log scale parameter is upcast to float
                    q = F.normalize(F.softplus(s * q_proj), dim=-1, eps=1e-6)
                    k = F.normalize(F.softplus(s * k_proj), dim=-1, eps=1e-6)
                elif self.assoc_feature_map == "relu2_l2":
                    q = F.normalize(F.relu(q_proj).square(), dim=-1, eps=1e-6)
                    k = F.normalize(F.relu(k_proj).square(), dim=-1, eps=1e-6)
                else:  # "elu1" (original)
                    q = F.elu(q_proj) + 1.0
                    k = F.elu(k_proj) + 1.0

                # Causal linear-attention reduction (using the non-negative q and k)
                kv = k.unsqueeze(-1) * v_proj.unsqueeze(-2)         # (B, T, d, d)
                S = kv.cumsum(dim=1)                                 # (B, T, d, d)
                z = k.cumsum(dim=1)                                  # (B, T, d)
                
                num = torch.einsum('btd,btde->bte', q, S)           # (B, T, d) FP32
                den = (q * z).sum(-1, keepdim=True).clamp_min(1e-6) # (B, T, 1) nonneg, bounded
                y = num / den                                       # (B, T, d) match-weighted mean

            # 4. Cast the result back to the linear layer's parameter dtype (e.g., bf16/fp16) for the final projection.
            return self.assoc_out(y.to(self.assoc_out.weight.dtype)) # (B, T, C)

    def forward(self, x: torch.Tensor, prev_state: torch.Tensor = None, token_embeddings: torch.Tensor = None,
                assoc_prev: torch.Tensor = None):
        # Invertible complex wavelet uses a dedicated forward (full complex
        # coefficients carried through the spectral stack, tied reconstruct).
        # Mutually exclusive with recurrence/dense/subband/decompose-bypass-SSM
        # (all hard-errored at model construction), so it needs only the simple
        # single-pass spectral path — kept isolated to leave the real forward
        # below completely untouched.
        if getattr(self, "is_complex_invertible", False):
            return self._forward_complex_invertible(x, prev_state, token_embeddings)
        # Option C: real wavelet + complex MIXER (learned real↔complex projection
        # around the FWHT/mixer). Separate dedicated forward; real path untouched.
        if getattr(self, "is_complex_mixer", False):
            return self._forward_complex_mixer(x, prev_state, token_embeddings)

        _, _, C = x.shape
        assoc_x0 = x if self.associative_bypass_enabled else None
        current_running_mean = None
        gate_bias_scales = None

        if self.decompose_bypass:
            if self.decompose_bypass_ssm:
                # Multi-pole diagonal SSM summary: P EMAs at learned timescales,
                # combined per channel. With cross-window carry off, the scan is
                # seeded from zero each window (cross-window memory then flows
                # through the prev_state / cross_layer_mix path below). With it
                # on, the scan is seeded from the previous window's final pole
                # state so the long poles integrate across block boundaries.
                decay = torch.exp(-F.softplus(self.ssm_theta))  # [C,P] in (0,1)
                seed = None
                if (self.decompose_bypass_ssm_cross_window
                        and self._ssm_carry is not None
                        and self._ssm_carry.shape[0] == x.shape[0]):
                    seed = self._ssm_carry
                current_running_mean, ssm_last = _compute_multipole_ssm(
                    x, decay, self.ssm_G, prev_state=seed,
                )
                if self.decompose_bypass_ssm_cross_window:
                    # Forward-only carry (detached): propagates multi-timescale
                    # memory across windows without cross-window BPTT.
                    self._ssm_carry = ssm_last.detach()
            elif self.decompose_bypass_ema:
                current_running_mean = _compute_data_dependent_ema(
                    x, self.ema_gate.weight, self.ema_gate.bias,
                )
            else:
                current_running_mean = _compute_running_mean(x)

            if prev_state is not None:
                mixed_context = current_running_mean + self.cross_layer_mix(prev_state)
            else:
                mixed_context = current_running_mean

            gate_bias_scales = []
            for s in range(self.s_effective):
                gb = mixed_context * self.history_gains[s].view(1, 1, self.C)
                gb = pad_features_to_pow2(gb, self.Cp)
                gate_bias_scales.append(gb)
            gate_bias_scales = torch.stack(gate_bias_scales, dim=2)  # [B,T,S,Cp]

        if self.per_layer_embedding and token_embeddings is not None:
            x = x + self.embedding_residual_gamma * token_embeddings

        if self.fwpkm_enabled:
            # residual = x; x = residual + FwPKM(x)   (reference qwen3_next_mem.py:1209/:1320)
            # Raw x in: the module's own RMSNorms normalise each projection input.
            x = x + self.fwpkm(x)
        h = self.ln1(x)
        h = pad_features_to_pow2(h, self.Cp)

        # Wavelet decomposition
        if self.wavelet_mode == "lifting":
            approx, details = self.lifting_wavelet(h)
        else:
            approx, details = causal_haar_decompose(h, self.levels)

        # Stack coefficients top-down: [approx, detail_coarsest, ..., detail_finest]
        coeffs_top_down = [approx] + details[::-1]
        stacked_coeffs = torch.stack(coeffs_top_down, dim=2)  # [B, T, S, Cp]
        S = self.s_effective

        if self.wavelet_decomp_norm:
            stacked_coeffs = torch.stack(
                [self.decomp_norms[s](stacked_coeffs[:, :, s, :]) for s in range(S)], dim=2
            )

        # Study 2b: L1 sparsity term on exactly the measured representation. Mean (not
        # sum) so the weight is invariant to B/T/S/Cp and transfers across configs.
        self._l1_aux = stacked_coeffs.abs().mean() if self.coefficient_l1_enabled else None

        # Add decompose bypass bias
        if self.decompose_bypass and gate_bias_scales is not None:
            stacked_coeffs = stacked_coeffs + gate_bias_scales

        # Optional permuted Thue-Morse ±1 sign flips before forward FWHT.
        # Breaks alignment between residual stream axes and Walsh basis modes,
        # preventing energy concentration in specific Walsh components.
        if self.fht_thue_morse_signflips:
            stacked_coeffs = stacked_coeffs * self.fht_signs

        # Optional hard cap on FWHT input: clamp(x, -cap, cap). Bounds FWHT
        # output magnitude to √Cp · cap. At cap=1000, Cp=2048: bound ≈ 45000,
        # safely under fp16's 65504 ceiling. Trade-off: gradient is zero for
        # any element with |x| > cap (dead zone), so weights producing
        # consistently saturated activations get no learning signal.
        if self.fht_input_cap_enabled:
            stacked_coeffs = stacked_coeffs.clamp(-self.fht_input_cap_value, self.fht_input_cap_value)

        # FHT forward
        stacked_spec = (self.fht(stacked_coeffs) if self.mixer_transform is None
                        else self.mixer_transform.forward(stacked_coeffs))

        # Kiruluta shrinkage 'pre': denoise the coefficients before mixing
        # (learned soft-threshold/gain — the prox of an l1 coefficient prior).
        if self.coefficient_shrinkage == "pre":
            stacked_spec = self.coeff_shrink(stacked_spec)

        # Per-scale spectral mixing (with optional depth stacking and optional
        # recurrence — total N*K applications of the mixer between FWHT and
        # iFWHT, see mixer_recurrence_steps / mixer_recurrence_distinct_mixer_count).
        if self.coefficient_shrinkage == "replace":
            # Shrinkage IS the coefficient computation: phi replaces the mixer
            # stack entirely (the WLM-purist configuration).
            mixed_spec = self.coeff_shrink(stacked_spec)
        elif self.mixer_depth == 1:
            current_spec = stacked_spec
            N_trained = self.mixer_recurrence_steps
            K = self.mixer_recurrence_distinct_mixer_count
            # Inference-time depth override ("train deep, infer shallow"): at
            # eval, optionally run fewer outer recurrence steps (N_eff) than
            # trained. 0 = disabled (use trained depth). Eval-only — the training
            # path is untouched, so it never affects learning. N_eff is clamped
            # to [1, N_trained]. Crucially, apply_residual and the step-norm
            # existence stay keyed to the TRAINED depth (N_trained*K), not N_eff,
            # so a recurrence-trained model keeps its input-anchored residual
            # semantics even when truncated to N_eff=1 (one anchored step
            # X0+m(X0)). Only the iteration count and the final-step boundary
            # move with N_eff — a clean monotonic depth sweep. (Dense recurrence
            # is excluded from meaningful truncation: its A matrix is trained for
            # the full trajectory; the override still runs but is not a faithful
            # truncation there.)
            N = N_trained
            if (not self.training) and self.mixer_recurrence_inference_steps > 0:
                N = max(1, min(self.mixer_recurrence_inference_steps, N_trained))
            # Apply residual at every recurrent step (Y = X + mixer(X)) when
            # recurrence is active. Without it, chaining identical or repeated
            # layers can cause representation collapse over many steps.
            # Preserves baseline (N=K=1) behavior when no recurrence is active.
            apply_residual = self.mixer_recurrence_residuals and (N_trained * K > 1)
            # Input injection ("memory channel"): when the recurrence residual
            # is active, re-add the initial post-FWHT spectrum X0 at the input
            # of every mixer application *after the first*, in addition to the
            # running state. This anchors the iteration to the input —
            #     step 1:   X^1 = LN( X0 + m(X0) )              (no injection)
            #     step t>1: X^t = LN( (X^{t-1}+X0) + m(X^{t-1}+X0) )
            # turning a shared-weight residual stack (which drifts and
            # regresses past N=2) into an input-anchored iteration toward a
            # fixed point. X0 accumulates in the stream as a persistent memory
            # channel; the per-step LayerNorm rescales the magnitude. Folded
            # into apply_residual (no separate flag): "residual on" now means
            # the full input-anchored residual. Earlier runs had residual on
            # but lacked this injection — see README "Recurrence (no residual)".
            input_spec = stacked_spec if apply_residual else None
            # DenseNet-style recurrence: keep the full list of step outputs for
            # depth-weighted averaging (states[0]=X0; each application appends
            # its output). Active only when dense is enabled and recurrence runs.
            dense = (self.recur_dense_A is not None) and (N * K > 1)
            states = [stacked_spec] if dense else None
            # Gate caching: compute each bank's gate once on the first cycle
            # (n_idx == 0) and reuse it for cycles 2..N, skipping the W_gate
            # matmul + routing einsum thereafter. Approximation — the gate no
            # longer tracks the evolving state past cycle 1. Only active when
            # there is more than one cycle to amortize over (N > 1).
            cache_gate = (self.mixer_recurrence_cache_gate
                          and self.use_mixer_gate and N > 1 and (N * K > 1))
            gate_cache = [[None] * S for _ in range(K)] if cache_gate else None
            # Outer loop: repeat the K-bank cycle N times.
            # Inner loop: apply each of the K distinct banks once per cycle.
            for n_idx in range(N):
                for bank_idx in range(K):
                    if bank_idx == 0:
                        # Under MoM there is no per-scale bank; the pool is
                        # routed inside the scale loop.
                        step_mixers = None if self.mixer_mom_enabled else self.scale_mixers
                    else:
                        step_mixers = self.scale_mixers_recurrent_extra[bank_idx - 1]
                    # Inject the initial spectrum X0 into this step's input —
                    # feeds the mixer, the gate routing, and the residual base.
                    # Skipped on the very first mixer application: there the
                    # running state already equals X0, so adding it again would
                    # double-count (2·X0). Injection therefore starts at step 2.
                    # When residual is off (apply_residual False), step_spec is
                    # just the running state, preserving baseline behavior.
                    is_first_step = (n_idx == 0 and bank_idx == 0)
                    if dense:
                        # Depth-weighted average over all states so far:
                        # inp_t = sum_{k<=t} A[t,k]*states[k]. A's init makes
                        # this exactly (latest + X0) — the input-anchored
                        # residual — so dense at init == the anchored loop.
                        t_app = n_idx * K + bank_idx
                        row = self.recur_dense_A[t_app, :t_app + 1]
                        if self.mixer_recurrence_dense_normalize:
                            row = torch.softmax(row.float(), dim=0).to(states[0].dtype)
                        step_spec = states[0] * row[0]
                        for k in range(1, t_app + 1):
                            step_spec = step_spec + states[k] * row[k]
                    elif apply_residual and not is_first_step:
                        step_spec = current_spec + input_spec
                    else:
                        step_spec = current_spec
                    # Reuse cached gates on cycles after the first; otherwise
                    # recompute gate routing from this step's (injected) input.
                    reuse_cache = cache_gate and n_idx > 0
                    if self.cross_scale_gating and not reuse_cache:
                        routed_gate_input = torch.einsum(
                            'rs,btsd->btrd', self.scale_routing, step_spec)
                    else:
                        routed_gate_input = None
                    # MoM routing: static, parameter-only — computed once per
                    # application. topw is differentiable (renormalized top-k
                    # softmax slice); aux = expert-usage entropy penalty
                    # (minimized -> uniform usage; guards router collapse).
                    mom_w = mom_i = None
                    if self.mixer_mom_enabled:
                        _g = torch.softmax(self.mom_router.float(), dim=-1)
                        _tv, _ti = torch.topk(_g, self.mixer_mom_topk, dim=-1)
                        mom_w = (_tv / _tv.sum(dim=-1, keepdim=True)).to(step_spec.dtype)
                        mom_i = _ti.tolist()
                        _u = _g.mean(dim=0)
                        self._mom_aux = (_u * (_u + 1e-9).log()).sum()
                    mixed_by_scale = []
                    for s in range(S):
                        Xs = step_spec[:, :, s, :]
                        if reuse_cache:
                            Ys = step_mixers[s](Xs, cached_gate=gate_cache[bank_idx][s])
                        elif cache_gate:
                            Gs = routed_gate_input[:, :, s, :] if routed_gate_input is not None else None
                            Ys, g = step_mixers[s](Xs, gate_input=Gs, return_gate=True)
                            gate_cache[bank_idx][s] = g
                        else:
                            Gs = routed_gate_input[:, :, s, :] if routed_gate_input is not None else None
                            if self.mixer_mom_enabled:
                                Ys = mom_w[s, 0] * self.mom_experts[mom_i[s][0]](Xs, gate_input=Gs)
                                for _j in range(1, self.mixer_mom_topk):
                                    Ys = Ys + mom_w[s, _j] * self.mom_experts[mom_i[s][_j]](Xs, gate_input=Gs)
                            else:
                                Ys = step_mixers[s](Xs, gate_input=Gs)
                        mixed_by_scale.append(Xs + Ys if apply_residual else Ys)
                    current_spec = torch.stack(mixed_by_scale, dim=2)
                    # Per-step LayerNorm — K > 1 only, applied *between*
                    # mixer steps. Skipped on the final step so the canonical
                    # wavelet_recon_norm (after iFWHT) remains the boundary
                    # norm on the way out.
                    is_final_step = (n_idx == N - 1) and (bank_idx == K - 1)
                    if self.mixer_step_norms is not None and not is_final_step:
                        current_spec = torch.stack(
                            [self.mixer_step_norms[s](current_spec[:, :, s, :])
                             for s in range(S)], dim=2
                        )
                    if dense:
                        states.append(current_spec)
            mixed_spec = current_spec
        else:
            # Depth > 1: the entire depth cascade is the unit that recurs.
            # K > 1 is disallowed at depth > 1 (no per-bank allocation), so
            # the only recurrence parameter that matters here is N.
            current_spec = stacked_spec
            for _ in range(self.mixer_recurrence_steps):
                mixed_spec = current_spec
                for d in range(self.mixer_depth):
                    depth_mixers = self.scale_mixers_by_depth[d]
                    mixed_by_scale = []
                    for s in range(S):
                        Xs = mixed_spec[:, :, s, :]
                        if d < self.mixer_depth - 1:
                            # Intermediate: LN + mixer(+bias)
                            Xs_normed = self.mixer_depth_norms[d][s](Xs)
                            if self.mixer_depth_stabilizers:
                                Xs_normed = self.mixer_depth_betas[d] * Xs_normed
                            Ys = depth_mixers[s](Xs_normed)
                            if self.mixer_depth_stabilizers:
                                Ys = self.mixer_depth_alphas[d] * Ys
                            mixed_by_scale.append(Xs + Ys if self.mixer_depth_residuals else Ys)
                        else:
                            # Final: raw mixer, no LN, no bias
                            Ys = depth_mixers[s](Xs)
                            mixed_by_scale.append(Xs + Ys if self.mixer_depth_residuals else Ys)
                    mixed_spec = torch.stack(mixed_by_scale, dim=2)
                # Feed the cascade output back as input for the next recurrence pass.
                current_spec = mixed_spec
            mixed_spec = current_spec

        # Kiruluta shrinkage 'post': denoise the mixed coefficients before
        # reconstruction.
        if self.coefficient_shrinkage == "post":
            mixed_spec = self.coeff_shrink(mixed_spec)

        # Apply same cap to inverse FWHT input (mixer output) so the inverse
        # FWHT output is bounded the same way the forward FWHT output is.
        if self.fht_input_cap_enabled:
            mixed_spec = mixed_spec.clamp(-self.fht_input_cap_value, self.fht_input_cap_value)

        # FHT inverse (self-inverse for orthogonal Hadamard); or the alternative
        # transform's inverse when the mixer-transform ablation is active.
        mixed_all = (self.fht(mixed_spec) if self.mixer_transform is None
                     else self.mixer_transform.inverse(mixed_spec))

        if self.wavelet_recon_norm:
            mixed_all = torch.stack(
                [self.recon_norms[s](mixed_all[:, :, s, :]) for s in range(S)], dim=2
            )

        # Apply same Thue-Morse sign flips after invFWHT. Since D² = I, this
        # restores the residual stream to canonical position-space coordinates
        # — the FWHT path's spectral basis is rotated, but the contribution
        # back to the residual stream is in the original axis system.
        if self.fht_thue_morse_signflips:
            mixed_all = mixed_all * self.fht_signs

        # Unstack and apply scale weights
        mixed_list = list(mixed_all.unbind(dim=2))
        # Per-scale AMB write (alternative to the post-reconstruction residual write):
        # the associative read enters in coefficient space with its own gain per scale,
        # so its contribution carries a scale index like every other block component.
        # NOTE for attribution: the injection is exactly per-scale, but the lifting
        # reconstruct has learned predict/update nets (not linear), so "AMB share of the
        # OUTPUT at scale s" is not exactly decomposable — beta_s is the write gain.
        amb_out = None
        if self.associative_bypass_per_scale:
            amb_out = self._assoc_retrieve(assoc_x0, assoc_prev)
        processed_top_down = []
        for idx, mixed in enumerate(mixed_list):
            mixed = self.dropout_mix(mixed)
            scaled = mixed * (self.scale_weights[idx] * self.scale_mask[idx]
                              if self._scale_masked else self.scale_weights[idx])
            if amb_out is not None:
                scaled = scaled + self.assoc_beta_scale[idx] * amb_out
            processed_top_down.append(scaled)

        # Wavelet reconstruct
        approx_proc = processed_top_down[0]
        details_proc = processed_top_down[1:][::-1]
        if self.wavelet_mode == "lifting":
            if self.is_subband_mode:
                # Subband mode: the 2D wavelet owns reconstruction since it
                # needs to invert both the T-axis and B-axis lifting cascades
                # with the proper (LH, HL, HH) sub-band layout per joint level.
                reconstructed_padded = self.lifting_wavelet.reconstruct_subband(
                    approx_proc, details_proc
                )
            else:
                reconstructed_padded = self.lifting_reconstruct(approx_proc, details_proc)
        else:
            reconstructed_padded = causal_haar_reconstruct(approx_proc, details_proc)

        # Projection and residual
        if self.skip_proj_out:
            projected = reconstructed_padded[:, :, :self.C] if self.Cp != self.C else reconstructed_padded
        else:
            projected = self.proj_out(reconstructed_padded)

        if self.disable_residual:
            x = self.dropout_proj(projected)
        elif self.learned_residual:
            x = self.residual_alpha_spectral * x + self.dropout_proj(projected)
        else:
            x = x + self.dropout_proj(projected)

        # Memory modules (parallel, learned scalar combination)
        h2 = self.ln2(x)
        mem_out = torch.zeros_like(h2)
        if self.use_mlp:
            mem_out = mem_out + self.alpha_mlp * self.ffwd(h2)
        if self.pkm_enabled:
            mem_out = mem_out + self.alpha_pkm * self.pkm(h2)

        if self.disable_residual:
            x = mem_out
        elif self.learned_residual:
            x = self.residual_alpha_mlp * x + mem_out
        else:
            x = x + mem_out

        # Associative-memory bypass: content-addressable retrieval as a parallel
        # residual branch (beta·zero-init-out -> exact identity at init).
        # Full-width residual write — skipped when the per-scale coefficient-space
        # write already injected the read above (they are alternatives, not additive).
        if self.associative_bypass_enabled and not self.associative_bypass_per_scale:
            amb_out = self._assoc_retrieve(assoc_x0, assoc_prev)
            x = x + self.assoc_beta * amb_out

        # Cross-layer memory returns the raw AMB output so the next block can read it.
        if self.associative_bypass_cross_layer:
            return x, current_running_mean, amb_out
        return x, current_running_mean

    def supports_streaming(self) -> bool:
        """True if this block supports bit-exact O(1) ring-buffer streaming decode."""
        return (
            not getattr(self, "is_complex_invertible", False)
            and not getattr(self, "is_complex_mixer", False)
            and self.wavelet_mode == "lifting"
            and isinstance(self.lifting_wavelet, LiftingWaveletDecompose)
            and not self.is_subband_mode
            and not self.fwpkm_enabled
            and not self.associative_bypass_enabled
        )

    def _forward_spectral_body(self, x: torch.Tensor, approx: torch.Tensor,
                               details: List[torch.Tensor],
                               gate_bias_scales: Optional[torch.Tensor]) -> torch.Tensor:
        """Pointwise-in-time spectral stack + reconstruct + residual/MLP tail.
        Shared between prefill_stream ([B, T, C]) and forward_step ([B, 1, C])."""
        coeffs_top_down = [approx] + details[::-1]
        stacked_coeffs = torch.stack(coeffs_top_down, dim=2)  # [B, T, S, Cp]
        S = self.s_effective

        if self.wavelet_decomp_norm:
            stacked_coeffs = torch.stack(
                [self.decomp_norms[s](stacked_coeffs[:, :, s, :]) for s in range(S)], dim=2
            )

        if self.decompose_bypass and gate_bias_scales is not None:
            stacked_coeffs = stacked_coeffs + gate_bias_scales

        if self.fht_thue_morse_signflips:
            stacked_coeffs = stacked_coeffs * self.fht_signs

        if self.fht_input_cap_enabled:
            stacked_coeffs = stacked_coeffs.clamp(-self.fht_input_cap_value, self.fht_input_cap_value)

        stacked_spec = (self.fht(stacked_coeffs) if self.mixer_transform is None
                        else self.mixer_transform.forward(stacked_coeffs))

        if self.coefficient_shrinkage == "pre":
            stacked_spec = self.coeff_shrink(stacked_spec)

        if self.coefficient_shrinkage == "replace":
            mixed_spec = self.coeff_shrink(stacked_spec)
        elif self.mixer_depth == 1:
            current_spec = stacked_spec
            N_trained = self.mixer_recurrence_steps
            K = self.mixer_recurrence_distinct_mixer_count
            N = N_trained
            if (not self.training) and self.mixer_recurrence_inference_steps > 0:
                N = max(1, min(self.mixer_recurrence_inference_steps, N_trained))
            apply_residual = self.mixer_recurrence_residuals and (N_trained * K > 1)
            input_spec = stacked_spec if apply_residual else None
            dense = (self.recur_dense_A is not None) and (N * K > 1)
            states = [stacked_spec] if dense else None
            cache_gate = (self.mixer_recurrence_cache_gate
                          and self.use_mixer_gate and N > 1 and (N * K > 1))
            gate_cache = [[None] * S for _ in range(K)] if cache_gate else None
            for n_idx in range(N):
                for bank_idx in range(K):
                    step_mixers = (None if self.mixer_mom_enabled else self.scale_mixers) \
                        if bank_idx == 0 else self.scale_mixers_recurrent_extra[bank_idx - 1]
                    is_first_step = (n_idx == 0 and bank_idx == 0)
                    if dense:
                        t_app = n_idx * K + bank_idx
                        row = self.recur_dense_A[t_app, :t_app + 1]
                        if self.mixer_recurrence_dense_normalize:
                            row = torch.softmax(row.float(), dim=0).to(states[0].dtype)
                        step_spec = states[0] * row[0]
                        for k in range(1, t_app + 1):
                            step_spec = step_spec + states[k] * row[k]
                    elif apply_residual and not is_first_step:
                        step_spec = current_spec + input_spec
                    else:
                        step_spec = current_spec
                    reuse_cache = cache_gate and n_idx > 0
                    routed_gate_input = (
                        torch.einsum('rs,btsd->btrd', self.scale_routing, step_spec)
                        if (self.cross_scale_gating and not reuse_cache) else None
                    )
                    mom_w = mom_i = None
                    if self.mixer_mom_enabled:
                        _g = torch.softmax(self.mom_router.float(), dim=-1)
                        _tv, _ti = torch.topk(_g, self.mixer_mom_topk, dim=-1)
                        mom_w = (_tv / _tv.sum(dim=-1, keepdim=True)).to(step_spec.dtype)
                        mom_i = _ti.tolist()
                    mixed_by_scale = []
                    for s in range(S):
                        Xs = step_spec[:, :, s, :]
                        if reuse_cache:
                            Ys = step_mixers[s](Xs, cached_gate=gate_cache[bank_idx][s])
                        elif cache_gate:
                            Gs = routed_gate_input[:, :, s, :] if routed_gate_input is not None else None
                            Ys, g = step_mixers[s](Xs, gate_input=Gs, return_gate=True)
                            gate_cache[bank_idx][s] = g
                        else:
                            Gs = routed_gate_input[:, :, s, :] if routed_gate_input is not None else None
                            if self.mixer_mom_enabled:
                                Ys = mom_w[s, 0] * self.mom_experts[mom_i[s][0]](Xs, gate_input=Gs)
                                for _j in range(1, self.mixer_mom_topk):
                                    Ys = Ys + mom_w[s, _j] * self.mom_experts[mom_i[s][_j]](Xs, gate_input=Gs)
                            else:
                                Ys = step_mixers[s](Xs, gate_input=Gs)
                        mixed_by_scale.append(Xs + Ys if apply_residual else Ys)
                    current_spec = torch.stack(mixed_by_scale, dim=2)
                    is_final_step = (n_idx == N - 1) and (bank_idx == K - 1)
                    if self.mixer_step_norms is not None and not is_final_step:
                        current_spec = torch.stack(
                            [self.mixer_step_norms[s](current_spec[:, :, s, :]) for s in range(S)], dim=2
                        )
                    if dense:
                        states.append(current_spec)
            mixed_spec = current_spec
        else:
            current_spec = stacked_spec
            for _ in range(self.mixer_recurrence_steps):
                mixed_spec = current_spec
                for d in range(self.mixer_depth):
                    depth_mixers = self.scale_mixers_by_depth[d]
                    mixed_by_scale = []
                    for s in range(S):
                        Xs = mixed_spec[:, :, s, :]
                        if d < self.mixer_depth - 1:
                            Xs_normed = self.mixer_depth_norms[d][s](Xs)
                            if self.mixer_depth_stabilizers:
                                Xs_normed = self.mixer_depth_betas[d] * Xs_normed
                            Ys = depth_mixers[s](Xs_normed)
                            if self.mixer_depth_stabilizers:
                                Ys = self.mixer_depth_alphas[d] * Ys
                            mixed_by_scale.append(Xs + Ys if self.mixer_depth_residuals else Ys)
                        else:
                            Ys = depth_mixers[s](Xs)
                            mixed_by_scale.append(Xs + Ys if self.mixer_depth_residuals else Ys)
                    mixed_spec = torch.stack(mixed_by_scale, dim=2)
                current_spec = mixed_spec
            mixed_spec = current_spec

        if self.coefficient_shrinkage == "post":
            mixed_spec = self.coeff_shrink(mixed_spec)

        if self.fht_input_cap_enabled:
            mixed_spec = mixed_spec.clamp(-self.fht_input_cap_value, self.fht_input_cap_value)

        mixed_all = (self.fht(mixed_spec) if self.mixer_transform is None
                     else self.mixer_transform.inverse(mixed_spec))

        if self.wavelet_recon_norm:
            mixed_all = torch.stack(
                [self.recon_norms[s](mixed_all[:, :, s, :]) for s in range(S)], dim=2
            )

        if self.fht_thue_morse_signflips:
            mixed_all = mixed_all * self.fht_signs

        mixed_list = list(mixed_all.unbind(dim=2))
        processed_top_down = []
        for idx, mixed in enumerate(mixed_list):
            mixed = self.dropout_mix(mixed)
            scaled = mixed * (self.scale_weights[idx] * self.scale_mask[idx]
                              if self._scale_masked else self.scale_weights[idx])
            processed_top_down.append(scaled)

        approx_proc = processed_top_down[0]
        details_proc = processed_top_down[1:][::-1]
        reconstructed_padded = self.lifting_reconstruct(approx_proc, details_proc)

        if self.skip_proj_out:
            projected = reconstructed_padded[:, :, :self.C] if self.Cp != self.C else reconstructed_padded
        else:
            projected = self.proj_out(reconstructed_padded)

        if self.disable_residual:
            x = self.dropout_proj(projected)
        elif self.learned_residual:
            x = self.residual_alpha_spectral * x + self.dropout_proj(projected)
        else:
            x = x + self.dropout_proj(projected)

        if self.use_mlp or self.pkm_enabled or self.disable_residual or self.learned_residual:
            h2 = self.ln2(x)
            mem_out = torch.zeros_like(h2)
            if self.use_mlp:
                mem_out = mem_out + self.alpha_mlp * self.ffwd(h2)
            if self.pkm_enabled:
                mem_out = mem_out + self.alpha_pkm * self.pkm(h2)
            if self.disable_residual:
                x = mem_out
            elif self.learned_residual:
                x = self.residual_alpha_mlp * x + mem_out
            else:
                x = x + mem_out

        return x

    def forward_prefill_stream(self, x: torch.Tensor, prev_state: Optional[torch.Tensor] = None,
                               token_embeddings: Optional[torch.Tensor] = None):
        """Vectorized prefill forward that initializes this block's O(1) streaming cache."""
        current_running_mean = None
        gate_bias_scales = None
        bypass_state = {}

        if self.decompose_bypass:
            if self.decompose_bypass_ssm:
                decay = torch.exp(-F.softplus(self.ssm_theta))
                current_running_mean, ssm_last = _compute_multipole_ssm(x, decay, self.ssm_G, prev_state=None)
                bypass_state['ssm_last'] = ssm_last.float()
            elif self.decompose_bypass_ema:
                current_running_mean = _compute_data_dependent_ema(
                    x, self.ema_gate.weight, self.ema_gate.bias)
                bypass_state['ema_last'] = current_running_mean[:, -1:, :].float()
            else:
                current_running_mean = _compute_running_mean(x)
                bypass_state['rm_sum'] = x.float().sum(dim=1, keepdim=True)
                bypass_state['rm_count'] = x.size(1)

            mixed_context = (current_running_mean + self.cross_layer_mix(prev_state)
                             if prev_state is not None else current_running_mean)
            gate_bias_scales = torch.stack([
                pad_features_to_pow2(mixed_context * self.history_gains[s].view(1, 1, self.C), self.Cp)
                for s in range(self.s_effective)
            ], dim=2)

        if self.per_layer_embedding and token_embeddings is not None:
            x = x + self.embedding_residual_gamma * token_embeddings

        h = pad_features_to_pow2(self.ln1(x), self.Cp)
        approx, details, rings, ptrs = self.lifting_wavelet.forward_prefill_cache(h)
        x = self._forward_spectral_body(x, approx, details, gate_bias_scales)
        block_cache = {'rings': rings, 'ptrs': ptrs, 'bypass': bypass_state}
        return x, current_running_mean, block_cache

    def forward_step(self, x_t: torch.Tensor, block_cache: dict,
                     prev_state: Optional[torch.Tensor] = None,
                     token_embeddings: Optional[torch.Tensor] = None):
        """O(1)-per-token streaming forward step on x_t of shape [B, 1, C]."""
        current_running_mean = None
        gate_bias_scales = None

        if self.decompose_bypass:
            bs = block_cache['bypass']
            if self.decompose_bypass_ssm:
                decay = torch.exp(-F.softplus(self.ssm_theta)).to(torch.float32)  # [C, P]
                h_prev = bs['ssm_last']  # [B, C, P]
                x_f = x_t.squeeze(1).float().unsqueeze(-1)  # [B, C, 1]
                h_new = decay.unsqueeze(0) * h_prev + (1.0 - decay.unsqueeze(0)) * x_f
                bs['ssm_last'] = h_new
                current_running_mean = torch.einsum(
                    'bcp,cp->bc', h_new, self.ssm_G.to(torch.float32)
                ).unsqueeze(1).to(x_t.dtype)
            elif self.decompose_bypass_ema:
                alpha = torch.sigmoid(
                    F.linear(x_t, self.ema_gate.weight, self.ema_gate.bias)
                ).float()
                ema_new = alpha * bs['ema_last'] + (1.0 - alpha) * x_t.float()
                bs['ema_last'] = ema_new
                current_running_mean = ema_new.to(x_t.dtype)
            else:
                bs['rm_sum'] = bs['rm_sum'] + x_t.float()
                bs['rm_count'] += 1
                current_running_mean = (bs['rm_sum'] / float(bs['rm_count'])).to(x_t.dtype)

            mixed_context = (current_running_mean + self.cross_layer_mix(prev_state)
                             if prev_state is not None else current_running_mean)
            gate_bias_scales = torch.stack([
                pad_features_to_pow2(mixed_context * self.history_gains[s].view(1, 1, self.C), self.Cp)
                for s in range(self.s_effective)
            ], dim=2)

        if self.per_layer_embedding and token_embeddings is not None:
            x_t = x_t + self.embedding_residual_gamma * token_embeddings

        h = pad_features_to_pow2(self.ln1(x_t), self.Cp)
        approx, details = self.lifting_wavelet.forward_step(h, block_cache['rings'], block_cache['ptrs'])
        x_out = self._forward_spectral_body(x_t, approx, details, gate_bias_scales)
        return x_out, current_running_mean


class WaveletLMBlockMoE(nn.Module):
    """Block-level Mixture of Experts: a per-layer pool of E INDEPENDENT
    WaveletLMBlocks — each with its own lifting wavelets, mixers, bypass, and
    reconstruction ("own wavelets and everything in between") — with a learned
    per-token router selecting the top-k experts.

    Distinct from Mixture-of-Mixers (`mixer_mom_*`): MoM shares only the mixers
    behind one decomposition via a STATIC per-scale router; here the router is
    DATA-DEPENDENT (a Linear on the token state), so Switch-style load-balance
    aux is the correct regularizer (and is meaningful, unlike for MoM).

    Compute is DENSE: routing individual tokens through a sequence transform
    can't be sparsified without breaking the transform, so every expert runs on
    the full sequence and outputs are blended per token. Cost is ~E x a single
    block — capacity, not efficiency. top_k only controls how many experts'
    outputs blend per token, not FLOPs (all experts run in training so the aux
    gradient and graph stay well-defined; inference skips experts no token
    selects). Presents the standard layer interface (x, prev_state,
    token_embeddings) -> (out, state) and exposes `_moe_aux` for the top-level
    loss to collect, matching the MoM plumbing.
    """

    def __init__(self, C, block_factory, num_experts=4, top_k=2, device=None,
                 gradient_checkpointing=False, scale_ladder=False):
        super().__init__()
        if top_k > num_experts:
            raise ValueError("block_moe_topk cannot exceed block_moe_experts")
        self.C = C
        self.num_experts = num_experts
        self.top_k = top_k
        self.experts = nn.ModuleList([block_factory() for _ in range(num_experts)])
        if scale_ladder:
            # COARSE-ONLY LADDER. Expert k keeps scales [0, S - k*S//E), and s0 is the
            # COARSEST band, so higher k = fewer, coarser scales = longer effective span
            # with less detail (coarse bands integrate, lag-1 rho ~0.41; fine bands are
            # memoryless, ~0.07 — Finding 17). Expert 0 keeps everything, so the ladder is
            # nested and no expert is starved.
            #
            # HONEST SCOPE: this is the RESOLUTION half only. Without the decimating
            # compressor the window is still block_size, so experts get less detail
            # WITHOUT more span. A loss here is therefore weak evidence (dropping fine
            # bands costs information by itself); a WIN is the informative outcome.
            S_ = self.experts[0].scale_mask.numel()
            for k, ex in enumerate(self.experts):
                keep = max(1, S_ - k * (S_ // max(num_experts, 1)))
                m = torch.zeros_like(ex.scale_mask); m[:keep] = 1.0
                ex.scale_mask.copy_(m)
                ex._scale_masked = True
                ex._masked_scales = frozenset(range(keep, S_))
            print("[Block-MoE] coarse-only scale ladder: "
                  + ", ".join(f"e{k}<-s0..s{int(ex.scale_mask.sum())-1}"
                              for k, ex in enumerate(self.experts)))
        self.router = nn.Linear(C, num_experts, bias=False, device=device)
        nn.init.normal_(self.router.weight, std=0.02)
        self._moe_aux = None
        # Checkpoint the EXPERTS (the memory-heavy part), never the router/aux —
        # a side-effect aux set inside an outer checkpoint is silently detached
        # (no-grad forward), leaving load-balancing inert. So the MoE self-
        # checkpoints its experts and the top-level loop skips it (see forward).
        self.gradient_checkpointing = gradient_checkpointing

    def forward(self, x, prev_state=None, token_embeddings=None, assoc_prev=None):
        # assoc_prev is accepted because the top-level loop passes it UNCONDITIONALLY
        # (model.py ~3993) and MoE layers never take the checkpointing branch that omits
        # it — so without this parameter every block-MoE run dies on the first forward with
        # "unexpected keyword argument 'assoc_prev'". Caught by the scale-ladder smoke test
        # 2026-07-27; MOEA would have crashed at step 0.
        #
        # AMB is parked, so assoc_prev is None in every shipping config. Cross-layer AMB
        # state through a top-k router is genuinely undefined (which expert's memory
        # continues the chain?), so refuse rather than silently pick one.
        if assoc_prev is not None:
            raise NotImplementedError(
                "block-MoE with associative_bypass_cross_layer is undefined: cross-layer "
                "AMB state has no single owner under top-k routing. Disable one of them.")
        probs = F.softmax(self.router(x.float()), dim=-1)          # (B,T,E)
        topw, topi = torch.topk(probs, self.top_k, dim=-1)         # (B,T,k)
        topw = (topw / topw.sum(dim=-1, keepdim=True)).to(x.dtype)

        # Switch-style load-balance aux: f_e = fraction of routing slots given
        # to expert e; P_e = mean router probability to e; aux = E * <f, P>.
        # Minimized when usage is uniform — guards router collapse. Valid here
        # because routing is genuinely data-dependent (unlike MoM's static router).
        onehot = F.one_hot(topi, self.num_experts).sum(dim=2).float()  # (B,T,E)
        f_e = onehot.reshape(-1, self.num_experts).mean(0)
        P_e = probs.reshape(-1, self.num_experts).mean(0)
        self._moe_aux = self.num_experts * (f_e * P_e).sum()

        # Dense evaluation, blended per token. The running-mean bypass state is
        # (B,T,C) and linearly combinable, so the forwarded state is the same
        # router-weighted blend as the output.
        out = torch.zeros_like(x)
        state_acc = None
        skip_unused = not self.training
        ckpt = self.gradient_checkpointing and self.training
        for e in range(self.num_experts):
            sel = (topi == e)                                   # (B,T,k) bool
            w_e = (topw * sel).sum(dim=-1, keepdim=True)        # (B,T,1)
            if skip_unused and not bool(sel.any()):
                continue
            if ckpt:
                ye, se = checkpoint(self.experts[e], x, prev_state,
                                    token_embeddings, use_reentrant=False)
            else:
                ye, se = self.experts[e](x, prev_state=prev_state,
                                         token_embeddings=token_embeddings)
            out = out + w_e * ye
            if se is not None:
                state_acc = se * w_e if state_acc is None else state_acc + se * w_e
        return out, state_acc


# ==============================================================================
# 8. WaveletLM LANGUAGE MODEL
# ==============================================================================

class WaveletLM(nn.Module):
    def __init__(self, vocab_size, config, device=None):
        super().__init__()

        self.C = config['C']
        C = self.C
        self.vocab_size = vocab_size

        # Embedding
        if config.get('sparse_encoder_decoder_embedding', False):
            from tools.encoder_decoder_embedding import EncoderDecoderEmbedding
            C_emb = int(config.get('sparse_encoder_decoder_embedding_C', C))
            self.token_embedding = EncoderDecoderEmbedding(vocab_size, C_emb, C)
            full_dense = vocab_size * C
            eff = self.token_embedding.effective_param_count()
            reduction = (1 - eff / full_dense) * 100 if C_emb < C else 0.0
            full_note = "(full-rank: C_emb == C)" if C_emb >= C else f"({reduction:.1f}% reduction vs dense V·C)"
            print(
                f"[Embedding] EncoderDecoderEmbedding: V={vocab_size}, C_emb={C_emb}, C={C} "
                f"-- {eff:,} of dense {full_dense:,} embedding params {full_note}"
            )
        elif config.get('sparse_pq_embedding_enabled', False):
            from tools.sparse_pq_embedding import SparsePQEmbedding
            density = config.get('sparse_pq_embedding_density', 0.1)
            mode = config.get('sparse_pq_embedding_mode', 'structural')
            epsilon = config.get('sparse_pq_embedding_epsilon', 0.0) or 0.0
            self.token_embedding = SparsePQEmbedding(
                vocab_size, C, density=density, mode=mode,
                init_std=1.0 / math.sqrt(C), epsilon=epsilon,
            )
            print(
                f"[Embedding] SparsePQEmbedding: p={self.token_embedding.p}, "
                f"q={self.token_embedding.q}, N'={self.token_embedding.N_prime}, "
                f"phantom_rows={self.token_embedding.phantom_rows}, "
                f"density={self.token_embedding.density_actual:.4f}, "
                f"epsilon={self.token_embedding.epsilon:.2e} "
                f"({self.token_embedding.effective_param_count():,} of "
                f"{self.token_embedding.weight.numel():,} params)"
            )
        else:
            self.token_embedding = nn.Embedding(vocab_size, C)
            nn.init.normal_(self.token_embedding.weight, mean=0.0, std=1.0 / math.sqrt(C))

        # Dropout
        self.dropout_emb = nn.Dropout(config.get('dropout_embedding', 0.0))
        self.dropout_lm = nn.Dropout(config.get('dropout_lm_head', 0.0))

        # Gradient checkpointing
        self.gradient_checkpointing = config.get('gradient_checkpointing', False)
        if config.get("associative_bypass_cross_layer", False):
            if self.gradient_checkpointing:
                raise ValueError(
                    "associative_bypass_cross_layer is incompatible with gradient_checkpointing: "
                    "the cross-layer AMB read is threaded outside the checkpointed region, so its "
                    "gradient to the previous block would be dropped on recompute.")
            if config.get("multinodal_enabled", False):
                raise ValueError(
                    "associative_bypass_cross_layer is not supported with multinodal "
                    "(the per-cell forward does not thread the AMB memory).")

        # Wavelet config
        wavelet_mode = config.get("wavelet_mode", "lifting")
        lifting_hidden_mult = config.get("lifting_hidden_mult", 1)
        lifting_init = config.get("lifting_init", "haar")
        lifting_dropout = config.get("lifting_dropout", 0.0)
        lifting_linear_only = config.get("lifting_linear_only", True)
        skip_proj_out = config.get("skip_proj_out", True)
        learned_residual = config.get("learned_residual", True)
        disable_residual = config.get("disable_residual", False)

        # Off-diagonal structural / top-k prior config (Option B unified flag).
        lifting_offdiag_structure = config.get("lifting_offdiag_structure", "none")
        lifting_block_size = config.get("lifting_block_size", 64)
        lifting_band_width = config.get("lifting_band_width", 64)
        lifting_monarch_blocks = config.get("lifting_monarch_blocks", 32)
        lifting_offdiag_density = config.get("lifting_offdiag_density", 0.0)
        lifting_offdiag_mask_seed = config.get("lifting_offdiag_mask_seed", 1337)
        lifting_offdiag_mask_checkpoint = config.get("lifting_offdiag_mask_checkpoint", "")

        # For magnitude_topk, load the reference checkpoint and extract the trained
        # lifting weights as a dict keyed by (level, role, lin_idx). Other modes
        # don't need a reference, so this dict stays None and is ignored downstream.
        lifting_reference_weights = None
        if lifting_offdiag_structure == "magnitude_topk":
            if not lifting_offdiag_mask_checkpoint:
                raise ValueError(
                    "lifting_offdiag_structure='magnitude_topk' requires "
                    "lifting_offdiag_mask_checkpoint (path to a trained checkpoint "
                    "to rank off-diagonal positions by magnitude)."
                )
            lifting_reference_weights = _load_lifting_reference_weights(
                lifting_offdiag_mask_checkpoint
            )
            print(
                f"[Lifting] magnitude_topk: loaded {len(lifting_reference_weights)} "
                f"reference weights from {lifting_offdiag_mask_checkpoint}"
            )
        if lifting_offdiag_structure not in (None, "none"):
            print(
                f"[Lifting] lifting_offdiag_structure={lifting_offdiag_structure!r}, "
                f"density={lifting_offdiag_density}, "
                f"block_size={lifting_block_size}, band_width={lifting_band_width}, "
                f"monarch_blocks={lifting_monarch_blocks}, seed={lifting_offdiag_mask_seed}"
            )

        # Shared lifting wavelet module
        shared_lifting = None
        shared_lifting_reconstruct = None
        self.shared_lifting_weights = config.get("shared_lifting_weights", True)

        # Complex wavelet basis: a shift-invariance-motivated variant living in
        # tools/complex_wavelets.py. It collapses complex->real before returning
        # coefficients (so downstream FWHT/mixer are untouched), which breaks the
        # perfect-reconstruction identity the real path has. It is therefore
        # mutually exclusive with every feature that relies on that identity or
        # on a real decompose. Enforced here as hard errors (no silent override).
        # Option C (complex MIXER, real wavelet): mutually exclusive with the
        # complex wavelet basis, recurrence, and mixer_depth>1. Uses the normal
        # real shared-lifting path below; the complex machinery is per-block.
        # Mixer-transform ablation guard: the alternative transforms (identity/
        # dht/dct) are wired only into the real path, so they cannot combine with
        # the complex wavelet basis or the complex mixer (both use self.fht
        # directly). Validate the name up front too.
        _mt = config.get("mixer_transform", "fwht")
        if _mt != "fwht":
            if _mt not in MixerTransform.VALID:
                raise ValueError(
                    f"Unknown mixer_transform {_mt!r}; expected 'fwht' or one of {MixerTransform.VALID}")
            if config.get("wavelet_basis", "real") == "complex" or config.get("complex_mixer", False):
                raise ValueError(
                    "mixer_transform != 'fwht' is mutually exclusive with the complex paths "
                    "(wavelet_basis='complex' / complex_mixer), which use the FWHT directly.")

        # Kiruluta coefficient shrinkage: real-path only (the complex forwards
        # have their own spectral stack and are not wired for it).
        _cs = config.get("coefficient_shrinkage", "off")
        if _cs != "off":
            if _cs not in ("pre", "post", "replace"):
                raise ValueError(
                    f"Unknown coefficient_shrinkage {_cs!r}; expected off|pre|post|replace")
            if config.get("wavelet_basis", "real") == "complex" or config.get("complex_mixer", False):
                raise ValueError(
                    "coefficient_shrinkage is mutually exclusive with the complex paths "
                    "(wavelet_basis='complex' / complex_mixer).")

        if config.get("complex_mixer", False):
            if config.get("wavelet_basis", "real") == "complex":
                raise ValueError(
                    "complex_mixer (Option C) is mutually exclusive with "
                    "wavelet_basis='complex' — they are two homes for the same "
                    "idea; enable only one.")
            _N = int(config.get("mixer_recurrence_steps", 1))
            _K = int(config.get("mixer_recurrence_distinct_mixer_count", 1))
            if _N * _K > 1:
                raise ValueError("complex_mixer is mutually exclusive with mixer recurrence.")
            if int(config.get("mixer_depth", 1)) != 1:
                raise ValueError("complex_mixer requires mixer_depth=1.")
            cact = config.get("complex_mixer_activation", "split")
            if cact not in ("split", "modulus_phase"):
                raise ValueError(
                    f"complex_mixer_activation must be 'split'|'modulus_phase', got {cact!r}.")

        wavelet_basis = config.get("wavelet_basis", "real")
        if wavelet_basis == "complex":
            if wavelet_mode != "lifting":
                raise ValueError("wavelet_basis='complex' requires wavelet_mode='lifting'.")
            if not self.shared_lifting_weights:
                raise ValueError(
                    "wavelet_basis='complex' requires shared_lifting_weights=true "
                    "(per-layer complex wavelets would be ~2x params per layer).")
            _N = int(config.get("mixer_recurrence_steps", 1))
            _K = int(config.get("mixer_recurrence_distinct_mixer_count", 1))
            if _N * _K > 1:
                raise ValueError(
                    "wavelet_basis='complex' is mutually exclusive with mixer "
                    "recurrence.")
            if int(config.get("mixer_depth", 1)) != 1:
                raise ValueError(
                    "wavelet_basis='complex' requires mixer_depth=1 (the complex "
                    "spectral path is single-application).")
            for bad, name in [
                (config.get("untied_reconstruction", False), "untied_reconstruction"),
                (config.get("multi_basis_lifting", False), "multi_basis_lifting"),
                (config.get("wavelet_2d_mode", "off") != "off", "wavelet_2d_mode"),
                (config.get("lifting_diaglowrank", False), "lifting_diaglowrank"),
                (config.get("lifting_level_sharing", False), "lifting_level_sharing"),
                (config.get("lifting_offdiag_structure", "none") not in (None, "none"),
                 "lifting_offdiag_structure"),
                # wavelet_crawl is a LiftingWaveletDecompose feature the complex
                # trees do not implement; allowing it would SILENTLY ignore crawl
                # and break the matched-control comparison. Error instead.
                (config.get("wavelet_crawl", False), "wavelet_crawl"),
            ]:
                if bad:
                    raise ValueError(
                        f"wavelet_basis='complex' is mutually exclusive with {name}.")
            from tools.complex_wavelets import build_complex_wavelet
            Cp = next_pow2(C)
            shared_lifting, shared_lifting_reconstruct = build_complex_wavelet(
                config, levels=config['levels'], C=Cp, device=device)
            # Invertible reconstruct is TIED (reuses decompose's update_nets), so
            # it adds no independent params — count decompose only to avoid
            # double-counting the shared nets.
            n_params = sum(p.numel() for p in shared_lifting.parameters())
            print(
                f"[Lifting] COMPLEX wavelet basis (invertible, tied): "
                f"mixer_activation={config.get('complex_mixer_activation', 'split')!r}, "
                f"shared across all layers: {n_params/1e6:.2f}M params")

        # Dilation-schedule generalization (2026-07-20): the level ladder may be
        # an arbitrary sorted list instead of dyadic 2^l. Two config routes:
        # `wavelet_dilation_schedule` (explicit list) or
        # `prime_power_wavelet_basis_max` = P (union the dyadic ladder with all
        # prime powers p^k for odd primes p <= P, capped at
        # `prime_power_dilation_cap`, default 128). Either implies
        # levels = len(schedule); per_scale_mixer_widths must be sized to
        # len(schedule)+1. Requires the shared-lifting default (real basis,
        # single-basis lifting) so exactly one module carries the ladder.
        _schedule = config.get("wavelet_dilation_schedule", None)
        _pp_max = int(config.get("prime_power_wavelet_basis_max", 0) or 0)
        if _pp_max and not _schedule:
            _cap = int(config.get("prime_power_dilation_cap", 128))
            _pp = []
            for _p in range(3, _pp_max + 1):
                if _p > 1 and all(_p % _d for _d in range(2, int(_p ** 0.5) + 1)):
                    _q = _p
                    while _q <= _cap:
                        _pp.append(_q)
                        _q *= _p
            _schedule = sorted(set([1 << _l for _l in range(config['levels'])] + _pp))
        if _schedule:
            _schedule = sorted(set(int(_d) for _d in _schedule))
            if (not self.shared_lifting_weights or wavelet_basis == "complex"
                    or config.get("multi_basis_lifting", False)):
                raise ValueError(
                    "wavelet_dilation_schedule / prime_power_wavelet_basis_max require "
                    "shared_lifting_weights=true, real basis, single-basis lifting")
            config['levels'] = len(_schedule)
            # PIN THE RESOLVED SCHEDULE so a rebuild from this same dict is IDEMPOTENT.
            # The line above mutates config['levels'] (7 -> 12 for the prime-power ladder),
            # and the dyadic half of the schedule is derived FROM config['levels'] at :3650.
            # Constructing twice therefore compounded: 7 -> 12 levels on the training build,
            # then 12 -> 17 on the benchmark reload (dyadic ran to 2^11=2048), so S went 13
            # -> 18 and the width check at :2228 killed PP1's benchmark after 6.64h of
            # completed training on 2026-07-30. Writing the schedule back means the
            # `if _pp_max and not _schedule` guard at :3641 short-circuits on every later
            # build and the architecture is fixed after the first construction.
            config['wavelet_dilation_schedule'] = list(_schedule)
            print(f"[Lifting] Dilation schedule ({len(_schedule)} levels): {_schedule}")
        self._dilation_schedule = _schedule
        self.mixer_mom_aux_weight = float(config.get("mixer_mom_aux_weight", 0.01)) \
            if config.get("mixer_mom_enabled", False) else 0.0

        if wavelet_mode == "lifting" and self.shared_lifting_weights and wavelet_basis != "complex":
            # Must match the block's self.Cp (this module is passed into every
            # block): pad to pow2 only when a 2^n-axis transform is in use.
            Cp = next_pow2(C) if _mt in ("fwht", "learned_butterfly") else C
            shared_lifting = LiftingWaveletDecompose(
                levels=config['levels'],
                dilation_schedule=self._dilation_schedule,
                C=Cp,
                hidden_mult=lifting_hidden_mult,
                init_wavelet=lifting_init,
                dropout=lifting_dropout,
                linear_only=lifting_linear_only,
                device=device,
                stab_lifting_level_scaling=(
                    config.get("stable_parametrization", False)
                    or config.get("stab_lifting_level_scaling", False)
                ),
                wavelet_crawl=config.get("wavelet_crawl", False),
                wavelet_crawl_k=config.get("wavelet_crawl_k", 3),
                lifting_diaglowrank=config.get("lifting_diaglowrank", False),
                lifting_level_sharing=config.get("lifting_level_sharing", False),
                lifting_offdiag_structure=lifting_offdiag_structure,
                lifting_block_size=lifting_block_size,
                lifting_band_width=lifting_band_width,
                lifting_monarch_blocks=lifting_monarch_blocks,
                lifting_offdiag_density=lifting_offdiag_density,
                lifting_offdiag_mask_seed=lifting_offdiag_mask_seed,
                lifting_reference_weights=lifting_reference_weights,
            )
            # 2D wavelet over (batch, token): wrap the 1D T-axis lifting in
            # the 2D module when `wavelet_2d_mode != "off"`. Mode semantics
            # documented in tools/two_d_wavelets.py:
            #   - "passthrough": Phase 1 scaffold (no-op delegation to 1D)
            #   - "internal":    Phase 2.A (B-axis lift + per-sub-band scale +
            #                    B-axis inverse → same output shape as 1D)
            #   - "subband":     Phase 2.B (4 sub-bands exposed; NOT YET IMPL)
            wavelet_2d_mode = config.get("wavelet_2d_mode", "off")
            if wavelet_2d_mode != "off":
                from tools.two_d_wavelets import build_lifting_wavelet_2d
                shared_lifting = build_lifting_wavelet_2d(
                    t_wavelet=shared_lifting,
                    config=config,
                )
                print(
                    f"[Lifting] 2D wavelet enabled (mode={wavelet_2d_mode!r}). "
                    f"b_levels={shared_lifting.b_levels}, "
                    f"init_zero={config.get('wavelet_2d_init_zero', True)}, "
                    f"state_passing={config.get('wavelet_2d_state_passing', False)}"
                )
            lifting_params = sum(p.numel() for p in shared_lifting.parameters())
            print(f"[Lifting] Shared across all layers: {lifting_params/1e6:.2f}M params (dense)")

        if config.get("untied_reconstruction", False):
            print(f"[Lifting] Untied reconstruction: per-layer separate decompose/reconstruct weights")

        if config.get("cross_scale_gating", False):
            print(f"[Mixer] Cross-scale gating (routing): learned (S, S) routing matrix per layer, init to identity")

        if config.get("multi_basis_lifting", False):
            inits = config.get("multi_basis_inits", None) or ["haar", "random"]
            print(f"[Lifting] Multi-basis lifting: K={len(inits)} parallel wavelets per layer, inits={inits}")

        if config.get("per_scale_mixer_widths", None) is not None:
            widths = config["per_scale_mixer_widths"]
            print(f"[Mixer] Per-scale widths: multipliers={widths}")

        # Resolve stable parametrization flags (master OR individual)
        sp_master = config.get("stable_parametrization", False)
        stab_spectral_norm = sp_master or config.get("stab_spectral_norm", False)
        stab_ff_scaling = sp_master or config.get("stab_ff_scaling", False)
        stab_embed_scaling = sp_master or config.get("stab_embed_scaling", False)
        stab_proj_out_scaling = sp_master or config.get("stab_proj_out_scaling", False)
        stab_mixer_eps_scaling = sp_master or config.get("stab_mixer_eps_scaling", False)
        stab_lifting_level_scaling = sp_master or config.get("stab_lifting_level_scaling", False)
        self.stab_embed_scaling = stab_embed_scaling
        self._embed_scale = math.sqrt(C) if stab_embed_scaling else 1.0
        any_stab = any([
            stab_spectral_norm, stab_ff_scaling, stab_embed_scaling,
            stab_proj_out_scaling, stab_mixer_eps_scaling, stab_lifting_level_scaling,
        ])
        if config.get("wavelet_crawl", False):
            K = config.get("wavelet_crawl_k", 3)
            print(f"[Lifting] Wavelet crawl: learned dilation mixing K={K} per level")

        if any_stab:
            active = [
                name for name, on in [
                    ("spectral_norm", stab_spectral_norm),
                    ("ff_scaling", stab_ff_scaling),
                    ("embed_scaling", stab_embed_scaling),
                    ("proj_out_scaling", stab_proj_out_scaling),
                    ("mixer_eps_scaling", stab_mixer_eps_scaling),
                    ("lifting_level_scaling", stab_lifting_level_scaling),
                ] if on
            ]
            print(f"[StableParam] Active: {active}")

        Cp = next_pow2(C) if _mt in ("fwht", "learned_butterfly") else C
        if skip_proj_out and Cp == C:
            saved = config['layers'] * (Cp * C + C)
            print(f"[proj_out] Skipped (C={C} == Cp={Cp}): saves {saved/1e6:.2f}M params")

        if disable_residual:
            print(f"[Residual] DISABLED (no-residual ablation: x <- f(x), no cross-layer carry)")
        elif learned_residual:
            print(f"[Residual] Learned alpha (init=1.0, per-block spectral+MLP)")

        self.per_layer_embedding = config.get("per_layer_embedding", False)
        self.loop_iterations = config.get("loop_iterations", 1)

        # BBCE (Bisected Block Context Extension): preprocessor that bisects
        # the long-context input into mean-pooled compressed slots + raw
        # uncompressed tokens, returning a (B, block_size, C) embedding for
        # the standard wavelet pipeline. See tools/bbce.py.
        self.bbce_enabled = config.get("bbce_enabled", False)
        if self.bbce_enabled:
            from tools.bbce import build_bbce_preprocessor
            self._bbce_preprocessor = build_bbce_preprocessor(config)
            self.block_size = int(config["block_size"])
            print(
                f"[BBCE] Enabled. block_size={self.block_size}, "
                f"block_size_compressed={config['block_size_compressed']}, "
                f"num_slots={self._bbce_preprocessor.num_slots}, "
                f"g={self._bbce_preprocessor.g}, "
                f"dropped={self._bbce_preprocessor.num_dropped} boundary tokens"
            )

        # Feedback mechanisms
        self.looped_blocks = config.get("looped_blocks", False)
        self.looped_blocks_count = config.get("looped_blocks_count", 8)

        # Stochastic depth
        self.stochastic_depth_rate = config.get("stochastic_depth_rate", 0.0)
        L = config['layers']
        if self.stochastic_depth_rate > 0:
            self._drop_probs = [l / L * self.stochastic_depth_rate for l in range(L)]
            print(f"[StochasticDepth] rate={self.stochastic_depth_rate}, "
                  f"drop_probs=[{self._drop_probs[0]:.3f}..{self._drop_probs[-1]:.3f}]")
        else:
            self._drop_probs = [0.0] * L

        # Build layers (or single shared block for looped_blocks)
        effective_layer_count = (
            self.looped_blocks_count if self.looped_blocks else L
        )
        self.effective_layer_count = effective_layer_count
        if self.looped_blocks:
            print(f"[Looped] Single shared WaveletLMBlock applied {effective_layer_count} times")
        layer_build_count = 1 if self.looped_blocks else L
        _block_kwargs = dict(
                levels=config['levels'],
                low_rank=config.get('low_rank', 0),
                mlp_expansion=config.get('mlp_expansion', 10),
                mlp_layers=config.get('mlp_layers', 2),
                dropout_projection=config.get('dropout_projection', 0.0),
                dropout_mixer=config.get('dropout_mixer', 0.0),
                dropout_mlp=config.get('dropout_mlp', 0.0),
                device=device,
                decompose_bypass=config.get("decompose_bypass", True),
                decompose_bypass_ema=config.get("decompose_bypass_ema", False),
                decompose_bypass_ssm=config.get("decompose_bypass_ssm", False),
                decompose_bypass_ssm_poles=config.get("decompose_bypass_ssm_poles", 4),
                decompose_bypass_ssm_cross_window=config.get("decompose_bypass_ssm_cross_window", False),
                wavelet_mode=wavelet_mode,
                lifting_hidden_mult=lifting_hidden_mult,
                lifting_init=lifting_init,
                lifting_dropout=lifting_dropout,
                lifting_linear_only=lifting_linear_only,
                skip_proj_out=skip_proj_out,
                learned_residual=learned_residual,
                disable_residual=disable_residual,
                shared_lifting_module=shared_lifting,
                shared_lifting_reconstruct=shared_lifting_reconstruct,
                complex_mixer_activation=config.get("complex_mixer_activation", "split"),
                complex_gate_activation=config.get("complex_gate_activation", "softplus"),
                complex_mixer=config.get("complex_mixer", False),
                untied_reconstruction=config.get("untied_reconstruction", False),
                multi_basis_lifting=config.get("multi_basis_lifting", False),
                multi_basis_inits=config.get("multi_basis_inits", None),
                cross_scale_gating=config.get("cross_scale_gating", False),
                per_scale_mixer_widths=config.get("per_scale_mixer_widths", None),
                num_layers=L,
                stab_spectral_norm=stab_spectral_norm,
                stab_ff_scaling=stab_ff_scaling,
                stab_proj_out_scaling=stab_proj_out_scaling,
                stab_mixer_eps_scaling=stab_mixer_eps_scaling,
                stab_lifting_level_scaling=stab_lifting_level_scaling,
                wavelet_crawl=config.get("wavelet_crawl", False),
                wavelet_crawl_k=config.get("wavelet_crawl_k", 3),
                use_mixer_gate=config.get("use_mixer_gate", True),
                mixer_gate_activation=config.get("mixer_gate_activation", "silu"),
                pkm_enabled=config.get("pkm_enabled", False),
                pkm_num_keys=config.get("pkm_num_keys", 529),
                pkm_top_k=config.get("pkm_top_k", 32),
                pkm_heads=config.get("pkm_heads", 1),
                fwpkm_enabled=config.get("fwpkm_enabled", False),
                fwpkm_chunk_size=config.get("fwpkm_chunk_size", 64),
                fwpkm_num_keys=config.get("fwpkm_num_keys", 529),
                fwpkm_top_k=config.get("fwpkm_top_k", 32),
                fwpkm_lookahead=config.get("fwpkm_lookahead", 1),
                fwpkm_lr=config.get("fwpkm_lr", 1.0),
                fwpkm_weight_decay=config.get("fwpkm_weight_decay", 0.0),
                fwpkm_addr_loss_weight=config.get("fwpkm_addr_loss_weight", 1.0),
                fwpkm_second_order=config.get("fwpkm_second_order", True),
                fwpkm_persist_state=config.get("fwpkm_persist_state", False),
                fwpkm_compress_value=config.get("fwpkm_compress_value", "zero_mean"),
                fwpkm_grad_clip=config.get("fwpkm_grad_clip", False),
                fwpkm_idw_eps=config.get("fwpkm_idw_eps", 1e-3),
                fwpkm_layers=config.get("fwpkm_layers", [2, 6]),
                fwpkm_heads=config.get("fwpkm_heads", 1),
                mixer_depth=config.get("mixer_depth", 1),
                mixer_depth_stabilizers=config.get("mixer_depth_stabilizers", False),
                mixer_depth_residuals=config.get("mixer_depth_residuals", False),
                mixer_recurrence_steps=config.get("mixer_recurrence_steps", 1),
                mixer_recurrence_inference_steps=config.get(
                    "mixer_recurrence_inference_steps", 0
                ),
                mixer_recurrence_distinct_mixer_count=config.get(
                    "mixer_recurrence_distinct_mixer_count", 1
                ),
                mixer_recurrence_residuals=config.get(
                    "mixer_recurrence_residuals", True
                ),
                mixer_recurrence_cache_gate=config.get(
                    "mixer_recurrence_cache_gate", False
                ),
                mixer_recurrence_dense=config.get(
                    "mixer_recurrence_dense", False
                ),
                mixer_recurrence_dense_normalize=config.get(
                    "mixer_recurrence_dense_normalize", False
                ),
                per_layer_embedding=config.get("per_layer_embedding", False),
                fht_input_cap_enabled=config.get("fht_input_cap_enabled", False),
                fht_input_cap_value=config.get("fht_input_cap_value", 1000.0),
                fht_thue_morse_signflips=config.get("fht_thue_morse_signflips", False),
                fht_thue_morse_increment=config.get("fht_thue_morse_increment", 21),
                mixer_transform=config.get("mixer_transform", "fwht"),
                coefficient_shrinkage=config.get("coefficient_shrinkage", "off"),
                mixer_mom_enabled=config.get("mixer_mom_enabled", False),
                mixer_mom_experts=config.get("mixer_mom_experts", 4),
                mixer_mom_topk=config.get("mixer_mom_topk", 2),
                associative_bypass_enabled=config.get("associative_bypass_enabled", False),
                associative_bypass_dim=config.get("associative_bypass_dim", 64),
                associative_bypass_cross_layer=config.get("associative_bypass_cross_layer", False),
                associative_bypass_per_scale=config.get("associative_bypass_per_scale", False),
                associative_bypass_feature_map=config.get("associative_bypass_feature_map", "elu1"),
                lifting_diaglowrank=config.get("lifting_diaglowrank", False),
                lifting_level_sharing=config.get("lifting_level_sharing", False),
                mlp_offdiag_structure=config.get("mlp_offdiag_structure", "none"),
                mlp_block_size=config.get("mlp_block_size", 64),
                mlp_band_width=config.get("mlp_band_width", 64),
                mlp_pq_density=config.get("mlp_pq_density", 0.1),
                mlp_pq_mode=config.get("mlp_pq_mode", "structural"),
                lifting_offdiag_structure=lifting_offdiag_structure,
                lifting_block_size=lifting_block_size,
                lifting_band_width=lifting_band_width,
                lifting_monarch_blocks=lifting_monarch_blocks,
                lifting_offdiag_density=lifting_offdiag_density,
                lifting_offdiag_mask_seed=lifting_offdiag_mask_seed,
                lifting_reference_weights=lifting_reference_weights,
                wavelet_decomp_norm=config.get("wavelet_decomp_norm", False),
                wavelet_recon_norm=config.get("wavelet_recon_norm", False),
        )

        def _make_block(layer_idx=0):
            return WaveletLMBlock(C, layer_idx=layer_idx, **_block_kwargs)

        # Block-level Mixture of Experts (plans/mixture_of_mixers.md, block-MoE
        # section). Each expert is a full independent WaveletLMBlock, so experts
        # need their OWN wavelets -> shared_lifting_weights must be off.
        self.block_moe_enabled = config.get("block_moe_enabled", False)
        self.block_moe_aux_weight = (
            float(config.get("block_moe_aux_weight", 0.01))
            if self.block_moe_enabled else 0.0)
        if self.block_moe_enabled:
            if self.shared_lifting_weights:
                raise ValueError(
                    "block_moe requires shared_lifting_weights=false "
                    "(each expert owns its wavelets)")
            if self.looped_blocks:
                raise ValueError("block_moe is incompatible with looped_blocks")
            if config.get("mixer_mom_enabled", False):
                raise ValueError("block_moe and mixer_mom are mutually exclusive")
            # SELECTIVE DEPTH, same idea as fwpkm_layers. Block-MoE replicates the WHOLE
            # block per expert and runs every expert (dense compute by design), so putting
            # it in all layers multiplies cost by E across the entire stack: MOEA at E=4
            # measured 4.36 s/it against SEQ0's 0.284, i.e. 15x and ~59h for 5 epochs.
            # Restricting it to a few layers cuts that almost linearly, and mixing MoE and
            # plain blocks is already supported (the forward dispatches per layer via
            # isinstance at model.py:4140). None/[] keeps the old every-layer behaviour.
            _moe_layers = config.get("block_moe_layers", None)
            _moe_set = set(_moe_layers) if _moe_layers else set(range(layer_build_count))
            self.layers = nn.ModuleList([
                (WaveletLMBlockMoE(
                    C, _make_block,
                    num_experts=config.get("block_moe_experts", 4),
                    top_k=config.get("block_moe_topk", 2),
                    device=device,
                    gradient_checkpointing=config.get("gradient_checkpointing", False),
                    scale_ladder=config.get("block_moe_scale_ladder", False),
                ) if i in _moe_set else _make_block(layer_idx=i))
                for i in range(layer_build_count)
            ])
        else:
            self.layers = nn.ModuleList([
                _make_block(layer_idx=i) for i in range(layer_build_count)
            ])

        # Study 2b: coefficient L1 sparsity weight (0 = off). The dial is OURS — an
        # explicit loss term, not an emergent tug-of-war with weight decay (Finding 12:
        # lam_raw drifted uniformly under wd, measuring optimizer drift, not learning).
        self.coefficient_l1_weight = float(config.get("coefficient_l1_weight", 0.0))
        if self.coefficient_l1_weight > 0:
            for _blk in self.layers:
                _blk.coefficient_l1_enabled = True

        # Cross-layer dense skips (design #1): each layer reads a learned
        # lower-triangular combination of all prior layer outputs (plus the input
        # embedding x0), init-to-identity so it reproduces the plain
        # accumulative-sequential residual stream at step 0 and learns away from it
        # only if it helps. Lifted from the mixer-step `recur_dense_A` to the layer
        # axis. Stacked mode only (no looped_blocks); meaningful at L>=3.
        self.cross_layer_dense_skips = config.get("cross_layer_dense_skips", False)
        self.cross_layer_dense_normalize = config.get("cross_layer_dense_normalize", False)
        self.layer_dense_A = None
        if self.cross_layer_dense_skips:
            if self.looped_blocks:
                raise ValueError(
                    "cross_layer_dense_skips requires stacked layers (looped_blocks must be off)")
            if self.stochastic_depth_rate > 0:
                raise ValueError(
                    "cross_layer_dense_skips is incompatible with stochastic_depth_rate>0 "
                    "(dropped layers break the per-layer state indexing)")
            if effective_layer_count >= 2:
                # states at layer t are [x0, out0, ..., out_{t-1}] (len t+1), so layer
                # t reads row A[t, :t+1]. Identity init (diagonal=1) => layer t reads
                # out_{t-1} == the plain stream. Lower triangle holds the skip weights.
                self.layer_dense_A = nn.Parameter(
                    torch.eye(effective_layer_count, device=device))
                print(f"[CrossLayerSkip] dense layer-axis skips ON "
                      f"(L={effective_layer_count}, normalize={self.cross_layer_dense_normalize})")

        # Final LN and LM head
        self.final_ln = nn.LayerNorm(C)
        self.lm_head = nn.Linear(C, vocab_size, bias=False)

        # Weight tying
        from tools.sparse_pq_embedding import SparsePQEmbedding, MaskedTiedLinear
        from tools.encoder_decoder_embedding import (
            EncoderDecoderEmbedding, EncoderDecoderTiedLMHead, EncoderDecoderUntiedLMHead,
        )
        if config.get("tie_embedding_to_lm_head", False):
            if isinstance(self.token_embedding, EncoderDecoderEmbedding):
                # Tied: hidden -> encoder -> input_embedding.weight^T -> logits.
                self.lm_head = EncoderDecoderTiedLMHead(self.token_embedding)
                print(f"[LM Head] Tied to EncoderDecoderEmbedding via EncoderDecoderTiedLMHead (V projection shares input embedding)")
            elif isinstance(self.token_embedding, SparsePQEmbedding):
                # Replace lm_head with a MaskedTiedLinear that shares the
                # embedding's parameter AND applies its mask in forward.
                # Required because torch.compile cannot rely on parameter
                # gradient hooks to keep non-mask positions at zero, so we
                # enforce the mask at every forward use site instead.
                self.lm_head = MaskedTiedLinear(self.token_embedding, bias=False)
                print(f"[LM Head] Tied to SparsePQEmbedding via MaskedTiedLinear (mask applied in forward)")
            else:
                self.lm_head.weight = self.token_embedding.weight
                print(f"[LM Head] Tied to token embedding")
        else:
            if isinstance(self.token_embedding, EncoderDecoderEmbedding):
                # Untied: hidden -> encoder (shared with ed_embedding) ->
                # output_embedding.weight^T -> logits. The encoder bridges
                # C -> C_emb on the output path; output_embedding is a
                # separate (untied) V × C_emb matrix.
                self.lm_head = EncoderDecoderUntiedLMHead(self.token_embedding)
                print(f"[LM Head] Untied EncoderDecoderUntiedLMHead (encoder shared, separate V × C_emb output_embedding)")
            # else: standard nn.Linear(C, V) lm_head from earlier in __init__ remains

        # Cross-window decompose bypass
        self.decompose_bypass_cross_window = config.get("decompose_bypass_cross_window", True)
        self._persistent_semantic_state = None
        self._persistent_token_count = 0
        # Truncated BPTT across windows: when _semantic_keep_graph is True, the
        # carried cross-window state is NOT detached, so gradient flows back
        # through prior windows. The training loop sets this within a BPTT span
        # (sequential mode only) and detaches at the span boundary. Default
        # False = identical to before (detach every window).
        self.decompose_bypass_bptt = config.get("decompose_bypass_bptt", False)
        self._semantic_keep_graph = False

    def reset_semantic_state(self):
        """Reset cross-window semantic state (call at start of new document/sequence)."""
        self._persistent_semantic_state = None
        self._persistent_token_count = 0
        # Also clear any block-local cross-window SSM pole-state carry.
        for layer in self.layers:
            if getattr(layer, '_ssm_carry', None) is not None:
                layer._ssm_carry = None

    def reset_fast_weights(self):
        """Reset FwPKM deltas across all layers."""
        for layer in self.layers:
            if hasattr(layer, 'fwpkm') and layer.fwpkm_enabled:
                layer.fwpkm.reset_fast_weights()

    def _forward_embed(self, idx):
        """Embedding lookup + dropout. Used by MultiNodeWaveletLM lockstep forward."""
        emb = self.token_embedding(idx)
        if self.stab_embed_scaling:
            emb = emb * self._embed_scale
        return self.dropout_emb(emb)

    def _forward_head(self, x, targets=None):
        """Final LN, LM head, and loss. Used by MultiNodeWaveletLM lockstep forward."""
        x = self.final_ln(x)
        x = self.dropout_lm(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1).long())
        return logits, loss

    def forward(self, idx, targets=None):
        B, T_in = idx.shape

        # BBCE: chunked-embed + bisect + mean-pool → (B, block_size, C).
        # Memory-bounded by tools/bbce.py:BBCEPreprocessor's chunking. After
        # this branch, T is always self.block_size (the "supervised window").
        if self.bbce_enabled:
            tok_emb = self._bbce_preprocessor(idx, self.token_embedding)
            T = self.block_size
        else:
            tok_emb = self.token_embedding(idx)  # [B, T_in, C]
            T = T_in

        if self.stab_embed_scaling:
            tok_emb = tok_emb * self._embed_scale
        x = self.dropout_emb(tok_emb)
        ple = tok_emb if self.per_layer_embedding else None

        # Initialize from persistent state if cross-window bypass is enabled
        if self.decompose_bypass_cross_window and self._persistent_semantic_state is not None:
            current_state = self._persistent_semantic_state.unsqueeze(1).expand(-1, T, -1)
        else:
            current_state = None

        all_logits = [] if self.loop_iterations > 1 and targets is not None else None

        # Effective number of block applications per pass (looped vs stacked)
        eff_count = self.effective_layer_count
        get_layer = (lambda i: self.layers[0]) if self.looped_blocks else (lambda i: self.layers[i])

        use_dense_skips = self.layer_dense_A is not None

        for loop in range(self.loop_iterations):
            # Running list of prior layer outputs for cross-layer dense skips:
            # skip_states[0] = x0 (embedding), then each layer's output appended.
            skip_states = [x] if use_dense_skips else None
            assoc_prev = None   # cross-layer AMB memory: previous block's raw AMB output
            for layer_idx in range(eff_count):
                layer = get_layer(layer_idx)

                # Stochastic depth (only meaningful in stacked mode)
                if (not self.looped_blocks and self.training
                        and self.stochastic_depth_rate > 0):
                    if random.random() < self._drop_probs[layer_idx]:
                        continue

                # Cross-layer dense skips: this layer's input is a learned
                # lower-triangular combination of all prior outputs. Identity init
                # => layer_in == the previous layer's output (the plain stream).
                if use_dense_skips:
                    row = self.layer_dense_A[layer_idx, :len(skip_states)]
                    if self.cross_layer_dense_normalize:
                        row = torch.softmax(row.float(), dim=0)
                    row = row.to(skip_states[0].dtype)
                    layer_in = skip_states[0] * row[0]
                    for k in range(1, len(skip_states)):
                        layer_in = layer_in + skip_states[k] * row[k]
                else:
                    layer_in = x

                # Block-MoE layers self-checkpoint their experts (so the router
                # and its load-balance aux stay grad-connected); the outer
                # checkpoint here would detach that aux, so skip it for them.
                is_moe_layer = isinstance(layer, WaveletLMBlockMoE)
                if self.gradient_checkpointing and self.training and not is_moe_layer:
                    def layer_wrapper(lx, _layer=layer, _state=current_state, _ple=ple):
                        return _layer(lx, _state, token_embeddings=_ple)
                    x, current_state = checkpoint(layer_wrapper, layer_in, use_reentrant=False)
                else:
                    _ret = layer(layer_in, current_state, token_embeddings=ple, assoc_prev=assoc_prev)
                    x, current_state = _ret[0], _ret[1]
                    if len(_ret) > 2:          # block emitted its AMB output for the next layer
                        assoc_prev = _ret[2]

                if use_dense_skips:
                    skip_states.append(x)

            # Produce logits at each loop iteration for multi-iteration loss
            if all_logits is not None:
                x_ln = self.final_ln(x)
                logits_t = self.lm_head(self.dropout_lm(x_ln))
                all_logits.append(logits_t)

        # Update persistent state for next window. Detach by default so the
        # graph doesn't span windows; under truncated BPTT (_semantic_keep_graph
        # set by the training loop within a span), retain the graph so gradient
        # flows back through prior windows, and detach only at the span boundary.
        if self.decompose_bypass_cross_window and current_state is not None:
            carried = current_state[:, -1, :]
            if not (self.decompose_bypass_bptt and self._semantic_keep_graph):
                carried = carried.detach()
            self._persistent_semantic_state = carried
            self._persistent_token_count += T

        # Final logits (always from last iteration)
        x = self.final_ln(x)
        x = self.dropout_lm(x)
        logits = self.lm_head(x)

        # BBCE: only the last block_size/2 positions are loss-bearing (the
        # uncompressed half). Slice both logits and all_logits (if any)
        # before cross-entropy. The data loader already returns targets of
        # shape (B, block_size/2), so no slicing on targets.
        if self.bbce_enabled:
            num_uncompressed = self.block_size // 2
            logits_for_loss = logits[:, -num_uncompressed:, :]
            all_logits_for_loss = (
                [lg[:, -num_uncompressed:, :] for lg in all_logits]
                if all_logits is not None
                else None
            )
        else:
            logits_for_loss = logits
            all_logits_for_loss = all_logits

        loss = None
        if targets is not None:
            if self.loop_iterations == 1:
                loss = F.cross_entropy(
                    logits_for_loss.reshape(-1, logits_for_loss.size(-1)),
                    targets.view(-1).long(),
                )
            else:
                # Average loss across all iterations (uniform weighting)
                total_loss = sum(
                    F.cross_entropy(lg.reshape(-1, lg.size(-1)), targets.view(-1).long())
                    for lg in all_logits_for_loss
                )
                loss = total_loss / self.loop_iterations

            # MoM auxiliary loss: expert-usage entropy penalty summed over
            # layers (0 when MoM disabled — _mom_aux stays None).
            if getattr(self, 'mixer_mom_aux_weight', 0):
                _aux = [l._mom_aux for l in self.layers
                        if getattr(l, '_mom_aux', None) is not None]
                if _aux:
                    loss = loss + self.mixer_mom_aux_weight * sum(_aux)

            # Study 2b: coefficient L1 sparsity penalty (0 when disabled). Mean over
            # layers so the weight means the same thing at any depth.
            if getattr(self, 'coefficient_l1_weight', 0):
                _l1 = [l._l1_aux for l in self.layers
                       if getattr(l, '_l1_aux', None) is not None]
                if _l1:
                    loss = loss + self.coefficient_l1_weight * (sum(_l1) / len(_l1))

            # FwPKM's addressing loss is a LOCAL objective applied to the fast weights
            # inside the module (reference fwpkm.py:233-264, applied at :300-305), NOT a term
            # on the global LM loss. The earlier global usage-entropy aux was our own
            # invention and is removed: keeping both would double-count the same objective.
            # Block-MoE auxiliary loss: Switch-style load-balance penalty summed
            # over layers (0 when block-MoE disabled — _moe_aux stays None).
            if getattr(self, 'block_moe_aux_weight', 0):
                _aux = [l._moe_aux for l in self.layers
                        if getattr(l, '_moe_aux', None) is not None]
                if _aux:
                    loss = loss + self.block_moe_aux_weight * sum(_aux)

        return logits, loss

    def supports_streaming(self) -> bool:
        """True if this WaveletLM supports bit-exact O(1) ring-buffer streaming decode."""
        if self.bbce_enabled or self.loop_iterations != 1 or self.cross_layer_dense_skips:
            return False
        for layer in self.layers:
            if not isinstance(layer, WaveletLMBlock) or not layer.supports_streaming():
                return False
        return True

    def prefill_stream(self, idx: torch.Tensor):
        """Vectorized prefill over prompt idx [B, T] returning (last_logits [B, 1, V], cache).
        The returned cache supports O(1)-per-token bit-exact decoding via forward_step()."""
        tok_emb = self.token_embedding(idx)
        if self.stab_embed_scaling:
            tok_emb = tok_emb * self._embed_scale
        x = self.dropout_emb(tok_emb)
        ple = tok_emb if self.per_layer_embedding else None

        current_state = None
        eff_count = self.effective_layer_count
        get_layer = (lambda i: self.layers[0]) if self.looped_blocks else (lambda i: self.layers[i])

        layer_caches = []
        for layer_idx in range(eff_count):
            layer = get_layer(layer_idx)
            x, current_state, blk_cache = layer.forward_prefill_stream(
                x, prev_state=current_state, token_embeddings=ple
            )
            layer_caches.append(blk_cache)

        x_last = self.final_ln(x[:, -1:, :])
        x_last = self.dropout_lm(x_last)
        logits = self.lm_head(x_last)
        return logits, {'layers': layer_caches, 'tokens_seen': idx.size(1)}

    def forward_step(self, next_idx: torch.Tensor, cache: dict):
        """O(1)-per-token streaming decode step for next_idx [B, 1].
        Mutates cache in-place and returns logits [B, 1, V]."""
        tok_emb = self.token_embedding(next_idx)
        if self.stab_embed_scaling:
            tok_emb = tok_emb * self._embed_scale
        x = self.dropout_emb(tok_emb)
        ple = tok_emb if self.per_layer_embedding else None

        current_state = None
        eff_count = self.effective_layer_count
        get_layer = (lambda i: self.layers[0]) if self.looped_blocks else (lambda i: self.layers[i])

        layer_caches = cache['layers']
        for layer_idx in range(eff_count):
            layer = get_layer(layer_idx)
            x, current_state = layer.forward_step(
                x, layer_caches[layer_idx], prev_state=current_state, token_embeddings=ple
            )

        cache['tokens_seen'] += next_idx.size(1)
        x = self.final_ln(x)
        x = self.dropout_lm(x)
        return self.lm_head(x)


# ==============================================================================
# 9. MULTINODAL — Cross-Cell Gate & Multi-Node WaveletLM
# ==============================================================================

class CrossCellGate(nn.Module):
    """Multiplicative cross-cell gate for multinodal WaveletLM.

    Each cell's hidden state is multiplied by (1 + delta), where
    delta = tanh(proj(mean_of_other_cells)). Zero-initialized so the gate
    starts as identity.
    """

    def __init__(self, num_cells, C, device=None, dtype=None):
        super().__init__()
        self.num_cells = num_cells
        self.proj = nn.Linear(C, C, bias=False, device=device, dtype=dtype)
        nn.init.zeros_(self.proj.weight)

    def forward(self, hiddens):
        sum_all = torch.stack(hiddens).sum(dim=0)
        result = []
        for h in hiddens:
            mean_others = (sum_all - h) / (self.num_cells - 1)
            delta = torch.tanh(self.proj(mean_others))
            result.append(h * (1.0 + delta))
        return result


class MultiNodeWaveletLM(nn.Module):
    """Multinodal WaveletLM: multiple independent cells with feature-bagged embeddings.

    Each cell is a complete WaveletLM instance operating on a different subset of
    the embedding dimensions. Logits are averaged (product of experts) for prediction.

    With learned embeddings, feature bagging simply zeros (sets to eps) random
    dimensions of the learned embedding per cell.
    """

    def __init__(self, vocab_size, config, device=None):
        super().__init__()
        self.num_cells = config.get('multinodal_num_cells', 2)
        self.cell_dim = config.get('multinodal_cell_dim', 512)
        self.combination = config.get('multinodal_combination', 'average')
        seeds = config.get('multinodal_seeds', [42, 137])

        if len(seeds) < self.num_cells:
            raise ValueError(
                f"multinodal_seeds has {len(seeds)} entries but "
                f"multinodal_num_cells={self.num_cells}")

        # Feature bagging config
        bagged_eps = config.get('multinodal_bagged_eps', 1e-6)
        features_per_cell = config.get('multinodal_features_per_cell', -1)
        if features_per_cell < 0:
            features_per_cell = self.cell_dim

        # Build cell configs
        cell_config = dict(config)
        cell_config['C'] = self.cell_dim

        # Create cells
        self.cells = nn.ModuleList()
        for i in range(self.num_cells):
            set_seed(seeds[i])
            cell = WaveletLM(
                vocab_size=vocab_size,
                config=cell_config,
                device=device,
            )

            # Feature bagging: zero out random embedding dims
            if features_per_cell < self.cell_dim:
                n_to_zero = self.cell_dim - features_per_cell
                rng = random.Random(seeds[i])
                all_dims = list(range(self.cell_dim))
                rng.shuffle(all_dims)
                dims_to_zero = set(all_dims[:n_to_zero])
                with torch.no_grad():
                    for d in dims_to_zero:
                        cell.token_embedding.weight[:, d] = bagged_eps
                print(f"[Multinodal] Cell {i} (seed={seeds[i]}): "
                      f"{features_per_cell}/{self.cell_dim} active dims, "
                      f"{n_to_zero} bagged (eps={bagged_eps})")

            self.cells.append(cell)

        # Gradient scaling: 1/sqrt(N) normalizes gradient variance across cells,
        # preventing fp16 overflow during warmup that caused persistent NaN instability.
        self.grad_scale = 1.0 / math.sqrt(self.num_cells)

        # Mirror attributes for training loop compatibility
        self.lm_head = self.cells[0].lm_head

        # Cross-cell gating
        self.cross_cell_gating = config.get('multinodal_cross_cell_gating', False)
        self.cross_cell_gate_interval = config.get('multinodal_cross_cell_gate_interval', 1)
        if self.cross_cell_gating:
            num_layers = config.get('layers', 20)
            num_gates = (num_layers + self.cross_cell_gate_interval - 1) // self.cross_cell_gate_interval
            _p = next(self.cells[0].parameters())
            self.cross_cell_gates = nn.ModuleList([
                CrossCellGate(self.num_cells, self.cell_dim, device=_p.device, dtype=_p.dtype)
                for _ in range(num_gates)
            ])
            print(f"[Multinodal] Cross-cell gating: {num_gates} gates, "
                  f"interval={self.cross_cell_gate_interval}")

    def reset_semantic_state(self):
        for cell in self.cells:
            cell.reset_semantic_state()

    def forward(self, idx, targets=None):
        if self.cross_cell_gating:
            # Lockstep forward: run all cells block-by-block
            xs = [cell._forward_embed(idx) for cell in self.cells]
            current_states = [None] * self.num_cells
            num_layers = len(self.cells[0].layers)
            gate_idx = 0
            for layer_idx in range(num_layers):
                for ci, cell in enumerate(self.cells):
                    if cell.training and cell.stochastic_depth_rate > 0:
                        if random.random() < cell._drop_probs[layer_idx]:
                            continue
                    layer = cell.layers[layer_idx]
                    state = current_states[ci]
                    if cell.gradient_checkpointing and cell.training:
                        def _wrapper(lx, _layer=layer, _state=state):
                            return _layer(lx, _state)
                        xs[ci], current_states[ci] = checkpoint(
                            _wrapper, xs[ci], use_reentrant=False)
                    else:
                        xs[ci], current_states[ci] = layer(xs[ci], state)
                if (layer_idx + 1) % self.cross_cell_gate_interval == 0:
                    if gate_idx < len(self.cross_cell_gates):
                        xs = self.cross_cell_gates[gate_idx](xs)
                        gate_idx += 1

            all_logits_losses = [cell._forward_head(x, targets)
                                 for cell, x in zip(self.cells, xs)]
            all_logits = [l for l, _ in all_logits_losses]
        else:
            # Sequential forward (no cross-cell gating)
            all_logits = []
            for cell in self.cells:
                logits, _ = cell(idx, targets)
                all_logits.append(logits)

        stacked = torch.stack(all_logits)
        combined = stacked.mean(dim=0) if self.combination == 'average' else stacked.sum(dim=0)

        combined_loss = None
        if targets is not None:
            combined_loss = F.cross_entropy(
                combined.view(-1, combined.size(-1)), targets.view(-1).long())
            combined_loss = combined_loss * self.grad_scale

        return combined, combined_loss


# ==============================================================================
# 10. UTILITIES — Logging & Parameter Breakdown
# ==============================================================================

class Logger:
    """Simple file + console logger."""

    def __init__(self, log_dir, filename="log.txt", append=False):
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(log_dir, filename)
        mode = 'a' if append else 'w'
        self.file = open(self.log_path, mode, encoding='utf-8')

    def log(self, msg):
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {msg}"
        print(line)
        self.file.write(line + '\n')
        self.file.flush()

    def close(self):
        self.file.close()


# ==============================================================================
# TOKENIZER WRAPPERS
# ==============================================================================
# Auto-selection by dataset: WikiText uses GPT-2 BPE (tiktoken) to match prior
# practice; PG-19 uses a 32K SentencePiece BPE trained on PG-19's train split,
# matching the tokenizer family used by Compressive Transformer / Transformer-XL
# in their PG-19 numbers. Override via config["tokenizer"] = "<name>".

DATASET_TOKENIZER = {
    "wikitext-103": "gpt2",
    "wikitext-2": "gpt2",
    "pg19": "sentencepiece-pg19-32k",
    "pile": "gpt2",
}
DEFAULT_TOKENIZER = "gpt2"
SP_PG19_MODEL_PATH = os.path.join(".cache", "pg19_sp32k.model")


class GPT2Tokenizer:
    name = "gpt2"

    def __init__(self):
        import tiktoken
        self._enc = tiktoken.get_encoding("gpt2")
        self.vocab_size = self._enc.n_vocab

    def encode(self, text, allow_special=False):
        if allow_special:
            # Control path: special-token strings encode to their token ids
            # (plain encode() would raise — tiktoken disallows specials by default).
            return self._enc.encode(text, allowed_special="all")
        # Data path: special-token text occurring IN the data encodes as plain
        # text instead of raising (e.g. a literal "<|endoftext|>" inside a Pile
        # code/web document). Identical output to the previous allowed_special=set()
        # for text containing no special strings — i.e. all existing caches.
        return self._enc.encode(text, disallowed_special=())

    def decode(self, ids):
        return self._enc.decode(ids)

    def display_name(self):
        return f"GPT-2 BPE (tiktoken), {self.vocab_size:,} vocab"


class SentencePieceTokenizer:
    name = "sentencepiece-pg19-32k"
    model_path = SP_PG19_MODEL_PATH

    def __init__(self):
        import sentencepiece as spm
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"SentencePiece model not found at {self.model_path}. "
                "Train it via train.py on the PG-19 train split (the first PG-19 "
                "run will train it automatically) or place a pre-trained .model file there."
            )
        self._sp = spm.SentencePieceProcessor()
        self._sp.load(self.model_path)
        self.vocab_size = self._sp.get_piece_size()

    def encode(self, text, allow_special=False):
        return self._sp.encode(text, out_type=int)

    def decode(self, ids):
        return self._sp.decode(ids)

    def display_name(self):
        return f"SentencePiece BPE (PG-19, 32K), {self.vocab_size:,} vocab"


def resolve_tokenizer_name(config):
    """Resolve the tokenizer name from config, applying dataset auto-selection."""
    name = config.get("tokenizer", "auto")
    if name == "auto":
        dataset_name = config.get("dataset", "wikitext-103")
        name = DATASET_TOKENIZER.get(dataset_name, DEFAULT_TOKENIZER)
    return name


def get_tokenizer(config):
    """Construct the tokenizer wrapper for the active config."""
    name = resolve_tokenizer_name(config)
    if name == "gpt2":
        return GPT2Tokenizer()
    if name == "sentencepiece-pg19-32k":
        return SentencePieceTokenizer()
    raise ValueError(
        f"Unknown tokenizer: {name!r}. Known: 'gpt2', 'sentencepiece-pg19-32k', 'auto'."
    )


def parameter_breakdown(model, config, logger=None):
    """Print parameter breakdown for WaveletLM or MultiNodeWaveletLM.

    If a Logger is provided, routes output through logger.log so the breakdown
    also lands in log.txt (in addition to stdout). If logger is None, falls
    back to print() — preserves backward compatibility.
    """
    out = (lambda s: logger.log(s)) if logger is not None else print

    # Use effective_param_count so StructuredLinear masks are counted as their
    # nonzero entries (not full numel) and MonarchLinear factors are counted
    # Counts use sum(p.numel()) -- the dense / true storage count. Mask-based
    # structural priors (T-lower / BAND / BD / Monarch / PQ) zero out specific
    # weight positions but do NOT shrink the underlying tensor: the .pt file,
    # Adagrad accumulator, gradient buffer, and forward/backward FLOPs all
    # operate on the full dense shape. Reporting the dense count keeps the
    # breakdown honest about what the model actually weighs and costs to ship.
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    W = 22  # alignment width for values

    out(f"\n{'='*60}")
    out(f"PARAMETER BREAKDOWN")
    out(f"{'='*60}")
    out(f"Total parameters:  {total:>{W},} ({total/1e6:.2f}M)")
    if trainable != total:
        out(f"Trainable parameters:{trainable:>{W},} ({trainable/1e6:.2f}M)")

    if isinstance(model, MultiNodeWaveletLM):
        for i, cell in enumerate(model.cells):
            cell_params = effective_param_count(cell)
            out(f"  Cell {i}:           {cell_params:>{W},} ({cell_params/1e6:.2f}M)")
        if model.cross_cell_gating:
            gate_params = sum(p.numel() for p in model.cross_cell_gates.parameters())
            out(f"  Cross-cell gates: {gate_params:>{W},} ({gate_params/1e6:.2f}M)")
    elif isinstance(model, WaveletLM):
        emb_params = model.token_embedding.weight.numel()
        lm_params = sum(p.numel() for p in model.lm_head.parameters())
        layer_params = sum(p.numel() for p in model.layers.parameters())
        ln_params = sum(p.numel() for p in model.final_ln.parameters())

        # When `shared_lifting_weights=True`, each layer holds a reference to
        # the same `LiftingWaveletDecompose` module, so traversing
        # `model.layers` visits the shared lifting once and rolls it into
        # `layer_params`. We also print it separately as `Wavelets`, so the
        # breakdown lines would visually double-count if we didn't subtract
        # it from `layer_params` here. Lifting / wavelet count is dense
        # storage (sum of numel) — masked entries (e.g. T-lower's 50%
        # zeros) are stored as real bytes and counted accordingly.
        lift_params = 0
        if model.shared_lifting_weights and hasattr(model.layers[0], 'lifting_wavelet'):
            lift_params = sum(p.numel() for p in model.layers[0].lifting_wavelet.parameters())
            out(f"  Wavelets:        {lift_params:>{W},} ({lift_params/1e6:.2f}M)")
            layer_params = max(0, layer_params - lift_params)

        out(f"  Token embedding: {emb_params:>{W},} ({emb_params/1e6:.2f}M)")
        out(f"  Layers (total):  {layer_params:>{W},} ({layer_params/1e6:.2f}M)")

        # Per-layer component breakdown
        block0 = model.layers[0]
        # Block-MoE: layers[0] is a WaveletLMBlockMoE wrapper, not a plain
        # block. Report the pool/router, then breakdown a representative expert
        # (so the component lines below don't crash on the missing attributes).
        if getattr(block0, 'num_experts', None) and hasattr(block0, 'experts'):
            moe_per = sum(p.numel() for p in block0.parameters())
            router_per = block0.router.weight.numel()
            out(f"  Block-MoE/layer:{moe_per:>{W-1},} ({moe_per/1e6:.2f}M) "
                f"= {block0.num_experts} experts (top-{block0.top_k}) + router {router_per:,}")
            block0 = block0.experts[0]
            out(f"  Per-expert breakdown:")
        if block0.mixer_depth > 1:
            if hasattr(block0, 'scale_mixers_by_depth'):
                mixer_per = sum(p.numel() for p in block0.scale_mixers_by_depth.parameters())
                norm_per = sum(p.numel() for p in block0.mixer_depth_norms.parameters())
                out(f"    Mixer (depth={block0.mixer_depth}):{mixer_per + norm_per:>{W-2},} ({(mixer_per + norm_per)/1e6:.2f}M)")
        elif getattr(block0, 'coefficient_shrinkage', 'off') == 'replace':
            # Shrinkage 'replace': phi (lambda/gamma/theta) IS the coefficient
            # computation — no scale_mixers allocated.
            shr_per = sum(p.numel() for p in block0.coeff_shrink.parameters())
            out(f"    Shrinkage/layer:{shr_per:>{W-1},} ({shr_per/1e6:.2f}M)")
        elif getattr(block0, 'mixer_mom_enabled', False):
            # MoM: shared expert pool + static router instead of per-scale mixers.
            mom_per = (sum(p.numel() for p in block0.mom_experts.parameters())
                       + block0.mom_router.numel())
            out(f"    MoM pool/layer:{mom_per:>{W-1},} ({mom_per/1e6:.2f}M)")
        else:
            mixer_per = sum(p.numel() for p in block0.scale_mixers.parameters())
            out(f"    Mixer/layer:   {mixer_per:>{W},} ({mixer_per/1e6:.2f}M)")
            if getattr(block0, 'coefficient_shrinkage', 'off') != 'off':
                shr_per = sum(p.numel() for p in block0.coeff_shrink.parameters())
                out(f"    Shrinkage/layer:{shr_per:>{W-1},} ({shr_per/1e6:.2f}M)")
        if getattr(block0, 'associative_bypass_enabled', False):
            assoc_tensors = [
                block0.assoc_q.weight, block0.assoc_k.weight, block0.assoc_v.weight,
                block0.assoc_out.weight, block0.assoc_beta,
                block0.assoc_ln.weight, block0.assoc_ln.bias]
            if getattr(block0, 'associative_bypass_cross_layer', False):
                assoc_tensors.append(block0.assoc_gamma)   # cross-layer per-channel gain
            if getattr(block0, 'associative_bypass_per_scale', False):
                assoc_tensors.append(block0.assoc_beta_scale)  # per-scale write gains
            if getattr(block0, 'assoc_feature_map', '') == 'softplus_s':
                assoc_tensors.append(block0.assoc_log_s)   # learnable sharpness scalar
            assoc_per = sum(p.numel() for p in assoc_tensors)
            out(f"    Assoc-bypass/l:{assoc_per:>{W-1},} ({assoc_per/1e6:.2f}M, d={block0.assoc_dim})")
        if block0.use_mlp:
            mlp_per = sum(p.numel() for p in block0.ffwd.parameters())
            out(f"    MLP/layer:     {mlp_per:>{W},} ({mlp_per/1e6:.2f}M)")
        if block0.pkm_enabled:
            pkm_per = sum(p.numel() for p in block0.pkm.parameters())
            out(f"    PKM/layer:     {pkm_per:>{W},} ({pkm_per/1e6:.2f}M)")
        if block0.fwpkm_enabled:
            fwpkm_per = sum(p.numel() for p in block0.fwpkm.parameters())
            out(f"    FwPKM/layer:   {fwpkm_per:>{W},} ({fwpkm_per/1e6:.2f}M)")

        # When the LM head is weight-tied to the token embedding, its tensor
        # is the same Parameter object as the embedding — counted once in
        # `total` (PyTorch's parameters() deduplicates shared modules) and
        # therefore zero ADDITIONAL params at the LM head line.
        lm_head_tied = (
            getattr(model.lm_head, 'weight', None) is model.token_embedding.weight
        )
        if lm_head_tied:
            out(f"  LM head (shared):{0:>{W},} additional")
        else:
            out(f"  LM head:         {lm_params:>{W},} ({lm_params/1e6:.2f}M)")
        out(f"  Final LayerNorm: {ln_params:>{W},} ({ln_params/1e6:.2f}M)")

    out(f"{'='*60}\n")
    return total, trainable


# ==============================================================================
# 11. POST-TRAINING QUANTIZATION (PTQ)
# ==============================================================================

def quantize_tensor(weight, bits, per_channel=True):
    """Symmetric quantization of a weight tensor to N-bit integer representation.

    Args:
        weight: float tensor (2D)
        bits: target bit-width (2, 4, 8, or 16). 16 = no-op.
        per_channel: if True, compute scale per output channel (dim=0)

    Returns:
        (quantized_int8, scales) where scales are float32
    """
    if bits >= 16:
        return weight, None

    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1

    if per_channel and weight.dim() >= 2:
        # Per output channel (dim=0)
        amax = weight.abs().amax(dim=list(range(1, weight.dim())), keepdim=True)
    else:
        amax = weight.abs().amax()

    amax = amax.clamp(min=1e-8)
    scale = amax / qmax

    quantized = (weight / scale).round().clamp(qmin, qmax).to(torch.int8)
    return quantized, scale.to(torch.float32)


def dequantize_tensor(quantized_int, scale, bits, dtype=torch.float16):
    """Dequantize: weight_approx = scale * quantized_int."""
    if bits >= 16:
        return quantized_int
    return (scale * quantized_int.float()).to(dtype)


class QuantizedLinear(nn.Module):
    """Drop-in replacement for nn.Linear with quantized weights."""

    def __init__(self, original, bits):
        super().__init__()
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.bits = bits

        if bits >= 16:
            self.weight = original.weight
            self._quantized = False
        else:
            q_int, scale = quantize_tensor(original.weight.data, bits, per_channel=True)
            self.register_buffer('weight_int', q_int)
            self.register_buffer('weight_scale', scale)
            self._quantized = True

        if original.bias is not None:
            self.bias = nn.Parameter(original.bias.data.clone())
        else:
            self.bias = None

    def forward(self, x):
        if self._quantized:
            w = dequantize_tensor(self.weight_int, self.weight_scale, self.bits, dtype=x.dtype)
        else:
            w = self.weight
        return F.linear(x, w, self.bias)


class QuantizedEmbedding(nn.Module):
    """Drop-in replacement for nn.Embedding with quantized weights."""

    def __init__(self, original, bits):
        super().__init__()
        self.num_embeddings = original.num_embeddings
        self.embedding_dim = original.embedding_dim
        self.bits = bits
        self.padding_idx = original.padding_idx
        self._out_dtype = original.weight.dtype

        if bits >= 16:
            self.weight = original.weight
            self._quantized = False
        else:
            q_int, scale = quantize_tensor(original.weight.data, bits, per_channel=False)
            self.register_buffer('weight_int', q_int)
            self.register_buffer('weight_scale', scale)
            self._quantized = True

    def _active_dtype(self, device_type: str):
        if torch.is_autocast_enabled(device_type):
            return torch.get_autocast_dtype(device_type)
        return self._out_dtype

    def forward(self, x):
        if self._quantized:
            w = dequantize_tensor(
                self.weight_int, self.weight_scale, self.bits,
                dtype=self._active_dtype(x.device.type),
            )
        else:
            w = self.weight
        return F.embedding(x, w, padding_idx=self.padding_idx)


class TiedQuantizedLMHead(nn.Module):
    """LM head sharing its quantized weight/scale buffers with QuantizedEmbedding."""

    def __init__(self, q_embedding: QuantizedEmbedding, bias: Optional[nn.Parameter] = None):
        super().__init__()
        self.q_embedding = q_embedding
        self.bias = nn.Parameter(bias.data.clone()) if bias is not None else None

    def forward(self, x):
        if self.q_embedding._quantized:
            w = dequantize_tensor(
                self.q_embedding.weight_int, self.q_embedding.weight_scale,
                self.q_embedding.bits, dtype=x.dtype,
            )
        else:
            w = self.q_embedding.weight
        return F.linear(x, w, self.bias)


def _get_mixer_bits(scale_idx, config):
    """Map wavelet scale index to bit-width tier."""
    if scale_idx <= 2:
        return config.get('quantize_mixer_coarse_bits', 8)
    elif scale_idx <= 5:
        return config.get('quantize_mixer_mid_bits', 4)
    else:
        return config.get('quantize_mixer_fine_bits', 2)


def _quantize_sequential(seq, bits):
    """Replace nn.Linear modules inside an nn.Sequential with QuantizedLinear."""
    for i, module in enumerate(seq):
        if isinstance(module, nn.Linear):
            seq[i] = QuantizedLinear(module, bits)


def _compute_module_mib(module):
    """Compute storage in MiB for a module's parameters and buffers."""
    total = 0
    for p in module.parameters():
        total += p.numel() * p.element_size()
    for b in module.buffers():
        total += b.numel() * b.element_size()
    return total / (1024 ** 2)


def quantize_model(model, config):
    """Apply post-training quantization to a WaveletLM or MultiNodeWaveletLM.

    Replaces nn.Linear and nn.Embedding modules with quantized versions
    based on config settings. Small parameters (LayerNorm, scalars, scale_weights)
    are kept at full precision.

    Args:
        model: WaveletLM or MultiNodeWaveletLM in eval mode
        config: dict with quantize_* keys

    Returns:
        dict with {original_mib, quantized_mib, compression_ratio, per_component}
    """
    # Compute original size
    original_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    original_mib = original_bytes / (1024 ** 2)

    emb_bits = config.get('quantize_embedding_bits', 8)
    mlp_bits = config.get('quantize_mlp_bits', 4)
    lift_bits = config.get('quantize_lifting_bits', 16)

    # Collect all WaveletLM cells to quantize
    if isinstance(model, MultiNodeWaveletLM):
        cells = list(model.cells)
        # Quantize cross-cell gates
        if model.cross_cell_gating:
            for gate in model.cross_cell_gates:
                gate.proj = QuantizedLinear(gate.proj, mlp_bits)
    elif isinstance(model, WaveletLM):
        cells = [model]
    else:
        raise TypeError(f"quantize_model expects WaveletLM or MultiNodeWaveletLM, got {type(model)}")

    # Track shared lifting to avoid double-quantization
    quantized_lifting_ids = set()

    for cell in cells:
        # --- Embedding ---
        tied = (hasattr(cell, 'lm_head') and hasattr(cell, 'token_embedding') and
                cell.lm_head.weight.data_ptr() == cell.token_embedding.weight.data_ptr())

        cell.token_embedding = QuantizedEmbedding(cell.token_embedding, emb_bits)

        if tied:
            # Share the quantized weight buffers with token_embedding (zero duplication)
            cell.lm_head = TiedQuantizedLMHead(cell.token_embedding, bias=getattr(cell.lm_head, 'bias', None))
        else:
            cell.lm_head = QuantizedLinear(cell.lm_head, emb_bits)

        # --- Per-layer ---
        for layer in cell.layers:
            # Mixer (per-scale); unwrap PerScaleMixer to reach the inner GatedSpectralMixer
            for s, scale_mod in enumerate(layer.scale_mixers):
                bits = _get_mixer_bits(s, config)
                inner = scale_mod.mixer if isinstance(scale_mod, PerScaleMixer) else scale_mod
                inner.mixer = QuantizedLinear(inner.mixer, bits)
                if inner.use_mixer_gate:
                    inner.gate = QuantizedLinear(inner.gate, bits)
                if isinstance(scale_mod, PerScaleMixer) and scale_mod.proj_in is not None:
                    scale_mod.proj_in = QuantizedLinear(scale_mod.proj_in, bits)
                    scale_mod.proj_out = QuantizedLinear(scale_mod.proj_out, bits)

            # Lifting wavelet (decompose; possibly shared across layers; possibly multi-basis)
            lifting_roots = [layer.lifting_wavelet]
            if hasattr(layer, 'lifting_reconstruct_wavelet'):
                lifting_roots.append(layer.lifting_reconstruct_wavelet)
            # Flatten multi-basis wrappers into their constituent wavelets
            lifting_modules = []
            for root in lifting_roots:
                if isinstance(root, MultiBasisLiftingWavelet):
                    lifting_modules.extend(root.wavelets)
                else:
                    lifting_modules.append(root)
            for lifting in lifting_modules:
                if id(lifting) in quantized_lifting_ids:
                    continue
                quantized_lifting_ids.add(id(lifting))
                for i, net in enumerate(lifting.predict_nets):
                    if isinstance(net, nn.Linear):
                        lifting.predict_nets[i] = QuantizedLinear(net, lift_bits)
                    elif isinstance(net, nn.Sequential):
                        _quantize_sequential(net, lift_bits)
                for i, net in enumerate(lifting.update_nets):
                    if isinstance(net, nn.Linear):
                        lifting.update_nets[i] = QuantizedLinear(net, lift_bits)
                    elif isinstance(net, nn.Sequential):
                        _quantize_sequential(net, lift_bits)

            # proj_out
            if hasattr(layer, 'proj_out') and isinstance(layer.proj_out, nn.Linear):
                layer.proj_out = QuantizedLinear(layer.proj_out, mlp_bits)

            # MLP
            if hasattr(layer, 'ffwd'):
                _quantize_sequential(layer.ffwd.net, mlp_bits)

            # Decompose bypass cross_layer_mix
            if hasattr(layer, 'cross_layer_mix') and isinstance(layer.cross_layer_mix, nn.Linear):
                layer.cross_layer_mix = QuantizedLinear(layer.cross_layer_mix, mlp_bits)

            # PKM query_proj
            if layer.pkm_enabled and hasattr(layer.pkm, 'query_proj'):
                layer.pkm.query_proj = QuantizedLinear(layer.pkm.query_proj, mlp_bits)

            # FwPKM query projection (renamed proj_q in the 2026-07-28 rewrite)
            if layer.fwpkm_enabled and hasattr(layer.fwpkm, 'proj_q'):
                layer.fwpkm.proj_q = QuantizedLinear(layer.fwpkm.proj_q, mlp_bits)

    # Compute quantized size
    quantized_bytes = 0
    for p in model.parameters():
        quantized_bytes += p.numel() * p.element_size()
    for b in model.buffers():
        quantized_bytes += b.numel() * b.element_size()
    quantized_mib = quantized_bytes / (1024 ** 2)

    ratio = original_mib / quantized_mib if quantized_mib > 0 else float('inf')

    stats = {
        'original_mib': original_mib,
        'quantized_mib': quantized_mib,
        'compression_ratio': ratio,
    }

    # Print report
    print(f"\n{'='*60}")
    print(f"[Quantization] Original: {original_mib:.1f} MiB -> "
          f"Quantized: {quantized_mib:.1f} MiB ({ratio:.2f}x compression)")
    print(f"  Mixer bits: coarse={config.get('quantize_mixer_coarse_bits', 8)}, "
          f"mid={config.get('quantize_mixer_mid_bits', 4)}, "
          f"fine={config.get('quantize_mixer_fine_bits', 2)}")
    print(f"  MLP bits: {mlp_bits}, Lifting bits: {lift_bits}, "
          f"Embedding bits: {emb_bits}")
    if mlp_bits < 8 or any(config.get(k, 8) < 8 for k in
                           ['quantize_mixer_coarse_bits', 'quantize_mixer_mid_bits',
                            'quantize_mixer_fine_bits']):
        print(f"  Note: sub-8-bit stored as int8 (no packing). "
              f"Deployment packing would further reduce size.")
    print(f"{'='*60}\n")

    return stats
