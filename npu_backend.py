"""Matmul backends for the TinyLlama harness.

Every matmul in the model (q/k/v/o/gate/up/down projections, Q@K^T, P@V, lm_head) goes
through one of these; everything else (embedding gather, RMSNorm, RoPE, softmax, SiLU,
residual adds) stays in the plain GPU bf16 datapath in tinyllama_emu.py.

  BF16Backend  : torch bf16 matmuls (cuBLAS, fp32 accumulate)      -> reference
  NPUBackend   : the MXU FP8 path from npu_fp8_emu.py
      a (bf16)  --FP8Pack, per-row  E8M0 scale-->  a_codes  \
      W (bf16)  --FP8Pack, per-col  E8M0 scale-->  w_codes  -- IPT, K chunks of 32, bf16 acc
      acc (bf16) --pop converter, E8M0 pop scale--> e4m3 codes --decode, undo all scales--> bf16

  out='rtl'      : BF16ScaleToE4M3 as built (480-band -> 0x7f, no subnormals)  [the bug]
  out='ideal'    : OCP behaviour (saturate to 448, keep subnormals)            [the fix]
  out='bf16'     : skip the fp8 pop, use the bf16 accumulator                  [ablation]
  out='rtl_ftz'  : ideal + only the RTL flush-to-zero                          [attribution]
  out='rtl_band' : ideal + only the RTL 480 band                               [attribution]
  decode='read480': OCP decode, but 0x7f/0xff read as +-480 (default for rtl*: downstream
                    keeps treating the code as 480, both in the VPU and as a VMATMUL input)
  decode='unpack' : FP8Unpack (NaN/subnormal -> 0)
  decode='ocp'    : plain OCP decode (NaN propagates, subnormals kept); default for ideal

Default scales (chip compiler): one per-tensor power-of-two scale fixed at compile time,
assumed 2^0 for activations, weights and pops ('unit' == 'fixed:0').

Only the K=32 chunking of the 32x32 array is numerically visible; the M/N tiling of the
array does not change any output element, so it is not modelled.

All scales are powers of two (E8M0), so scaling/unscaling is exact.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from npu_fp8_emu import bf16_to_e4m3, e4m3_to_bf16, ideal_e4m3, npu_fp8_matmul

STAT_FIELDS = ("n", "band", "ftz", "sign0", "sat", "other", "acc_ovf")
# n      : popped elements
# band   : RTL popped 0x7f/0xff (value in (464,496) rounded to 480; ideal clips to +-448)
# ftz    : RTL popped 0 where ideal keeps a nonzero e4m3 subnormal (or rounds up to 2^-6)
# sign0  : RTL +0 where ideal -0 (harmless)
# sat    : |scaled acc| > 464 popped as +-448 by both converters (normal clipping, not the bug)
# other  : any other RTL/ideal disagreement -> must be 0, else the harness is wrong
# acc_ovf: bf16 accumulator saturated at +-0x7f7f -> should be 0


# ----------------------------------------------------------------------------- scale policy

def floor_log2(x: torch.Tensor) -> torch.Tensor:
    return torch.frexp(x.float())[1].to(torch.int32) - 1  # exact; frexp mantissa in [0.5, 1)


def choose_shift(amax: torch.Tensor, policy: str) -> torch.Tensor:
    """Power-of-two shift s (int32) so that amax * 2^s lands in the policy's window.

    unit    : s = 0  (same as fixed:0)
    fixed:k : s = k  (one power-of-two scale fixed at compile time)
    mx      : OCP-MX style shared exponent, amax*2^s in [256, 512): top of block may clip (>448)
    safe    : largest s with amax*2^s <= 448, i.e. (224, 448]: never clips, never hits 480 band
    """
    amax = amax.float()
    ok = torch.isfinite(amax) & (amax > 0)
    a = torch.where(ok, amax, torch.ones_like(amax))
    if policy == "unit" or policy.startswith("fixed"):
        k = int(policy.split(":")[1]) if ":" in policy else 0
        return torch.full_like(a, k, dtype=torch.int32)
    if policy in ("mx", "safe"):
        s = 8 - floor_log2(a)
        if policy == "safe":
            s = s - (torch.ldexp(a, s) > 448).to(torch.int32)
    else:
        raise ValueError(f"unknown scale policy {policy!r}")
    return torch.where(ok, s, torch.zeros_like(s)).clamp(-100, 100)


def group_amax(x: torch.Tensor, group: str, block: int = 32) -> torch.Tensor:
    """|x| max over pop groups of a [M,N] tensor, returned broadcastable to [M,N]."""
    x = torch.nan_to_num(x.float().abs(), nan=0.0)
    if group == "tensor":
        return x.amax().reshape(1, 1)
    if group == "row":
        return x.amax(-1, keepdim=True)
    if group == "tile":  # one scale per row per 32-wide column block (one PE-array pop)
        M, N = x.shape
        nb = -(-N // block)
        am = F.pad(x, (0, nb * block - N)).view(M, nb, block).amax(-1)
        return am.repeat_interleave(block, dim=1)[:, :N]
    raise ValueError(f"unknown pop group {group!r}")


def fp8pack(x: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """VPU FP8Pack of x * 2^shift. FP8Pack *divides* by 2^(scale-127), so scale = 127 - shift."""
    return bf16_to_e4m3(x, 127 - shift, mxu=False)


# ----------------------------------------------------------------------------- backends

class BF16Backend:
    name = "bf16"

    def linear(self, x, w, name):          # w: HF [out, in]
        return F.linear(x, w)

    def bmm(self, a, b, name):             # a [G,M,K], b [G,K,N]
        return torch.matmul(a, b)

    def stats_summary(self):
        return {}


def decode_ocp(codes, deq, read480=False):
    """OCP e4m3 decode * 2^deq -> bf16. read480: 0x7f/0xff read as +-480 (what downstream does)."""
    v = codes.view(torch.float8_e4m3fn).float()
    if read480:
        c = codes.to(torch.int32)
        v = torch.where((c & 0x7F) == 0x7F, torch.where(c >= 128, -480.0, 480.0), v)
    return (v * torch.exp2(deq.float())).to(torch.bfloat16)


OUT_MODES = ("rtl", "ideal", "bf16", "rtl_ftz", "rtl_band")
# rtl      : RTL pop converter as built (FTZ below 2^-6 + 480 band)
# ideal    : OCP converter (saturate 448, keep subnormals)
# bf16     : no fp8 pop, bf16 accumulator straight out
# rtl_ftz  : ideal, except where RTL flushes to zero         (attribution: FTZ part only)
# rtl_band : ideal, except where RTL pops the 480 band       (attribution: band part only)


class NPUBackend:
    def __init__(self, out="rtl", decode=None, exact=True, in_policy="unit", w_policy="unit",
                 pop_policy="unit", pop_group="tensor", k_tile=32, ws_bytes=None, weight_cache=None,
                 only_kinds=None, name=None):
        assert out in OUT_MODES, out
        self.out = out
        self.decode = decode or ("ocp" if out in ("ideal", "bf16") else "read480")
        assert self.decode in ("read480", "unpack", "ocp")
        self.exact, self.k_tile = exact, k_tile
        self.in_policy, self.w_policy = in_policy, w_policy
        self.pop_policy, self.pop_group = pop_policy, pop_group
        self.only_kinds = set(only_kinds) if only_kinds else None   # RTL-family converter only here
        if ws_bytes is None:
            free, _ = torch.cuda.mem_get_info()
            ws_bytes = int(min(2.5 * 2**30, 0.35 * free))
        self.ws_elems = max(ws_bytes // 72, 1)   # ~72 B of live int temporaries per [M,N,K] element
        self.wcache = {} if weight_cache is None else weight_cache
        self.stats: dict[str, torch.Tensor] = {}
        self.name = name or f"npu-{out}"

    def describe(self):
        return dict(name=self.name, out=self.out, decode=self.decode, exact_ipt=self.exact,
                    k_tile=self.k_tile, in_policy=self.in_policy, w_policy=self.w_policy,
                    pop_policy=self.pop_policy, pop_group=self.pop_group,
                    only_kinds=sorted(self.only_kinds) if self.only_kinds else None)

    # -- scales --------------------------------------------------------------------------
    @staticmethod
    def _in_shift(x, policy, dim):
        """Input/weight shift: per-row (dim=-1) / per-col (dim=0), '<p>-tensor' or fixed -> [1,1]."""
        if policy == "unit" or policy.startswith("fixed"):
            return choose_shift(torch.ones(1, 1, device=x.device), policy)
        if policy.endswith("-tensor"):
            return choose_shift(x.abs().amax().reshape(1, 1), policy[:-len("-tensor")])
        return choose_shift(x.abs().amax(dim, keepdim=True), policy)

    def _pop_shift(self, acc, sa, sw, amax_full=None):
        pol = self.pop_policy
        if pol == "unit" or pol.startswith("fixed"):   # fp8 output = true value * 2^k
            k = int(pol.split(":")[1]) if ":" in pol else 0
            return k - (sa + sw)
        am = amax_full if amax_full is not None else group_amax(acc, self.pop_group)
        return choose_shift(am, pol)

    def _quant_weight(self, w, name):      # w HF [out=N, in=K]; done once ("compile time")
        key = (name, self.w_policy)
        if key not in self.wcache:
            W = w.t().contiguous()
            sh = self._in_shift(W, self.w_policy, 0)
            self.wcache[key] = (fp8pack(W, sh).contiguous(), sh)
        return self.wcache[key]

    # -- core ----------------------------------------------------------------------------
    def _mm(self, a, w_codes, sw, name):
        """a bf16 [M,K]; w_codes [K,N] uint8 with codes ~= W * 2^sw (sw [1,N] or [1,1])."""
        sa = self._in_shift(a, self.in_policy, -1)                          # [M,1] or [1,1]
        a_codes = fp8pack(a, sa)
        M, N = a.shape[0], w_codes.shape[1]
        m_chunk = max(1, self.ws_elems // (N * self.k_tile))
        acc, _ = npu_fp8_matmul(a_codes, w_codes, k_tile=self.k_tile, exact=self.exact, m_chunk=m_chunk)
        if self.out == "bf16":
            return (acc.float() * torch.exp2(-(sa + sw).float())).to(torch.bfloat16)

        kind = name.split(".", 1)[-1]
        mode = self.out if (self.only_kinds is None or kind in self.only_kinds) else "ideal"
        decode = "ocp" if mode == "ideal" else self.decode
        amax_full = None
        if self.pop_group == "tensor" and not (self.pop_policy == "unit" or self.pop_policy.startswith("fixed")):
            amax_full = group_amax(acc, "tensor")
        y = torch.empty_like(acc)
        R = max(1, (1 << 23) // N)                       # bound converter temporaries (~8M elems)
        for r0 in range(0, M, R):
            rows = slice(r0, r0 + R)
            accr = acc[rows]
            sar = sa[rows] if sa.shape[0] > 1 else sa
            p = self._pop_shift(accr, sar, sw, amax_full).expand_as(accr)
            rtl = bf16_to_e4m3(accr, 127 + p, mxu=True)
            ideal = ideal_e4m3(accr, 127 + p)
            band = self._tally(name, accr, p, rtl, ideal)
            if mode == "rtl":
                codes = rtl
            elif mode == "ideal":
                codes = ideal
            elif mode == "rtl_ftz":
                codes = torch.where(band, ideal, rtl)
            else:  # rtl_band
                codes = torch.where(band, rtl, ideal)
            deq = (-(sar + sw + p)).expand_as(accr)          # undo all scales
            if decode == "unpack":
                y[rows] = e4m3_to_bf16(codes, 127 + deq)
            else:
                y[rows] = decode_ocp(codes, deq, read480=(decode == "read480"))
        return y

    def _tally(self, name, acc, p, rtl, ideal):
        r, i = rtl.to(torch.int32), ideal.to(torch.int32)
        scaled = (acc.float() * torch.exp2(p.float())).abs()
        band = (r & 0x7F) == 0x7F
        # ideal keeps a subnormal (or rounds up to min-normal 2^-6), rtl pops +0
        ftz = (r == 0) & ((i & 0x7F) != 0) & ((i & 0x7F) <= 8)
        sign0 = (r == 0) & (i == 0x80)
        sat = ((r & 0x7F) == 0x7E) & (scaled > 464)
        other = (r != i) & ~band & ~ftz & ~sign0
        acc_ovf = (acc.float().abs() >= 3.3895e38)
        v = torch.stack([torch.tensor(r.numel(), device=r.device), band.sum(), ftz.sum(), sign0.sum(),
                         sat.sum(), other.sum(), acc_ovf.sum()]).to(torch.int64)
        if name in self.stats:
            self.stats[name] += v
        else:
            self.stats[name] = v
        return band

    # -- public interface ----------------------------------------------------------------
    def linear(self, x, w, name):
        w_codes, sw = self._quant_weight(w, name)
        shp = x.shape
        y = self._mm(x.reshape(-1, shp[-1]), w_codes, sw, name)
        return y.view(*shp[:-1], w.shape[0])

    def bmm(self, a, b, name):             # a [G,M,K], b [G,K,N]; both activations
        outs = []
        for g in range(a.shape[0]):
            bg = b[g].contiguous()
            sb = self._in_shift(bg, self.in_policy, 0)
            outs.append(self._mm(a[g], fp8pack(bg, sb), sb, name))
        return torch.stack(outs)

    def stats_summary(self):
        return {k: dict(zip(STAT_FIELDS, v.tolist())) for k, v in self.stats.items()}
