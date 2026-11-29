"""GPU emulation of the NPU MXU FP8 datapath, bit-exact with npu_model RtlNumerics.

Pipeline for one output tile (what VMATMUL + VMATPOP.FP8 do):

    fp8 A [M,K] , fp8 W [K,N]
      -> E4M3Mul           (fp8 SUBNORMAL INPUTS -> 0)
      -> AnchorAccumulationTree, per K-chunk of 32, one BF16 rounding per chunk
         (bf16 result < 2^-126 -> +0, overflow saturates to +-0x7f7f, not inf)
      -> BF16ScaleToE4M3   (the converter on the pop path; the bugs live here):
           * value * 2^(scale-127), RNE on the BF16 significand (double rounding:
             fp32-ish acc -> bf16 -> e4m3)
           * result below 2^-6 after rounding        -> +0   (no e4m3 subnormals,
                                                               sign dropped)
           * result rounding to 480, i.e. |v| in (464, 496) -> 0x7f / 0xff = NaN
             (FP8Pack on the VPU clamps this to 0x7e; the MXU converter does not)
           * |v| >= 496, or +-inf                     -> +-448 (0x7e)
           * NaN input, bf16 zero/subnormal input     -> +0

Everything is integer tensor ops, so it runs on CUDA (or CPU) with no Python loops
over elements. Tested exhaustively against npu_model.configs.rtl_math (see
test_npu_fp8_emu.py), which itself was checked 0-mismatch against the VCS dump.

Scales are raw E8M0 bytes (127 == 2^0), int or a tensor broadcastable to the data
(for per-row / per-block scales).
"""
import torch

E4M3_NAN_BAND = (464.0, 496.0)  # open interval (pre-encode value) that pops as NaN


def _bf16_bits(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def _bits_to_bf16(bits: torch.Tensor) -> torch.Tensor:
    return bits.to(torch.int32).to(torch.int16).view(torch.bfloat16)


def _shift(scale, like: torch.Tensor) -> torch.Tensor:
    s = torch.as_tensor(scale, device=like.device).to(torch.int32)
    return (s - 127).clamp(-128, 127)


# ----------------------------------------------------------------------------- converters

def bf16_to_e4m3(x: torch.Tensor, scale=127, *, mxu: bool = True) -> torch.Tensor:
    """BF16 -> E4M3 codes (uint8).

    mxu=True : BF16ScaleToE4M3 (VMATPOP.FP8), multiplies by 2^(scale-127), 480 -> NaN.
    mxu=False: VPU FP8Pack, divides by 2^(scale-127), 480 clamps to 448.
    View the result with .view(torch.float8_e4m3fn) to get torch fp8 values.
    """
    raw = _bf16_bits(x)
    sign = raw >> 15
    exp = (raw >> 7) & 0xFF
    mant = raw & 0x7F
    shift = _shift(scale, raw)
    adjusted = exp - 127 + (shift if mxu else -shift)

    sig = 0x80 | mant
    rnd = ((sig & 8) != 0) & (((sig & 7) != 0) | (((sig >> 4) & 1) != 0))
    rounded = (sig >> 4) + rnd.to(torch.int32)
    carry = rounded == 16
    adjusted = adjusted + carry.to(torch.int32)
    rounded = torch.where(carry, torch.full_like(rounded, 8), rounded)
    frac = (rounded - 8) & 7

    sat = (sign << 7) | 0x7E
    normal = (sign << 7) | ((adjusted + 7).clamp(0, 15) << 3) | frac
    overflow = adjusted > 8
    if not mxu:
        overflow = overflow | ((adjusted == 8) & (frac == 7))

    out = torch.where(adjusted < -6, torch.zeros_like(raw), normal)
    out = torch.where(overflow, sat, out)
    out = torch.where(exp == 255, torch.where(mant != 0, torch.zeros_like(raw), sat), out)
    out = torch.where(exp == 0, torch.zeros_like(raw), out)
    return out.to(torch.uint8)


def e4m3_to_bf16(codes: torch.Tensor, scale=127) -> torch.Tensor:
    """FP8Unpack (push path): E4M3 codes * 2^(scale-127) -> BF16.
    Subnormal and NaN (0x7f/0xff) inputs -> signed zero; overflow -> +-0x7f7f."""
    raw = codes.contiguous().view(torch.uint8).to(torch.int32)
    sign = raw >> 7
    exp = (raw >> 3) & 15
    mant = raw & 7
    adjusted = exp - 7 + _shift(scale, raw) + 127
    out = (sign << 15) | (adjusted.clamp(0, 255) << 7) | (mant << 4)
    out = torch.where(adjusted >= 255, (sign << 15) | 0x7F7F, out)
    zero = (exp == 0) | ((exp == 15) & (mant == 7)) | (adjusted <= 0)
    out = torch.where(zero, sign << 15, out)
    return _bits_to_bf16(out)


# ----------------------------------------------------------------------------- matmul

def _products(a_codes: torch.Tensor, w_codes: torch.Tensor):
    """E4M3Mul over [M,K] x [K,N] -> sign, biased E5 exp, 7-bit frac, each [M,N,K]."""
    a = a_codes.to(torch.int32)[:, None, :]          # M,1,K
    w = w_codes.to(torch.int32).T[None, :, :]        # 1,N,K
    sign = (a ^ w) >> 7
    ae, we = (a >> 3) & 15, (w >> 3) & 15
    sig = (8 | (a & 7)) * (8 | (w & 7))              # 7 bits
    carry = sig >> 7
    e = ae + we - 1 + carry
    m = torch.where(carry != 0, sig, sig << 1) & 127
    live = (ae != 0) & (we != 0)                     # fp8 subnormal inputs flush here
    return sign, torch.where(live, e, torch.zeros_like(e)), m


def ipt_tile(a_codes: torch.Tensor, w_codes: torch.Tensor, partial: torch.Tensor) -> torch.Tensor:
    """AnchorAccumulationTree, bit-exact: partial(bf16 [M,N]) + A @ W, one rounding.

    a_codes [M,K], w_codes [K,N] are E4M3 codes (uint8 or float8_e4m3fn).
    Memory is O(M*N*K) int64; chunk M for big tiles.
    """
    a_codes = a_codes.contiguous().view(torch.uint8)
    w_codes = w_codes.contiguous().view(torch.uint8)
    ps, pe, pm = _products(a_codes, w_codes)
    psum = _bf16_bits(partial).to(torch.int64)
    qe, qm, qs = (psum >> 7) & 255, psum & 127, psum >> 15

    neg = torch.full_like(pe, -1024)
    prod_anchor = torch.where(pe != 0, pe - 13, neg).amax(-1)
    part_anchor = torch.where((psum & 0x7FFF) != 0, qe - 127, torch.full_like(qe, -1024))
    anchor = torch.maximum(prod_anchor.to(torch.int64), part_anchor) + 7      # M,N

    # products: ((128|m) << 24) >> (anchor - (e - 13)), truncating
    sh = (anchor[..., None] - (pe.to(torch.int64) - 13)).clamp(0, 63)
    mag = (((128 | pm).to(torch.int64) << 24) >> sh)
    mag = torch.where(pe != 0, mag, torch.zeros_like(mag))
    total = torch.where(ps != 0, -mag, mag).sum(-1)

    # partial sum aligned to the same anchor
    shp = anchor - (qe - 127) - 24
    psig = torch.where(qe != 0, 128 | qm, qm)
    right = psig >> shp.clamp(0, 63)
    left = (psig << (-shp).clamp(0, 40)) & 0xFFFFFFFF
    pmag = torch.where(shp >= 0, right, left)
    pmag = torch.where((shp >= 32) | (shp < -31), torch.zeros_like(pmag), pmag)
    total = total + torch.where(qs != 0, -pmag, pmag)
    total = ((total + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)                     # int32 wrap

    # int -> bf16, RNE
    sign = (total < 0).to(torch.int64)
    mag = total.abs()
    lead = torch.frexp(mag.to(torch.float64))[1].to(torch.int64) - 1          # bit_length-1, exact < 2^53
    s = (lead - 7).clamp(min=0)
    sig = mag >> s
    rem = mag & ((torch.ones_like(s) << s) - 1)
    half = torch.where(s > 0, torch.ones_like(s) << (s - 1).clamp(min=0), torch.zeros_like(s))
    up = (s > 0) & ((rem > half) | ((rem == half) & ((sig & 1) != 0)))
    sig = sig + up.to(torch.int64)
    ovf = sig >= 256
    sig = torch.where(ovf, sig >> 1, sig)
    lead = lead + ovf.to(torch.int64)
    expo = lead + anchor - 31 + 127
    bits = (sign << 15) | (expo.clamp(0, 255) << 7) | (sig & 127)
    bits = torch.where(expo >= 255, (sign << 15) | 0x7F7F, bits)
    bits = torch.where((expo <= 0) | (total == 0), torch.zeros_like(bits), bits)
    return _bits_to_bf16(bits)


def npu_fp8_matmul(a_codes: torch.Tensor, w_codes: torch.Tensor, *, pop_scale=127,
                   k_tile: int = 32, exact: bool = True, m_chunk: int = 256,
                   acc: torch.Tensor | None = None):
    """A[M,K] @ W[K,N] on fp8 codes as the NPU does it; returns (bf16 acc, fp8 codes popped).

    exact=True : bit-exact IPT per k_tile chunk (int64 tensors, O(m_chunk*N*k_tile) memory).
    exact=False: fast path on tensor cores: flush fp8 subnormal inputs, fp32 matmul per
                 k_tile chunk, round to bf16 between chunks. Differs from the IPT only in
                 the last bf16 ulp of the accumulator (IPT truncates tiny products against
                 its anchor); the converter at the end is still bit-exact.
    """
    a_codes = a_codes.contiguous().view(torch.uint8)
    w_codes = w_codes.contiguous().view(torch.uint8)
    M, K = a_codes.shape
    N = w_codes.shape[1]
    out = (torch.zeros(M, N, dtype=torch.bfloat16, device=a_codes.device)
           if acc is None else acc.to(torch.bfloat16).clone())
    if exact:
        for k0 in range(0, K, k_tile):
            for m0 in range(0, M, m_chunk):
                rows = slice(m0, m0 + m_chunk)
                out[rows] = ipt_tile(a_codes[rows, k0:k0 + k_tile], w_codes[k0:k0 + k_tile], out[rows])
    else:
        af = e4m3_to_bf16(a_codes).float()      # unit-scale unpack == fp8 value w/ subnormals flushed
        wf = e4m3_to_bf16(w_codes).float()
        for k0 in range(0, K, k_tile):
            out = (out.float() + af[:, k0:k0 + k_tile] @ wf[k0:k0 + k_tile]).to(torch.bfloat16)
    return out, bf16_to_e4m3(out, pop_scale, mxu=True)


def ideal_e4m3(x: torch.Tensor, scale=127) -> torch.Tensor:
    """Reference OCP behaviour (what the RTL should do): saturate to 448, keep subnormals."""
    y = x.float() * torch.exp2(_shift(scale, x).float())
    return y.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
