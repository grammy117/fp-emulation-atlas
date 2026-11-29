"""Per-matmul event counters for the Atlas FP8 study.

Exponent convention is atlas-torchao's: a vpack exponent s means code = E4M3(x / 2^s); a pop exponent p
means code = BF16ScaleToE4M3(acc * 2^p). (Our emulator's E8M0 byte is 127 + s for vpack and 127 + p for
the pop, see npu_fp8_emu._shift.)

Three counters, each per matmul call and summed per site kind:

sa_work       work done in the 32x32 array, from shapes alone:
                calls      matmul invocations (one per Linear call, one per (batch, kv head) group for qk / pv)
                macs       real multiply-accumulates M*N*K
                out_tiles  32x32 output tiles, ceil(M/32) * ceil(N/32)
                k_passes   32x32x32 blocks through the array, out_tiles * ceil(K/32); one IPT accumulation
                           (one BF16 rounding) each. Utilization = macs / (k_passes * 32^3).
vpack_events  what the encoder did to each SA input operand (activations per call; weights once per bundle):
                nonzero    finite nonzero BF16 inputs
                flushed    nonzero input -> +-0 code although OCP E4M3 (with subnormals) would keep it,
                           i.e. 2^-10 < |x/2^s| < 2^-6 (roughly); THE subnormal-handling error source
                underflow  nonzero input -> 0 that OCP E4M3 would also round to 0 (|x/2^s| <= 2^-10)
                roundup    |x/2^s| < 2^-6 that rounded up to the min normal 0x08 (kept, not flushed)
                clamp480   |x/2^s| in (464, 496): rounds to the 480 code, vpack clamps it to 0x7E (448)
                sat        |x/2^s| >= 496 (or Inf): saturated to 0x7E (448)
pop480        how often the 480 code appears on an SA output tile: elements of the BF16 accumulator that
              BF16ScaleToE4M3 at exponent p turns into 0x7F / 0xFF, and 32x32 tiles with at least one.
              Only defined where the output feeds an FP8 matmul operand (v_proj -> PV, PV -> o_proj in
              Llama; p = s_a + s_w - s_consumer). On the compiled path those outputs pop BF16, so these are
              would-be events with no numerical effect; under the forced-FP8-pop ablation they are live.
read480       BF16 outputs that came from an FP8 480 instead of the expected max 448: 0x7F / 0xFF codes
              entering the SA (E4M3Mul reads them as +-480) and the output elements / tiles that used one.
              Must be 0 on the compiled path (see read480()).
restore       BF16 outputs whose exact restore acc * 2^(s_a+s_w) leaves the BF16 normal range
              (atlas-mlir restore_bf16 requires a normal result): sub (nonzero -> below 2^-126), ovf.
"""
from __future__ import annotations

import math

import torch

from npu_fp8_emu import bf16_to_e4m3, e4m3_to_bf16

TILE = 32
VPACK_FIELDS = ("nonzero", "flushed", "underflow", "roundup", "clamp480", "sat")


def sa_work(M: int, N: int, K: int, groups: int = 1) -> dict:
    """Work of `groups` independent [M,K] x [K,N] matmuls on the 32x32 array."""
    tiles = math.ceil(M / TILE) * math.ceil(N / TILE)
    return dict(calls=groups, macs=groups * M * N * K, out_tiles=groups * tiles,
                k_passes=groups * tiles * math.ceil(K / TILE))


def _exp2(s, like):
    return torch.exp2(torch.as_tensor(s, device=like.device, dtype=torch.float32))


@torch.no_grad()
def vpack_events(x: torch.Tensor, s, codes: torch.Tensor) -> dict:
    """x: BF16 operand fed to vpack; s: its exponent (int or tensor broadcastable to x); codes: vpack output."""
    ax = x.float().abs()
    fin = torch.isfinite(ax)
    nz = fin & (ax > 0)
    c = codes.to(torch.int32) & 0x7F
    zero = c == 0
    sc = _exp2(s, x)
    keep_ocp = ax > sc * 2.0 ** -10                         # OCP E4M3 RNE: min subnormal 2^-9, tie at 2^-10 -> 0
    return dict(
        nonzero=int(nz.sum()),
        flushed=int((nz & zero & keep_ocp).sum()),
        underflow=int((nz & zero & ~keep_ocp).sum()),
        roundup=int((nz & (c == 0x08) & (ax < sc * 2.0 ** -6)).sum()),
        clamp480=int((fin & (ax > sc * 464.0) & (ax < sc * 496.0)).sum()),
        sat=int(((ax >= sc * 496.0) & ~torch.isnan(ax)).sum()),
    )


@torch.no_grad()
def to_fp8(x: torch.Tensor, s):
    """The BF16 -> FP8 operand conversion as the compiler runs it, with the broken-pop counters.

    Returns (codes, events). codes = PACK(x, s) (== atlas e4m3_vpack, gate G2), which is what every compiled
    route produces. atlas-mlir's default pack-relayout route reaches those codes through the MXU:
    PACK -> unit UNPACK -> BF16 accumulator push -> unit `vmatpop.fp8` (docs/pack-relayout-loop.md); its
    guarded route clamps to +-448*2^s and pops at -s. Both equal PACK (test_atlas_gate.py). events adds to
    vpack_events:
      route_480       0x7F/0xFF codes out of the emulated pack-relayout pop (as compiled; expected 0)
      route_mismatch  route codes != PACK codes (expected 0)
      raw_480         0x7F/0xFF if the broken pop converted x directly at -s with no guard: the values that
                      would go from the E4M3 max (448) to 480. Equals clamp480.
    The pop flushes |x/2^s| < 2^-6 exactly as PACK does, so subnormal -> 0 is `flushed` for either route.
    """
    s_t = torch.as_tensor(s, device=x.device).to(torch.int32)
    codes = bf16_to_e4m3(x, 127 + s_t, mxu=False)
    route = bf16_to_e4m3(e4m3_to_bf16(codes, 127), 127, mxu=True)
    raw = bf16_to_e4m3(x, 127 - s_t, mxu=True)
    ev = vpack_events(x, s, codes)
    ev.update(route_480=int(((route.to(torch.int32) & 0x7F) == 0x7F).sum()),
              route_mismatch=int((route != codes).sum()),
              raw_480=int(((raw.to(torch.int32) & 0x7F) == 0x7F).sum()))
    return codes, ev


@torch.no_grad()
def pop480(acc: torch.Tensor, p) -> dict:
    """acc: [..., M, N] BF16 accumulator (before restore); p: pop exponent, broadcastable to acc."""
    byte = (127 + torch.as_tensor(p, device=acc.device).to(torch.int32)).clamp(0, 255)
    codes = bf16_to_e4m3(acc, byte, mxu=True)
    hit = (codes.to(torch.int32) & 0x7F) == 0x7F
    M, N = hit.shape[-2:]
    pad = torch.nn.functional.pad(hit.to(torch.uint8), (0, (-N) % TILE, 0, (-M) % TILE))
    t = pad.reshape(*pad.shape[:-2], pad.shape[-2] // TILE, TILE, pad.shape[-1] // TILE, TILE)
    per_tile = t.amax(dim=(-3, -1))
    return dict(elements=int(hit.sum()), tiles_hit=int(per_tile.sum()), tiles=per_tile.numel())


@torch.no_grad()
def read480(a_codes: torch.Tensor, w_codes: torch.Tensor) -> dict:
    """BF16 outputs that came from an FP8 480 instead of the expected max (448).

    a_codes [..., M, K], w_codes [..., K, N]: the E4M3 codes entering the SA. E4M3Mul has no NaN check,
    so a 0x7F / 0xFF operand multiplies as +-480. Counts those operand codes and the output elements
    (and 32x32 output tiles) whose dot product took at least one of them against a live (normal,
    nonzero) partner. On the compiled path this must be 0: vpack never emits 0x7F, and atlas-mlir's
    already-quantized intake refuses reserved codes.
    """
    ca, cw = a_codes.to(torch.int32), w_codes.to(torch.int32)
    ia, iw = (ca & 0x7F) == 0x7F, (cw & 0x7F) == 0x7F
    out = dict(a_codes480=int(ia.sum()), w_codes480=int(iw.sum()), out_elements=0, out_tiles=0)
    if out["a_codes480"] == 0 and out["w_codes480"] == 0:
        return out                                             # no 480 operand: nothing downstream either
    live_a = (((ca >> 3) & 0xF) != 0).float()                  # E4M3Mul flushes exponent-0 codes
    live_w = (((cw >> 3) & 0xF) != 0).float()
    hit = (ia.float() @ live_w + live_a @ iw.float()) > 0      # exact: counts <= K fit in fp32
    M, N = hit.shape[-2:]
    pad = torch.nn.functional.pad(hit.to(torch.uint8), (0, (-N) % TILE, 0, (-M) % TILE))
    t = pad.reshape(*pad.shape[:-2], pad.shape[-2] // TILE, TILE, pad.shape[-1] // TILE, TILE)
    out.update(out_elements=int(hit.sum()), out_tiles=int(t.amax(dim=(-3, -1)).sum()))
    return out


@torch.no_grad()
def restore_events(acc: torch.Tensor, shift) -> dict:
    """Exact restore acc * 2^shift leaving the BF16 normal range."""
    a = acc.float().abs()
    e = torch.frexp(a)[1].to(torch.int32) - 1 + torch.as_tensor(shift, device=acc.device).to(torch.int32)
    nz = torch.isfinite(a) & (a > 0)
    return dict(sub=int((nz & (e < -126)).sum()), ovf=int((nz & (e > 127)).sum()))


class Tally:
    """Sums counter dicts per site kind ('q', 'k', ..., 'qk', 'pv', 'lm_head') and per counter."""

    def __init__(self):
        self.d: dict[str, dict[str, dict[str, int]]] = {}

    def add(self, kind: str, counter: str, vals: dict):
        slot = self.d.setdefault(kind, {}).setdefault(counter, {})
        for k, v in vals.items():
            slot[k] = slot.get(k, 0) + v

    def totals(self) -> dict:
        out: dict[str, dict[str, int]] = {}
        for per in self.d.values():
            for counter, vals in per.items():
                slot = out.setdefault(counter, {})
                for k, v in vals.items():
                    slot[k] = slot.get(k, 0) + v
        return out

    def as_dict(self) -> dict:
        return dict(by_kind=self.d, total=self.totals())
