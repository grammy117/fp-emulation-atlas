"""Checks for sa_counters against the converters themselves (exhaustive over BF16 at a few exponents).
Run: source env.sh && python test_counters.py
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "third_party" / "atlas-torchao" / "src"))

import reference.ref_numerics as rn                      # noqa: E402  (atlas-torchao, unmodified)
from npu_fp8_emu import bf16_to_e4m3                     # noqa: E402
from sa_counters import pop480, read480, restore_events, sa_work, to_fp8, vpack_events  # noqa: E402

torch.set_num_threads(4)
fails = []


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


bits = torch.arange(1 << 16, dtype=torch.int32)
x = bits.to(torch.int16).view(torch.bfloat16)
ax = x.float().abs()
fin_nz = torch.isfinite(ax) & (ax > 0)

for s in (-20, -8, 0, 5):
    codes = rn.e4m3_vpack(x, s)
    ev = vpack_events(x, s, codes)
    c = codes.to(torch.int32) & 0x7F
    y = ax / 2.0 ** s
    # flushed + underflow == every nonzero finite input that became a zero code
    check(ev["flushed"] + ev["underflow"] == int((fin_nz & (c == 0)).sum()), f"s={s}: zero codes split")
    # flushed == zero code where torch's OCP E4M3 cast (RNE, subnormals) is nonzero
    small = fin_nz & (y < 2.0 ** -5)
    ocp_nz = torch.zeros_like(small)
    ocp_nz[small] = (x.float()[small] / 2.0 ** s).to(torch.float8_e4m3fn).float() != 0
    check(ev["flushed"] == int((fin_nz & (c == 0) & ocp_nz).sum()), f"s={s}: flushed == OCP-nonzero but vpack zero")
    # clamp480 == elements the un-clamped pop converter at the same exponent turns into 0x7F
    pop = bf16_to_e4m3(x, 127 - s, mxu=True).to(torch.int32) & 0x7F
    check(ev["clamp480"] == int((pop == 0x7F).sum()), f"s={s}: clamp480 == 480-code count of pop converter")
    # every 0x7E code is a legit 448 ([432, 464]), a 480 clamp, or a saturation
    legit = int((torch.isfinite(ax) & (y >= 432) & (y <= 464)).sum())
    check(int((c == 0x7E).sum()) == legit + ev["clamp480"] + ev["sat"], f"s={s}: 0x7E codes partition")
    check(ev["roundup"] == int((fin_nz & (y < 2.0 ** -6) & (c == 0x08)).sum()), f"s={s}: roundup to min normal")
    print(f"      s={s}: {ev}")

# to_fp8: compiled route equals PACK, never emits 0x7F; raw broken pop's 480 count equals clamp480
for s in (-20, -8, 0, 5):
    c2, ev2 = to_fp8(x, s)
    check(torch.equal(c2, rn.e4m3_vpack(x, s)), f"s={s}: to_fp8 codes == atlas e4m3_vpack")
    check(ev2["route_480"] == 0 and ev2["route_mismatch"] == 0, f"s={s}: pack-relayout route: no 0x7F, == PACK")
    check(ev2["raw_480"] == ev2["clamp480"] == 30, f"s={s}: unguarded pop 480 count == clamp480 == 30")

# pop480: 470 pops as 0x7F at p=0, 460 does not; 940 at p=-1 does; tiles counted on a 33x33 output (4 tiles)
acc = torch.zeros(33, 33, dtype=torch.bfloat16)
acc[0, 0], acc[0, 1], acc[32, 32] = 470.0, 460.0, -470.0
r = pop480(acc, 0)
check(r == dict(elements=2, tiles_hit=2, tiles=4), f"pop480 elements/tiles {r}")
check(pop480(torch.tensor([[940.0]], dtype=torch.bfloat16), -1)["elements"] == 1, "pop480 exponent applied")

# read480: one 0x7F in A row 0 (against a live W column 1 only) and one 0xFF in W column 40
a = torch.full((40, 32), 0x38, dtype=torch.uint8)          # 1.0 everywhere
w = torch.zeros(32, 64, dtype=torch.uint8)
w[:, 1] = 0x38
a[0, 5] = 0x7F
w[3, 40] = 0xFF
r = read480(a, w)
check(r == dict(a_codes480=1, w_codes480=1, out_elements=1 + 40, out_tiles=1 + 2), f"read480 {r}")
af = torch.full((40, 32), 0x38, dtype=torch.uint8)
check(read480(af, w) == dict(a_codes480=0, w_codes480=1, out_elements=40, out_tiles=2), "read480 w only")
# the emulator's E4M3Mul really reads 0x7F as 480: [480] x [1] -> 480
from npu_fp8_emu import npu_fp8_matmul                     # noqa: E402
acc, _ = npu_fp8_matmul(torch.tensor([[0x7F]], dtype=torch.uint8), torch.tensor([[0x38]], dtype=torch.uint8))
check(float(acc) == 480.0, f"E4M3Mul reads 0x7F as 480 (got {float(acc)})")
check(read480(rn.e4m3_vpack(x, 0).reshape(256, 256), rn.e4m3_vpack(x, 0).reshape(256, 256))["a_codes480"] == 0,
      "vpack never emits 0x7F (all BF16 at s=0)")

check(sa_work(2048, 2048, 2048) == dict(calls=1, macs=2048 ** 3, out_tiles=64 * 64, k_passes=64 ** 3), "sa_work square")
check(sa_work(33, 1, 33, groups=2)["k_passes"] == 2 * 2 * 1 * 2, "sa_work padding and groups")
one = torch.ones(1, dtype=torch.bfloat16)
check(restore_events(one, -127) == dict(sub=1, ovf=0) and restore_events(one, -126) == dict(sub=0, ovf=0),
      "restore underflow boundary")
check(restore_events(one, 128) == dict(sub=0, ovf=1), "restore overflow")

print("PASS" if not fails else f"FAIL ({len(fails)})")
sys.exit(1 if fails else 0)
