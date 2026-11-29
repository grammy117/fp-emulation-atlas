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
from sa_counters import pop480, restore_events, sa_work, vpack_events  # noqa: E402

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

# pop480: 470 pops as 0x7F at p=0, 460 does not; 940 at p=-1 does; tiles counted on a 33x33 output (4 tiles)
acc = torch.zeros(33, 33, dtype=torch.bfloat16)
acc[0, 0], acc[0, 1], acc[32, 32] = 470.0, 460.0, -470.0
r = pop480(acc, 0)
check(r == dict(elements=2, tiles_hit=2, tiles=4), f"pop480 elements/tiles {r}")
check(pop480(torch.tensor([[940.0]], dtype=torch.bfloat16), -1)["elements"] == 1, "pop480 exponent applied")

check(sa_work(2048, 2048, 2048) == dict(calls=1, macs=2048 ** 3, out_tiles=64 * 64, k_passes=64 ** 3), "sa_work square")
check(sa_work(33, 1, 33, groups=2)["k_passes"] == 2 * 2 * 1 * 2, "sa_work padding and groups")
one = torch.ones(1, dtype=torch.bfloat16)
check(restore_events(one, -127) == dict(sub=1, ovf=0) and restore_events(one, -126) == dict(sub=0, ovf=0),
      "restore underflow boundary")
check(restore_events(one, 128) == dict(sub=0, ovf=1), "restore overflow")

print("PASS" if not fails else f"FAIL ({len(fails)})")
sys.exit(1 if fails else 0)
