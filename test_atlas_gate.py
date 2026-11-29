"""Gate: our emulator's converters vs atlas-torchao's own ports, exhaustively.

  vpack (FP8Pack, the encoder on every SA input in the compiled path):
      npu_fp8_emu.bf16_to_e4m3(x, 127 + s, mxu=False)  vs  atlas ref_numerics.e4m3_vpack(x, s)
  pop (BF16ScaleToE4M3, VMATPOP.FP8; only used for the 480-on-SA-output counter):
      npu_fp8_emu.bf16_to_e4m3(x, 127 + s, mxu=True)   vs  atlas accum_torch.output_conv_stage(bits, OUT_E4M3, s)

Every BF16 bit pattern (2^16) at every encodable shift s in [-127, 127]. CPU only, a few seconds.
Run: source env.sh && python test_atlas_gate.py
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "third_party" / "atlas-torchao" / "src"))

import reference.ref_numerics as rn            # noqa: E402  (atlas-torchao, unmodified)
from mxu import accum_torch as at               # noqa: E402
from npu_fp8_emu import bf16_to_e4m3            # noqa: E402

torch.set_num_threads(4)
bits = torch.arange(1 << 16, dtype=torch.int32)
x = bits.to(torch.int16).view(torch.bfloat16)   # every BF16 pattern
exp_f = (bits >> 7) & 0xFF
frac = bits & 0x7F
is_inf = (exp_f == 0xFF) & (frac == 0)
is_nan = (exp_f == 0xFF) & (frac != 0)

fails = 0
for name, mxu in (("vpack", False), ("pop", True)):
    bad_finite = bad_inf = bad_nan = 0
    for s in range(-127, 128):
        emu = bf16_to_e4m3(x, 127 + s, mxu=mxu).to(torch.int32)
        if mxu:
            ref = at.output_conv_stage(bits, at.OUT_E4M3, s).to(torch.int32)
        else:
            ref = rn.e4m3_vpack(x, s).to(torch.int32)
        diff = emu != ref
        bad_inf += int((diff & is_inf).sum())
        bad_nan += int((diff & is_nan).sum())
        bad_finite += int((diff & ~is_inf & ~is_nan).sum())
    total = (1 << 16) * 255
    print(f"{name:5s}: {total} cases, mismatches finite={bad_finite} inf={bad_inf} nan={bad_nan}")
    fails += bad_finite

print("PASS" if fails == 0 else "FAIL", "(finite inputs must match bit for bit; Inf/NaN reported only)")
sys.exit(1 if fails else 0)
