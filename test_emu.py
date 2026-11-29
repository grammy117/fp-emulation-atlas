"""Sanity checks for npu_fp8_emu.py wiring and the NPUBackend wrapper. Run: python test_emu.py"""
import torch

from npu_fp8_emu import bf16_to_e4m3, e4m3_to_bf16, ideal_e4m3, npu_fp8_matmul
from npu_backend import NPUBackend, BF16Backend, fp8pack, choose_shift

torch.backends.cuda.matmul.allow_tf32 = False
torch.set_float32_matmul_precision("highest")
dev = "cuda"
ok = True


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok &= bool(cond)


def bf(v):
    return torch.tensor(v, dtype=torch.bfloat16, device=dev)


# 1. pop converter spot values --------------------------------------------------------
vals = [470.0, -470.0, 500.0, 448.0, 464.0, 496.0, 0.01, -0.01, 1.0, -2.0]
rtl = bf16_to_e4m3(bf(vals), 127, mxu=True).tolist()
idl = ideal_e4m3(bf(vals), 127).tolist()
print("value  rtl   ideal")
for v, r, i in zip(vals, rtl, idl):
    print(f"{v:7}  {r:#04x}  {i:#04x}")
check(rtl[:6] == [0x7F, 0xFF, 0x7E, 0x7E, 0x7E, 0x7E], "rtl: 470->0x7f, -470->0xff, 500/448/464/496->0x7e")
check(rtl[6:8] == [0, 0], "rtl: +-0.01 -> +0 (subnormal flushed, sign dropped)")
check(idl[:3] == [0x7E, 0xFE, 0x7E] and idl[6] == 0x05 and idl[7] == 0x85, "ideal: saturates, keeps subnormals")
check(rtl[8:] == idl[8:] == [0x38, 0xC0], "1.0 and -2.0 agree")

# 2. exhaustive bf16 sweep: rtl vs ideal disagree only in the documented ways ------------
allbits = torch.arange(65536, device=dev, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
for scale in (127, 120, 133):
    r = bf16_to_e4m3(allbits, scale, mxu=True).to(torch.int32)
    i = ideal_e4m3(allbits, scale).to(torch.int32)
    x = allbits.float() * 2.0 ** (scale - 127)
    nan_in = torch.isnan(x)
    band = (x.abs() > 464) & (x.abs() < 496)
    tiny = (x.abs() < 2 ** -6) & (x != 0)
    nanband_ok = ((r[band] & 0x7F) == 0x7F).all() and ((i[band] & 0x7F) == 0x7E).all()
    diff = (r != i) & ~nan_in & ~band & ~tiny & ~((x == 0) & (i == 0x80))
    # just under 2^-6 rounds up to min normal in ideal but rtl only carries from >= 1.9375*2^-7
    diff &= ~((x.abs() < 2 ** -6) & ((r == 0)))
    check(nanband_ok and diff.sum().item() == 0,
          f"scale {scale}: rtl!=ideal only on NaN band / tiny / NaN input / -0 (unexplained={diff.sum().item()})")

# 3. scale directions -----------------------------------------------------------------
x = (torch.randn(4096, device=dev) * 3).to(torch.bfloat16)
c = fp8pack(x, torch.tensor(3, device=dev))                  # should encode x * 8
ref = ideal_e4m3(x, 127 + 3)                                 # x * 2^3, OCP
norm = (x.float().abs() * 8 >= 2 ** -6) & (x.float().abs() * 8 <= 448)
check((c[norm] == ref[norm]).all().item(), "FP8Pack(x, shift=3) encodes x*8 (divides by 2^(scale-127))")
check(e4m3_to_bf16(torch.tensor([0x38], dtype=torch.uint8, device=dev), 130).item() == 8.0,
      "FP8Unpack(1.0, scale 130) = 8.0 (multiplies)")
check(bf16_to_e4m3(bf([1.0]), 130, mxu=True).item() == 0x50, "pop(1.0, scale 130) = 8.0 code 0x50 (multiplies)")
check(choose_shift(torch.tensor([300.0, 0.3]), "mx").tolist() == [0, 10] and
      choose_shift(torch.tensor([300.0, 0.3]), "safe").tolist() == [0, 10] and
      choose_shift(torch.tensor([460.0]), "safe").item() == -1, "choose_shift windows")

# 4. end-to-end quantize -> IPT -> pop -> dequantize vs bf16 matmul ----------------------
torch.manual_seed(0)
a = torch.randn(64, 2048, device=dev).to(torch.bfloat16)
w = (torch.randn(512, 2048, device=dev) * 0.02).to(torch.bfloat16)
y_ref = a.float() @ w.float().t()
errs = {}
dyn = dict(in_policy="safe", w_policy="safe", pop_group="tile")
for be in [BF16Backend(), NPUBackend(out="bf16", **dyn),
           NPUBackend(out="ideal", pop_policy="safe", **dyn), NPUBackend(out="rtl", decode="unpack", pop_policy="safe", **dyn),
           NPUBackend(out="ideal", pop_policy="mx", **dyn), NPUBackend(out="rtl", decode="unpack", pop_policy="mx", **dyn)]:
    y = be.linear(a, w, "t").float()
    rel = ((y - y_ref).norm() / y_ref.norm()).item()
    pol = getattr(be, "pop_policy", "-")
    errs[(be.name, pol)] = rel
    st = be.stats_summary().get("t")
    print(f"      {be.name:14s} pop={pol:5s} rel err vs fp32 = {rel:.4f}  {st or ''}")
    if st:
        check(st["other"] == 0 and st["acc_ovf"] == 0, f"{be.name}/{pol}: no unexplained rtl/ideal mismatches")
check(errs[("bf16", "-")] < 0.005, "bf16 backend ~ fp32")
check(all(0.02 < errs[k] < 0.08 for k in [("npu-bf16", "unit"), ("npu-ideal", "safe"),
                                          ("npu-rtl", "safe"), ("npu-ideal", "mx")]),
      "fp8 paths without the NaN band: a few % error (no 2^k scale bug)")
check(errs[("npu-rtl", "mx")] > 2 * errs[("npu-ideal", "mx")],
      "rtl+mx much worse than ideal+mx: NaN-band outputs (block maxima) unpack to 0")

# 4b. read480 decode + attribution hybrids, on the same accumulators ----------------------
from npu_backend import decode_ocp
c = torch.tensor([0x7F, 0xFF, 0x7E, 0x38, 0x01], dtype=torch.uint8, device=dev)
check(decode_ocp(c, torch.zeros(5, device=dev, dtype=torch.int32), read480=True).float().tolist()
      == [480.0, -480.0, 448.0, 1.0, 2 ** -9], "read480 decode: 0x7f/0xff -> +-480, rest OCP")
ys = {}
for out in ("ideal", "rtl", "rtl_ftz", "rtl_band"):
    be = NPUBackend(out=out, pop_policy="mx", **dyn)
    ys[out] = be.linear(a, w, "t").float()
rtl_vs_ideal = ys["rtl"] != ys["ideal"]
check(((ys["rtl_ftz"] != ys["ideal"]) | (ys["rtl_band"] != ys["ideal"]) == rtl_vs_ideal).all().item()
      and not ((ys["rtl_ftz"] != ys["ideal"]) & (ys["rtl_band"] != ys["ideal"])).any().item(),
      "rtl = ideal + (ftz part) + (band part), disjoint")
band_err = ((ys["rtl"] - y_ref).norm() / y_ref.norm()).item()
check(band_err < 0.06, f"rtl+mx with read480 decode is benign (rel err {band_err:.4f}; 480 ~ true value)")
be = NPUBackend(out="rtl")          # chip defaults: all scales 2^0, read480
check(be.in_policy == be.w_policy == be.pop_policy == "unit" and be.decode == "read480",
      "chip defaults: unit scales, read480")
y = be.linear(a, w, "t")
yi = NPUBackend(out="ideal").linear(a, w, "t")
st = be.stats_summary()["t"]
print(f"      unit scales: rtl rel err {((y.float()-y_ref).norm()/y_ref.norm()).item():.4f} "
      f"ideal {((yi.float()-y_ref).norm()/y_ref.norm()).item():.4f}  {st}")
check(st["other"] == 0, "unit scales: no unexplained mismatches")

# 5. fast vs exact IPT on random fp8 codes, K = 5632 -----------------------------------
torch.manual_seed(1)
A = fp8pack(torch.randn(16, 5632, device=dev).to(torch.bfloat16), torch.tensor(5, device=dev))
W = fp8pack((torch.randn(5632, 256, device=dev)).to(torch.bfloat16), torch.tensor(5, device=dev))
ex, _ = npu_fp8_matmul(A, W, exact=True)
fa, _ = npu_fp8_matmul(A, W, exact=False)
eb = ex.view(torch.int16).to(torch.int32)
fb = fa.view(torch.int16).to(torch.int32)
same_sign = (eb < 0) == (fb < 0)
ulp = ((eb & 0x7FFF) - (fb & 0x7FFF)).abs()
frac_eq = (eb == fb).float().mean().item()
check(same_sign.all().item() and ulp.max().item() <= 2,
      f"fast vs exact IPT (K=5632): {frac_eq*100:.1f}% bit-identical, max |ulp diff| = {ulp.max().item()}")

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
