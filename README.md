# AtlasPPL-study: TinyLlama perplexity on the emulated NPU MXU FP8 datapath

Goal: measure what the Atlas FP8 datapath's two deviations from OCP E4M3 do to LM quality:
subnormals flushed to zero, and the 480 code (0x7F) read as a literal 480. TinyLlama runs with its
matmuls on a bit-exact GPU emulation of the NPU's 32x32 FP8 MXU and everything else on the normal
GPU bf16 path. Phase 3 (current) takes every scale from the real atlas-torchao quantization
pipeline. Phases 1–2 below used invented scale policies and are kept only as history.

## Files
| file | what |
|---|---|
| `npu_fp8_emu.py` | the emulator as delivered (RtlNumerics-exact converters + IPT accumulate), unmodified |
| `npu_backend.py` | matmul backends: `BF16Backend` (reference) and `NPUBackend` (FP8Pack -> IPT -> pop -> decode), scale policies, bug-event counters |
| `tinyllama_emu.py` | hand-written Llama forward; all matmuls go through the backend; bit-identical to HF eager in bf16 mode |
| `run_ppl.py` | WikiText-2 perplexity, KL/top-1 vs bf16, per-matmul pop event counts -> `results/*.json` |
| `test_emu.py` | wiring checks (converter spot values, exhaustive bf16 sweep, scale directions, round-trip error, fast vs exact IPT) |
| `sa_counters.py` | phase 3 counters: SA work, vpack subnormal flushes / 480 clamps / saturation, would-be 480 pops, restore range |
| `test_atlas_gate.py` | exhaustive gate: our vpack and pop converters vs atlas-torchao's own ports |
| `test_counters.py` | exhaustive checks of `sa_counters` against the converters |
| `third_party/PINS`, `fetch_third_party.sh` | upstream Atlas repos and the exact commits used (clones are not committed) |
| `env.sh` | venv + caches under this dir, `CUDA_VISIBLE_DEVICES=0`, capped threads |

## Datapath per matmul (`NPUBackend`)
```
a  bf16 [M,K] --FP8Pack (VPU), per-row E8M0 scale ---------> a_codes ┐
W  bf16 [K,N] --FP8Pack, per-output-channel E8M0 scale ----> w_codes ┴-> E4M3Mul (subnormal in -> 0)
   -> AnchorAccumulationTree, K chunks of 32, bf16 accumulator rounded once per chunk
   -> pop converter with E8M0 pop scale:  rtl (as built) | ideal (OCP) | none (bf16out)
   -> decode + undo all scales:  FP8Unpack (NaN/subnormal -> 0) | OCP decode (NaN propagates)
```
Matmuls on this path: q, k, v, o, gate, up, down, Q·Kᵀ, P·V (GQA heads sharing a KV head are
stacked along M), lm_head. On GPU bf16: embedding gather, RMSNorm, RoPE, softmax, SiLU·up,
residual adds (same numerics as HF `LlamaForCausalLM` eager).

Only the K=32 chunking of the 32x32 array affects any number. M/N tiling changes no output
element, so it isn't modelled.

## Configs
| name | pop converter | decode | purpose |
|---|---|---|---|
| `bf16` | - | - | GPU reference |
| `npu-bf16out` | none (bf16 acc) | - | fp8 inputs + bf16 accumulation only |
| `npu-ideal` | OCP: saturate 448, keep subnormals | OCP | what the RTL should do |
| `npu-rtl` | **as built**: 480-band -> NaN, no subnormals | FP8Unpack (NaN -> 0) | the bug |
| `npu-rtl-nanprop` | as built | OCP (NaN propagates in bf16 ops) | worst case |

Append `-fast` to use the tensor-core IPT approximation (fp32 matmul per 32-chunk, bf16 between
chunks): about 65x faster. `test_emu.py` shows it bit-identical on random data, but inside the
model it diverges a little once errors compound (see results).

## Scale policies (these decide how often the bug fires)
All scales are powers of two (E8M0), so applying and removing them is exact.
- `mx` (OCP-MX shared exponent): group max lands in [256, 512). Values that pop in (464, 496)
  hit the NaN band. **Default for the pop.**
- `safe`: group max lands in (224, 448]. Never clips and never reaches the NaN band. Only the
  FTZ part of the bug can show.
- `unit`: 2^0, no scaling. Whether the bug fires depends on raw activation magnitudes.

Pop granularity: `tile` (per row x 32-column block = one PE-array pop, default), `row`, `tensor`.
Inputs and weights default to `safe`.

## Bug-event counters
On every pop, both converters run on the same bf16 accumulator, and the counters tally `nan`
(RTL 0x7f/0xff), `ftz` (RTL 0 where ideal keeps a subnormal), `sign0`, `sat` (both clip), and
`other`. `other` must be 0, and has been in every run so far.

## MVP results (2026-11-27)
Setup: TinyLlama-1.1B 3T base, WikiText-2 test, 2 windows of 128 tokens (254 scored tokens).
Inputs and weights use `safe` scales; pop granularity is `tile`. The bf16 reference is
bit-identical to HF eager (max |Δlogit| = 0). JSONs are in `results/`, logs in `logs/`.

| pop scale | config | IPT | PPL | KL(bf16‖x) | top-1 | RTL NaN-band (% of pops) | RTL FTZ (% of pops) |
|---|---|---|---|---|---|---|---|
| – | bf16 | – | 11.19 | 0 | 1.000 | – | – |
| – | npu-bf16out | exact | 11.57 | 0.024 | 0.906 | – | – |
| **mx** | npu-ideal | exact | 12.71 | 0.088 | 0.827 | (0.38 would fire) | – |
| **mx** | **npu-rtl** | exact | **213.0** | 2.907 | 0.283 | **0.37** | 0.008 |
| **mx** | npu-rtl-nanprop | exact | 32000 (= vocab) | 7.787 | 0.000 | fires in layer 0 only, then everything is NaN | – |
| safe | npu-ideal | exact | 12.14 | 0.057 | 0.835 | 0 | – |
| safe | npu-rtl | exact | 11.51 | 0.061 | 0.846 | 0 | 0.009 |
| unit | npu-ideal | fast | 11.54 | 0.061 | 0.839 | 0 | – |
| unit | **npu-rtl** | fast | **46.3** | 1.464 | 0.433 | 0 | **13.4** |

Readings:
- **The NaN band is catastrophic under MX-style pop scales.** About 0.37% of pops land in
  (464, 496), evenly across all 22 layers and all matmul types. That is a property of the
  [256, 512) scale window, not of the data. Each hit is a block maximum, and FP8Unpack turns it
  into 0.
- **With `nanprop`, PPL lands exactly at the vocab size, not at NaN.** NaN enters the bf16
  residual stream, and RMSNorm spreads it to the whole row. FP8Pack then maps NaN inputs to 0, so
  lm_head emits all-zero logits, which is a uniform distribution.
- **With no output scaling (`unit`), the FTZ half of the bug dominates.** 13% of pops are values
  below 2^-6 that RTL flushes (o_proj 46%, P·V 42%, down 37%).
- **Scaling the pop group max into ≤ 448 (`safe`) avoids the NaN band by construction.** The FTZ
  that remains (0.009%) is within noise: KL is 0.061 vs 0.057. The 11.51 vs 12.14 PPL gap is
  noise from scoring only 254 tokens; the decoders were checked to agree on every normal code.
  It is a candidate software workaround, **but only if the group max is known when the pop
  scale is chosen.** Both `mx` and `safe` use oracle knowledge of the accumulator. With static or
  calibrated pop scales, anything above the calibrated range can still land in (464, 496).
- **Fast vs exact IPT.** On real TinyLlama activations (layers 0/10/21 o, gate, up, down and
  lm_head), the two accumulators are ≥ 99.99% bit-identical per matmul. The mean signed
  difference is about 1e-7 with no consistent direction. A few near-cancellation elements are off
  by more ulps.
- **The model-level fast/exact gap is below noise.** Fast vs exact is 11.46 vs 11.57 for bf16out
  and 12.60 vs 12.71 for ideal, but ideal's KL goes the other way (0.109 vs 0.088). That points to
  rare differences amplified through the network (pop thresholds), not a bias. The direction is
  not established at 254 tokens.
- **PPL on 254 tokens is noisy at about ±0.5.** Use KL and top-1 for small effects until runs
  are longer.

## Phase 2 assumptions (from the chip team, 2026-11-27)
- **Model:** TinyLlama-1.1B-**Chat-v1.0** (now the default).
- **Reading popped codes:** 0x7f/0xff are read downstream as **±480**, both in the VPU and as
  VMATMUL inputs. No flush, no NaN. This is `decode=read480`, the default for `npu-rtl*`.
- **Scales:** the compiler uses **one per-tensor power-of-two scale fixed at compile time,
  usually 2^0**. These are `--in-policy/--w-policy/--pop-policy unit` (or `fixed:k`), now the
  defaults. Old MVP configs are archived in `results/mvp_base3T/`.

### Probes: 1 window x 2048 tokens, fast IPT (`results/probe_chat_*`)
| scales (in / w / pop) | bf16 | npu-bf16out | npu-ideal | npu-rtl | RTL FTZ (% of pops) |
|---|---|---|---|---|---|
| 2^0 / 2^0 / 2^0 (literal) | 5.54 | 929 | 952 | 3801 | 3.3 |
| 2^0 / per-tensor / 2^0 | 5.54 | 110 | 108 | 2704 | 3.6 |
| per-tensor* / per-tensor / 2^0 | 5.54 | 5.66 | 5.87 | **34.5** (KL 1.96) | 3.9 (o 43%, P·V 41%, down 37%) |
| per-row* / per-tensor / 2^0 | 5.54 | 5.69 | 5.83 | 32.7 | 3.9 |

\* dynamic amax, i.e. oracle calibration. A real compiler would use a calibrated static constant.

- **Literal 2^0 for everything breaks the model even without fp8 pops.** 60% of weights
  (|w| < 2^-6) and many small activations (e.g. softmax probabilities) flush to zero in
  FP8Pack/E4M3Mul. These are hardware input behaviours, not the pop bug.
- **With per-tensor compile-time input/weight scales and pop at 2^0, the baseline is healthy and
  the RTL pop bug costs about 5.9 → 34 PPL.** Almost all of that is flush-to-zero of small outputs.
- **The 480 band barely fires at pop scale 2^0** (≤ 29 hits in 3.9e9 pops). When it does, read480
  makes it harmless: 480 is closer to the true value than ideal's 448.
- **Cost:** fast IPT is about 14.6 s per 2048-token window per NPU config, peak about 8 GB on GPU 0.

## Phase 3: real Atlas quantization + GPU MXU emulation (plan revised 2026-11-29; export not started)
Sources were read at the pinned commits in `third_party/PINS` (atlas-torchao `6400f12`,
atlas-mlir `d2d0727`, atlas-npu `eee27e2`). **This supersedes the scale policies invented in
phases 1–2.** The 213 PPL and 34.5 PPL numbers came from those policies and from NaN→0 or
unit-scale assumptions. Neither is in the real pipeline, and both numbers are retired.

What the pipeline does (verified in code):
| piece | rule | where |
|---|---|---|
| weights | one exponent per 32-output-channel panel over all K, `ceil(log2(amax/448))` | atlas-torchao `algos/granularity.py` (`w=panel,rule=nc`) |
| Linear activations | one static exponent per layer, `floor(log2(amax_calib/256))` | `algos/static_calib.py` (`method=absmax`) |
| attention q/k/v | dynamic per (batch, head), `floor(log2(amax/256))` | `reference/ref_numerics.po2_scale_exp` |
| attention P | fixed `s = -8` | `static_calib p_exp=-8` |
| encode | vpack: RNE, saturate 448, 480→0x7E, flush < 2^-6 | `ref_numerics.e4m3_vpack` (= FP8Pack.scala) |
| MXU | E4M3 operands (E4M3Mul flushes subnormal codes, reads 0x7F as 480), BF16 accumulator / output | atlas-npu `MxuParams.scala` |
| readout | **`vmatpop.bf16`**, then exact exponent add of `s_a + s_w` on the BF16 word | atlas-mlir `already_quantized.restore_bf16` |
| lm_head | BF16 by default (`--lm-head bf16`), not on the MXU | atlas-torchao `exporter/head_embed.py` |

**The two error sources on the compiled path.** The pop flush and the 0x7F→0 decode are not on the
real datapath, so the `npu-rtl-unpack` and `npu-rtl-nanprop` variants are dropped.
1. **Subnormal handling.** vpack flushes `|x/2^s| < 2^-6` to zero. OCP E4M3 would keep
   `2^-10 < |x/2^s| < 2^-6` as subnormals. Every SA input goes through vpack, so this is the
   one place it happens.
2. **The 480 code.** It can only reach the SA through `vmatpop.fp8`. atlas-torchao's own cost
   model, `chip/hw_cost.classify_linears` plus `rescale_plan`, run on a TinyLlama layer, says:
   - only `v_proj`→PV and PV→`o_proj` feed an FP8 matmul operand directly;
   - neither may use `vmatpop.fp8`: for `v_proj` the "consumer operand scale is dynamic", and for
     PV the "activation scale is not static (per_head)".

   So on compiled TinyLlama the 480 code is never popped. It is counted as a would-be event at
   those two sites (below). The 480 band does occur at vpack, where it is clamped to 448 as
   designed.

Gates:
| gate | status |
|---|---|
| G1 bf16 harness ≡ HF eager (max abs logit diff 0) | done (phase 1) |
| G2 our vpack ≡ atlas `e4m3_vpack`, all 2^16 BF16 × 255 shifts | **pass, 0 mismatches** (`test_atlas_gate.py`) |
| G2 our pop converter ≡ atlas `output_conv_stage(OUT_E4M3)` | **pass on all finite inputs**; ±Inf differs at 16 extreme shifts (atlas sanitizes Inf to max finite first) |
| G3 counters ≡ converter ground truth, exhaustive at 4 exponents | **pass** (`test_counters.py`) |
| G4 bundle loader + framework accumulation reproduces atlas-torchao's own PPL/logits on identical `mxq` windows | after export |
| G5 exact IPT ≡ atlas `accum_torch` IPT bit for bit on captured TinyLlama operands | after export |
| G6 atlas `reference_hw --mxu ipt` vs our exact path, small subset | after export |
| G7 would-be `pop480` at `v_proj` and PV equals `clamp480` at the consumer's vpack (PV's v operand, o_proj's input); exact because the restore is an exponent add | after export |
| G8 A2 with a 448-clamping pop ≡ P0 bit for bit (pop and vpack differ only at 0x7F) | after export |

Counters (`sa_counters.py`), per matmul kind and in total, written to every result JSON:
- **SA work:** matmul calls, MACs, 32×32 output tiles, 32×32×32 K-passes (utilization is
  MACs / (passes·32³)), and per token. qk/pv count the full T×T score matrix (no causal tile
  skipping). For scale: the 22 decoder layers do about 968M linear MACs per token, and lm_head
  (if on the SA) about 65.5M.
- **vpack:**
  - `flushed`: nonzero to 0 where OCP would keep a subnormal. This is the subnormal count.
  - `underflow`: nonzero to 0 that OCP would also round to 0.
  - `roundup`: values that rounded up to the min normal, so they are kept.
  - `clamp480`: values in (464, 496)·2^s that vpack clamps to 448.
  - `sat`: values ≥ 496·2^s.
  - Activations are counted on every call. Weights are counted once from the bundle.
- **pop480:** SA output elements, and 32×32 tiles, that would pop as 0x7F/0xFF through
  `BF16ScaleToE4M3` at `p = s_a + s_w − s_consumer`, using the actual consumer exponent (bundle, or
  the run-time per-head v scale). Defined only at `v_proj`→PV and PV→`o_proj`. These are would-be
  events on the compiled path.
- **restore:** outputs whose `2^(s_a+s_w)` restore leaves the BF16 normal range.
- Also checked: the count of 0x7F codes entering the SA, expected 0.

Study plan (fast IPT, full WikiText-2 test, `mxq` protocol, PPL + KL(bf16‖x) + top-1 with
window-bootstrap CIs, all counters):
| run | what it isolates | est. |
|---|---|---|
| export (atlas-torchao venv, pinned deps) + atlas reference PPL | the bundle and the atlas-side number | 0.5–0.75 h |
| G4–G6 | harness ≡ atlas | ~1 h |
| **P0** compiled path: bundle exponents, vpack → IPT → `vmatpop.bf16` → restore | the real chip numerics | ~0.75 h |
| A1 = P0 with OCP subnormals kept at vpack and in the MXU (fast path only) | cost of subnormal handling (P0 − A1) | ~0.75 h |
| A2 (optional, hypothetical) = P0 + forced `vmatpop.fp8` at the two direct sites, RTL pop, consumer MXU reads 0x7F as 480 (comparator is P0, by G8) | cost of the 480 code if the compiler did pop FP8 there | ~0.75 h |
| A3 (optional) = `--lm-head fp8` export, lm_head on the SA | lm_head exposure | ~0.75 h |
| exact-IPT P0 on 4 × 512 tokens vs fast | fast-path fidelity | ~0.75 h |

Fast-path requirements, before A1 or A2 run (`npu_fp8_matmul(exact=False)` decodes with
`e4m3_to_bf16`, which maps 0x7F to 0 and subnormals to 0):
- **A2** needs a fast-path decode that maps 0x7F/0xFF to ±480, as E4M3Mul does. Without it, A2-fast
  silently becomes the dropped pop-to-0 variant.
- **A1** needs a decode that keeps subnormals. Its encoder must equal vpack bit for bit everywhere
  except |x/2^s| < 2^-6. `ideal_e4m3` is not that encoder: it sends NaN to 0x7F, where vpack sends
  it to 0. Only then does P0 − A1 isolate subnormal handling.

Open decisions. Nothing big runs until they are settled.
- **Recipe:** the named `atlas_v1_awq_tile_static` (AWQ+GPTQ actorder, panel weights, static
  calibration), or the scale rules alone
  (`granularity:w=panel,a=defer,attn=defer,rows=32,rule=nc+static_calib`).
- **lm_head:** BF16 (pipeline default, off the SA) or FP8 on the SA.
- **Calibration:** the bundle the chip actually ran, if it exists. Otherwise atlas default
  (16 × 2048 WikiText-2 train, `--calib-seed 1234`, absmax) or the chip run's settings.

## Run
```bash
./fetch_third_party.sh          # clones the Atlas repos at third_party/PINS (needed by the gates)
source env.sh
python test_emu.py
python test_atlas_gate.py       # vpack / pop converters vs atlas-torchao, exhaustive
python test_counters.py
```
Phase 1–2 harness (invented scales, history only):
`python run_ppl.py --seq-len 128 --n-windows 2 --configs bf16,npu-bf16out,npu-ideal,npu-rtl --out results/x.json`.
Cost on one A6000: exact IPT is about 79 s per 128-token window per config; `-fast` takes about 1.2 s.
