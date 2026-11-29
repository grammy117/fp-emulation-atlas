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

## Phase 3: real Atlas quantization + GPU MXU emulation (plan v4, 2026-11-29; no bundle yet)
Sources are read at the commits in `third_party/PINS`. **This supersedes phases 1–2.** Their scale
policies were invented, and their 213 and 34.5 PPL numbers are retired.

### Decisions
| item | decision | source |
|---|---|---|
| recipe | `atlas_v1_awq_tile_static`: AWQ + GPTQ actorder, one weight exponent per 32-channel panel, static calibrated Linear-input exponents, dynamic per-(batch, head) q/k/v, P fixed at −8 | atlas-torchao `algos/__init__.py` |
| bundle | atlas-torchao's documented flow, no custom calibration: `eval.py --modes ref_conv --export-only --algo atlas_v1_awq_tile_static --seqlen 2048 --calib-n 4` (calibration = 4 × 2048 WikiText-2 train, seed 1234), then `exporter.fx_export`, then `verify_bundle.py`. The export is a separate run because `eval.py --seqlen` also sets the calibration window length | atlas-torchao `docs/algos/tile-aware.md` |
| eval windows | atlas `mxq` protocol at 128 tokens: 256 windows from atlas's own `mxq_select` (seed 0), about 32k tokens. Windows may be batched, but q/k/v scales stay per window | atlas-torchao `loaders/ppl_protocols.py` |
| on the SA | every quantized site, on MXU1: q, k, v, o, gate, up, down, Q·Kᵀ, P·V | atlas-mlir `export_contract.py`, `docs/already-quantized-intake.md` |
| on the host | lm_head (default `--lm-head bf16`): an unquantized BF16 linear "stays on the host … it adds no MXU work". It runs as plain GPU bf16 (exact products, fp32 accumulation, BF16 out) | atlas-mlir `source_bf16_linear.py` |
| placement check | per-site status read from the bundle and checked against the export-contract rules | |

### Where the BF16 → FP8 conversion happens, and what is counted
- **Matmul output (accumulator → mreg):** `vmatpop.bf16` after every K32 step and at the end, then
  an exact 2^(s_a+s_w) restore. No FP8 here.
- **Every SA input activation (Linear inputs, q, k, v, P):** BF16 → FP8 by one of three routes.
  - VPU PACK.
  - By default when an accumulator is free, atlas-mlir's `--lower-atlas-pack-relayout`: PACK →
    unit UNPACK → BF16 accumulator push → unit **`vmatpop.fp8`** → mreg. This is the broken
    converter, on the compiled path.
  - Opt-in `--guarded-pack`: clamp to ±448·2^s → `vmatpop.fp8` at −s.
  - Both pop routes equal PACK bit for bit (`test_atlas_gate.py`: all BF16 × 255 scales). Without
    its guard, the pop differs from PACK in exactly the 30 BF16 words per scale of the (464, 496)
    band, matching atlas-mlir `docs/pack-scale-domain.md:29`.
- **Weights:** converted offline by the atlas-torchao exporter with the same encoder. Counted once.

Counters per matmul and operand (`sa_counters.to_fp8`, `read480`), in every run:
| counter | meaning | compiled path |
|---|---|---|
| `flushed` (subnormal → 0) | nonzero value that OCP E4M3 would keep as a subnormal; PACK and the pop both give 0 | nonzero, the real error |
| `raw_480` (max → 480) | value the broken pop would turn into 0x7F without the compiler's guard; equals `clamp480` | nonzero on large matmuls |
| `route_480` | 0x7F out of the emulated compiled route | 0 |
| `read480` | 0x7F/0xFF entering the SA, which E4M3Mul multiplies as ±480, and the BF16 outputs and tiles computed from one | 0 in P0, nonzero in A2 |
| also | `underflow`, `roundup`, `sat`, restore range; SA work (calls, MACs, 32×32 tiles, 32×32×32 passes, utilization, per token; Q·Kᵀ/P·V full T×T) | |

### Runs (fast IPT; PPL, KL(bf16‖x), top-1 with window-bootstrap CIs; all counters)
| run | what it measures |
|---|---|
| bf16 | reference |
| atlas-torchao `ref_conv` on the same windows | atlas's own number; gate for our harness |
| **P0** | compiled path: bundle exponents, PACK (relayout-route emulated), IPT, BF16 readout, restore. Main result |
| **A1** | P0 with subnormals kept: P0 − A1 = cost of subnormal handling |
| **A2** | P0 with the guard removed: the broken pop converts every operand directly, and 0x7F reaches the MXU as 480. A2 − P0 = cost of the 480 code |
| exact | P0 and A2 with the bit-exact IPT on 8 × 128 tokens vs fast |

Before A1 or A2 run, the fast path needs its own decodes. `npu_fp8_matmul(exact=False)` decodes 0x7F
and subnormals to 0: A2 needs 0x7F → ±480, and A1 needs subnormals kept. A1's encoder must equal
PACK bit for bit outside |x/2^s| < 2^-6.

Budget: venv ~10 min, export ~10–20 min on one GPU, harness + gates ~1 h (mostly code), each run
~5–10 min, exact check ~15 min. About 2 h of compute. One GPU, chosen by free memory at launch;
CPU threads capped at 8.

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
