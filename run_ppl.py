"""WikiText-2 perplexity / KL of TinyLlama with matmuls on the emulated NPU MXU FP8 datapath.

Config grammar:  <base>[@kind+kind...][-fast]
  base:
    bf16             all matmuls in plain GPU bf16 (reference; KL/top-1 are measured against it)
    npu-bf16out      MXU fp8 inputs + IPT bf16 accumulation, no fp8 pop
    npu-ideal        ... + OCP-correct pop converter (saturate 448, keep subnormals)
    npu-rtl          ... + RTL pop converter as built; 0x7f/0xff read downstream as +-480
    npu-rtl-ftz      ideal, except RTL flush-to-zero        (attribution)
    npu-rtl-band     ideal, except RTL 480 band             (attribution)
    npu-rtl-unpack   RTL pop, FP8Unpack decode (480 band -> 0)       [old MVP behaviour]
    npu-rtl-nanprop  RTL pop, OCP decode (480 band -> NaN)
  @kinds : apply the RTL-family converter only to these matmul kinds, ideal elsewhere
           (kinds: q k v o gate up down qk pv lm_head)
  -fast  : tensor-core IPT approximation instead of the bit-exact IPT

Example:
  python run_ppl.py --seq-len 128 --n-windows 2 --configs bf16,npu-ideal,npu-rtl --hf-check
"""
import argparse
import json
import math
import os
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

from npu_backend import BF16Backend, NPUBackend, STAT_FIELDS
from tinyllama_emu import EmuLlama

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

BASES = {"npu-bf16out": ("bf16", None), "npu-ideal": ("ideal", None), "npu-rtl": ("rtl", "read480"),
         "npu-rtl-ftz": ("rtl_ftz", "read480"), "npu-rtl-band": ("rtl_band", "read480"),
         "npu-rtl-unpack": ("rtl", "unpack"), "npu-rtl-nanprop": ("rtl", "ocp")}


def make_backend(name, args, wcache):
    if name == "bf16":
        return BF16Backend()
    fast = name.endswith("-fast")
    core = name[:-5] if fast else name
    kinds = None
    if "@" in core:
        core, ks = core.split("@")
        kinds = ks.split("+")
    out, decode = BASES[core]
    return NPUBackend(out=out, decode=decode, exact=not fast, in_policy=args.in_policy,
                      w_policy=args.w_policy, pop_policy=args.pop_policy, pop_group=args.pop_group,
                      k_tile=args.k_tile, weight_cache=wcache, only_kinds=kinds, name=name)


def load_windows(tok, seq_len, n_windows, split, start=0):
    from datasets import load_dataset
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    nmax = ids.numel() // seq_len
    stop = nmax if n_windows <= 0 else min(start + n_windows, nmax)
    return [ids[i * seq_len:(i + 1) * seq_len] for i in range(start, stop)], ids.numel()


def kind_of(name):
    return name.split(".", 1)[1] if "." in name else name


def agg_stats(stats):
    by_kind, total = defaultdict(lambda: dict.fromkeys(STAT_FIELDS, 0)), dict.fromkeys(STAT_FIELDS, 0)
    for name, st in stats.items():
        for f in STAT_FIELDS:
            by_kind[kind_of(name)][f] += st[f]
            total[f] += st[f]
    return total, dict(by_kind)


def bootstrap(per_win, names, B=2000, seed=0):
    """Window-level bootstrap: 95% CIs for PPL/KL/top1 and paired dPPL vs bf16 and vs npu-ideal*."""
    W = len(per_win["bf16"])
    if W < 2:
        return {}
    idx = torch.randint(0, W, (B, W), generator=torch.Generator().manual_seed(seed))

    def arr(n, k):
        return torch.tensor([w[k] for w in per_win[n]], dtype=torch.float64)

    ppl_b = {}
    for n in names:
        nt = arr(n, "ntok")[idx].sum(1)
        ppl_b[n] = torch.exp(arr(n, "nll")[idx].sum(1) / nt)

    def ci(x):
        x = x[torch.isfinite(x)]
        if x.numel() == 0:
            return [float("nan")] * 2
        return [float(torch.quantile(x, 0.025)), float(torch.quantile(x, 0.975))]

    out = {}
    for n in names:
        nt = arr(n, "ntok")[idx].sum(1)
        r = dict(ppl_ci=ci(ppl_b[n]), kl_ci=ci(arr(n, "kl")[idx].sum(1) / nt),
                 top1_ci=ci(arr(n, "top1")[idx].sum(1) / nt), dppl_vs_bf16_ci=ci(ppl_b[n] - ppl_b["bf16"]))
        ref = "npu-ideal-fast" if n.endswith("-fast") else "npu-ideal"
        if ref in ppl_b and n != ref:
            r["dppl_vs_" + ref + "_ci"] = ci(ppl_b[n] - ppl_b[ref])
        out[n] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--n-windows", type=int, default=2, help="<=0: whole split")
    ap.add_argument("--start-window", type=int, default=0)
    ap.add_argument("--split", default="test")
    ap.add_argument("--configs", default="bf16,npu-bf16out-fast,npu-ideal-fast,npu-rtl-fast")
    pol_help = ("unit | fixed:k (one per-tensor 2^k fixed at compile time) | safe | mx | "
                "safe-tensor | mx-tensor (dynamic)")
    ap.add_argument("--in-policy", default="unit", help="activation / attn-operand scale: " + pol_help)
    ap.add_argument("--w-policy", default="unit", help="weight scale: " + pol_help)
    ap.add_argument("--pop-policy", default="unit",
                    help="pop scale: unit | fixed:k (fp8 output = true value * 2^k) | safe | mx")
    ap.add_argument("--pop-group", default="tensor", choices=["tile", "row", "tensor"],
                    help="granularity for dynamic pop policies")
    ap.add_argument("--k-tile", type=int, default=32)
    ap.add_argument("--hf-check", action="store_true", help="compare bf16 backend to HF eager on window 0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                              attn_implementation="eager").to(dev).eval()
    model = EmuLlama(hf)
    windows, ntok_split = load_windows(tok, args.seq_len, args.n_windows, args.split, args.start_window)
    pol = (f"in={args.in_policy} w={args.w_policy} pop={args.pop_policy}/{args.pop_group} "
           f"k_tile={args.k_tile}")
    print(f"model {args.model} | wikitext-2 {args.split}: {ntok_split} tokens, using {len(windows)} "
          f"x {args.seq_len} from window {args.start_window} | scales {pol} | "
          f"GPU free {torch.cuda.mem_get_info()[0]/2**30:.1f} GB", flush=True)

    names = ["bf16"] + [n for n in args.configs.split(",") if n and n != "bf16"]
    wcache = {}
    backends = {n: make_backend(n, args, wcache) for n in names}
    per_win = {n: [] for n in names}
    hf_check = None
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()

    def summarize(final):
        res = dict(args=vars(args), n_windows=len(per_win["bf16"]), hf_check=hf_check, final=final,
                   wall_s=time.time() - t_start, peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30,
                   configs={})
        for n in names:
            pw = per_win[n]
            nll = sum(w["nll"] for w in pw)
            nt = sum(w["ntok"] for w in pw) or 1
            total, by_kind = agg_stats(backends[n].stats_summary())
            res["configs"][n] = dict(
                ppl=math.exp(nll / nt) if math.isfinite(nll) else float("nan"),
                mean_kl=sum(w["kl"] for w in pw) / nt, top1_agree=sum(w["top1"] for w in pw) / nt,
                nan_tokens=sum(w["nan_tok"] for w in pw), ntok=nt,
                secs_per_window=sum(w["secs"] for w in pw) / max(len(pw), 1),
                backend=getattr(backends[n], "describe", lambda: {"name": "bf16"})(),
                pop_stats_total=total, pop_stats_by_kind=by_kind,
                pop_stats_by_matmul=backends[n].stats_summary(), per_window=pw)
        if final:
            res["bootstrap"] = bootstrap(per_win, names)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        return res

    for wi, w in enumerate(windows):
        ids = w[None].to(dev)
        tgt = ids[0, 1:]
        ref_lp = None
        line = []
        for n in names:
            torch.cuda.synchronize()
            t0 = time.time()
            logits = model.forward(ids, backends[n])[0, :-1].float()
            torch.cuda.synchronize()
            dt = time.time() - t0
            lp = F.log_softmax(logits, -1)
            del logits
            tok_nll = -lp.gather(1, tgt[:, None])[:, 0]
            rec = dict(nll=float(tok_nll.double().sum()), ntok=tgt.numel(),
                       nan_tok=int((~torch.isfinite(tok_nll)).sum()), secs=dt)
            if n == "bf16":
                ref_lp = lp
                rec["kl"] = 0.0
                if args.hf_check and wi == 0:
                    with torch.no_grad():
                        hl = hf(ids).logits[0, :-1].float()
                    hlp = F.log_softmax(hl, -1)
                    hf_check = dict(max_abs_logp_diff=float((hlp - lp).abs().max()),
                                    hf_nll=float(-hlp.gather(1, tgt[:, None]).mean()),
                                    emu_nll=float(tok_nll.mean()),
                                    top1_agree=float((hl.argmax(-1) == lp.argmax(-1)).float().mean()))
                    del hl, hlp
                    print(f"  HF check: {hf_check}", flush=True)
            else:
                rec["kl"] = float((ref_lp.exp() * (ref_lp - lp)).sum(-1).double().sum())
            rec["top1"] = int((lp.argmax(-1) == ref_lp.argmax(-1)).sum())
            per_win[n].append(rec)
            line.append(f"{n} {rec['nll']/rec['ntok']:.3f}/{rec['kl']/rec['ntok']:.3f} ({dt:.0f}s)")
        print(f"  win {wi+1}/{len(windows)} nll/kl: " + " | ".join(line), flush=True)
        summarize(final=False)

    res = summarize(final=True)
    bs = res.get("bootstrap", {})
    print(f"\nscales: {pol} | {res['n_windows']} windows x {args.seq_len} | wall {res['wall_s']/60:.1f} min | "
          f"peak mem {res['peak_mem_gb']:.1f} GB")
    print(f"{'config':26s} {'ppl':>9s} {'95% CI':>19s} {'KL(bf16||x)':>11s} {'top1':>6s} {'nanTok':>6s} "
          f"{'s/win':>6s} | {'pops':>11s} {'480band':>9s} {'ftz %':>7s} {'sat':>8s} {'other':>5s}")
    for n in names:
        c = res["configs"][n]
        st = c["pop_stats_total"]
        ci = bs.get(n, {}).get("ppl_ci", [float("nan")] * 2)
        ftzp = st["ftz"] / st["n"] * 100 if st["n"] else 0.0
        print(f"{n:26s} {c['ppl']:9.3f} [{ci[0]:8.3f},{ci[1]:8.3f}] {c['mean_kl']:11.4f} {c['top1_agree']:6.3f} "
              f"{c['nan_tokens']:6d} {c['secs_per_window']:6.1f} | {st['n']:11d} {st['band']:9d} {ftzp:7.3f} "
              f"{st['sat']:8d} {st['other']:5d}")
    for n in names:
        _, by_kind = agg_stats(backends[n].stats_summary())
        if by_kind and n.startswith("npu-rtl") and "@" not in n:
            print(f"\n{n} pop events by matmul kind (summed over layers):")
            for k, st in sorted(by_kind.items(), key=lambda kv: -kv[1]["ftz"]):
                print(f"  {k:8s} pops {st['n']:11d}  480band {st['band']:7d}  ftz {st['ftz']:9d} "
                      f"({st['ftz']/max(st['n'],1)*100:6.3f}%)  sat {st['sat']:7d}  other {st['other']}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
