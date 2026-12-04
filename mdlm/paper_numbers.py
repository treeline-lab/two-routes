"""Regenerate every number in the paper from runs/**/metrics.json.

Prints the headline paired test and writes the result tables the paper
\\inputs (tmlr_source/generated_*.tex). Captions stay in those fragments
so a results change cannot leave a hand-copied cell behind. Predictions
(tab:pred) and architecture sizes (tab:sizes) stay in the driver.

    uv run python -m mdlm.paper_numbers
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from mdlm.aggregate import DEFAULT_RUNS_ROOT, load_rows

SEEDS = (1337, 1338, 1339, 1340, 1341)
GATE_VAL = 0.99
COUNTING_TASKS = ("parity", "mod_3_count_a", "mod_5_count_a")
SUFFIX = ("ends_with_1", "ends_with_10", "ends_with_101", "ends_with_1010",
          "ends_with_1000", "ends_with_10101", "ends_with_10010")
SINK = ("no_three_zeros", "no_two_consecutive_ones", "contains_0010")
PREFIX = ("starts_with_101", "starts_with_1010", "pos2_is_one")
GEOM_TASKS = SUFFIX + SINK + PREFIX
AB_TASKS = (
    "ends_with_1", "ends_with_101", "ends_with_1010", "ends_with_1000",
    "ends_with_10010", "starts_with_101", "starts_with_1010", "pos2_is_one",
)
APERIODIC = {"ends_with_1000", "ends_with_10010"}
NOPE_TASKS = (
    ("starts_with_101", "prefix"),
    ("starts_with_1010", "prefix"),
    ("pos2_is_one", "prefix"),
    ("ends_with_1", "suffix"),
    ("no_three_zeros", "sink"),
)
LARGE_TASKS = (
    ("ends_with_101", "suf"),
    ("starts_with_101", "pre"),
    ("pos2_is_one", "pre"),
    ("no_three_zeros", "sink"),
)
BUDGET_TASKS = (
    ("ends_with_101", "suf"),
    ("starts_with_101", "pre"),
    ("starts_with_1010", "pre"),
    ("pos2_is_one", "pre"),
)
SEEDS_EXTENDED = tuple(range(1337, 1347))
CLS = {t: "suf" for t in SUFFIX}
CLS.update({t: "sink" for t in SINK})
CLS.update({t: "pre" for t in PREFIX})
TMLR = Path(__file__).resolve().parent.parent / "tmlr_source"
PROBE_JSON = Path(__file__).resolve().parent.parent / "analysis" / "probe_results.json"
LATCH_JSON = Path(__file__).resolve().parent.parent / "analysis" / "latch_probe_results.json"
PATCH_JSON = Path(__file__).resolve().parent.parent / "analysis" / "latch_mechanism_results.json"
TASKSTATS_JSON = Path(__file__).resolve().parent.parent / "analysis" / "task_stats_results.json"


def binom_p(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    k = min(k, n - k)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n)


def mean(vs):
    return sum(vs) / len(vs)


def pool(rows, **kw):
    sel = [r for r in rows if all(r[k] == v if not isinstance(v, tuple) else r[k] in v
                                  for k, v in kw.items())]
    return sel


def fmt(v):
    return f"{v:.2f}"


def main():
    rows = [r for r in load_rows(DEFAULT_RUNS_ROOT) if r["seed"] in SEEDS]
    # geometry grid: single-step label-only recognition
    geom = [r for r in rows if r["mask"] == "label_only" and r["k"] == 0 and r["udepth"] == 0
            and r["task"] in GEOM_TASKS]
    main_sizes = [r for r in geom if r["size"] != "large"]
    large = [r for r in geom if r["size"] == "large"]

    # ---------- headline paired test ----------
    def pairs(rs, pes):
        idx = defaultdict(dict)
        for r in rs:
            if r["pe"] in pes and r["label_pos"] == "append":
                key = (r["task"], r["size"], r["pe"], r["seed"])
                assert r["arch"] not in idx[key], f"duplicate run for {key}"
                idx[key][r["arch"]] = r
        return {k: d for k, d in idx.items() if "ar" in d and "mdlm" in d}

    def sign_test(prs, tag):
        vals = [d["mdlm"]["long"] - d["ar"]["long"] for d in prs.values()]
        n = len(vals)
        m = mean(vals)
        sd = (sum((v - m) ** 2 for v in vals) / n) ** 0.5
        mw = sum(1 for v in vals if v > 0.05)
        aw = sum(1 for v in vals if v < -0.05)
        p = binom_p(mw, mw + aw)
        print(f"{tag}: n={n} mean={m:+.3f} sd={sd:.3f} decisive={mw+aw} "
              f"AR wins {aw} vs MDLM {mw}, p={p:.1e}")
        return prs

    print("=== HEADLINE (paired MDLM-AR, test-long, append) ===")
    fair = sign_test(pairs(main_sizes, ("rope", "learned")), "fair PEs (rope+learned)")
    sign_test(pairs(main_sizes, ("rope", "learned", "nope")), "+NoPE (reported with gate caveat)")
    gated = {k: d for k, d in fair.items()
             if d["ar"]["val"] >= GATE_VAL and d["mdlm"]["val"] >= GATE_VAL}
    sign_test(gated, "fair PEs, both pass ID gate (val>=0.99)")

    # per-class / per-task means over the fair pairs
    bytask = defaultdict(list)
    for (task, *_), d in fair.items():
        bytask[task].append(d["mdlm"]["long"] - d["ar"]["long"])
    sink_vals = [v for t in SINK for v in bytask[t]]
    suffix_vals = [v for t in SUFFIX for v in bytask[t]]
    print(f"suffix class mean {mean(suffix_vals):+.3f} (n={len(suffix_vals)}); "
          f"sink class mean {mean(sink_vals):+.3f} (n={len(sink_vals)})")
    for t in PREFIX:
        print(f"  prefix mean {t}: {mean(bytask[t]):+.3f} (n={len(bytask[t])})")
    print(f"largest task-mean MDLM advantage: "
          f"{max((mean(vs), t) for t, vs in bytask.items())[1]} "
          f"{max(mean(vs) for vs in bytask.values()):+.3f}")

    # ---------- robustness: ten seeds and the 20x budget ----------
    # The extension grid (s1340-s1346) lives in runs_ext/ and supersedes the
    # partial 1340/1341 gate-task cells in runs/; the budget rerun is runs_long/.
    print("\n=== ROBUSTNESS (10-seed extension; 20x budget) ===")
    ext = [r for r in load_rows(DEFAULT_RUNS_ROOT) if r["seed"] in (1337, 1338, 1339)]
    ext += load_rows(DEFAULT_RUNS_ROOT.parent / "runs_ext")
    ext = [r for r in ext if r["mask"] == "label_only" and r["k"] == 0 and r["udepth"] == 0
           and r["task"] in GEOM_TASKS and r["size"] != "large"
           and r["seed"] in SEEDS_EXTENDED]
    ext_fair = sign_test(pairs(ext, ("rope", "learned")), "10-seed fair PEs")
    ext_gated = {k: d for k, d in ext_fair.items()
                 if d["ar"]["val"] >= GATE_VAL and d["mdlm"]["val"] >= GATE_VAL}
    sign_test(ext_gated, "10-seed fair PEs, gated")

    budget = load_rows(DEFAULT_RUNS_ROOT.parent / "runs_long")
    print(f"budget rerun: {len(budget)} runs (50000 iters, early stop off)")
    print("tab:budget (task, per pe: AR-app / MDLM-app / MDLM-pre):")
    for t, _cls in BUDGET_TASKS:
        cells = []
        for pe in ("rope", "learned"):
            for arch, lp in (("ar", "append"), ("mdlm", "append"), ("mdlm", "prepend")):
                rs = pool(budget, task=t, pe=pe, arch=arch, label_pos=lp)
                cells.append(fmt(mean([r["long"] for r in rs])))
        print(f"  {t:18} rope {'/'.join(cells[:3])}  learned {'/'.join(cells[3:])}")

    # ---------- NoPE ----------
    print("\n=== NOPE (append, main sizes) ===")
    np_pairs = pairs(main_sizes, ("nope",))
    advs = {t: [] for t in GEOM_TASKS}
    for (task, *_), d in np_pairs.items():
        advs[task].append(d["ar"]["long"] - d["mdlm"]["long"])
    all_adv = [v for vs in advs.values() for v in vs]
    print(f"pairs n={len(all_adv)}, mean AR-MDLM advantage {mean(all_adv):+.3f}; "
          f"prefix means: " + ", ".join(f"{t} {mean(advs[t]):+.2f}" for t in PREFIX))
    mdlm_nope = pool(main_sizes, pe="nope", arch="mdlm", label_pos="append")
    n_pass = sum(1 for r in mdlm_nope if r["val"] >= GATE_VAL)
    print(f"MDLM-NoPE ID gate: {n_pass}/{len(mdlm_nope)} cells val>=0.99, "
          f"mean val {mean([r['val'] for r in mdlm_nope]):.2f}")
    print("tab:nope (task, AR val/long, MDLM val/long):")
    for t in ("starts_with_101", "starts_with_1010", "pos2_is_one", "ends_with_1", "no_three_zeros"):
        ar = pool(main_sizes, task=t, pe="nope", arch="ar", label_pos="append")
        md = pool(main_sizes, task=t, pe="nope", arch="mdlm", label_pos="append")
        print(f"  {t:18} AR {fmt(mean([r['val'] for r in ar]))}/{fmt(mean([r['long'] for r in ar]))}"
              f"   MDLM {fmt(mean([r['val'] for r in md]))}/{fmt(mean([r['long'] for r in md]))}")

    # ---------- tab:results ----------
    print("\n=== TAB:RESULTS (pooled test-long, main sizes) ===")
    print(f"{'task':26} rope: AR-app MDLM-app MDLM-pre   learned: AR-app MDLM-app MDLM-pre")
    for t in GEOM_TASKS:
        cells = []
        for pe in ("rope", "learned"):
            for arch, lp in (("ar", "append"), ("mdlm", "append"), ("mdlm", "prepend")):
                rs = pool(main_sizes, task=t, pe=pe, arch=arch, label_pos=lp)
                cells.append(fmt(mean([r["long"] for r in rs])) if rs else "  - ")
        print(f"{t:26} {cells[0]:6} {cells[1]:8} {cells[2]:8}   {cells[3]:6} {cells[4]:8} {cells[5]:8}")

    # ID-gate exceptions on the fair grid
    fair_cells = [r for r in main_sizes if r["pe"] in ("rope", "learned") and r["label_pos"] == "append"]
    bad = defaultdict(int)
    for r in fair_cells:
        if r["val"] < GATE_VAL:
            bad[(r["task"], r["pe"], r["arch"])] += 1
    print("fair-grid append cells below gate:", dict(bad))

    # ---------- tab:ab ----------
    print("\n=== TAB:AB (RoPE, pooled test-long) ===")
    for t in SUFFIX + PREFIX:
        app = pool(main_sizes, task=t, pe="rope", arch="mdlm", label_pos="append")
        pre = pool(main_sizes, task=t, pe="rope", arch="mdlm", label_pos="prepend")
        if app and pre:
            print(f"  {t:18} append {fmt(mean([r['long'] for r in app]))}  "
                  f"prepend {fmt(mean([r['long'] for r in pre]))}")

    # ---------- tab:large ----------
    print("\n=== TAB:LARGE (test-long, mean over 3 seeds) ===")
    for t in ("ends_with_101", "starts_with_101", "pos2_is_one", "no_three_zeros"):
        cells = []
        for pe in ("rope", "learned"):
            for arch, lp in (("ar", "append"), ("mdlm", "append"), ("mdlm", "prepend")):
                rs = pool(large, task=t, pe=pe, arch=arch, label_pos=lp)
                cells.append(fmt(mean([r["long"] for r in rs])) if rs else "  - ")
        print(f"  {t:18} rope {cells[0]}/{cells[1]}/{cells[2]}  learned {cells[3]}/{cells[4]}/{cells[5]}")

    # ---------- counting ----------
    print("\n=== COUNTING (looped, dense; canonical = small + large block) ===")
    counting = [r for r in rows if r["k"] > 0 and r["udepth"] == 0 and r["width"] == 0
                and r["task"] in COUNTING_TASKS]
    sizes = sorted({r["size"] for r in counting})
    n_small = len([r for r in counting if r["size"] == "small"])
    print(f"cells: {len(counting)} total ({n_small} small sweep + "
          f"{len(counting) - n_small} large-block check); sizes present: {sizes}")
    for task in COUNTING_TASKS:
        for pe in ("rope", "nope"):
            ks = sorted({r["k"] for r in pool(counting, task=task, pe=pe, size="small")})
            vals = [fmt(mean([r["val"] for r in pool(counting, task=task, pe=pe, size="small", k=k)]))
                    for k in ks]
            longs = [fmt(mean([r["long"] for r in pool(counting, task=task, pe=pe, size="small", k=k)]))
                     for k in ks]
            print(f"  {task:14} {pe:5} k={ks} val={vals} long={longs}")

    print("tab:controls (parity, val/long by D):")
    for tag, sel in (
        ("weight-tied looped", lambda r: r["task"] == "parity" and r["k"] > 0 and r["width"] == 0
                                          and r["udepth"] == 0 and r["size"] == "small" and r["pe"] == "rope"),
        ("untied D-stack", lambda r: r["task"] == "parity" and r["udepth"] > 0),
        ("param-matched loop", lambda r: r["task"] == "parity" and r["width"] > 0),
        ("looped large block", lambda r: r["task"] == "parity" and r["k"] > 0 and r["size"] == "large"),
    ):
        rs = [r for r in rows if sel(r)]
        Ds = sorted({r["udepth"] or r["k"] for r in rs})
        cells = []
        for D in Ds:
            ds = [r for r in rs if (r["udepth"] or r["k"]) == D]
            cells.append(f"{mean([r['val'] for r in ds]):.2f}/{mean([r['long'] for r in ds]):.2f}")
        print(f"  {tag:20} D={Ds}: {cells}")

    # ---------- inline audit numbers ----------
    print("\n=== TAB:AUDIT / inline ===")
    for arch in ("ar", "mdlm"):
        by_size = [fmt(mean([r["long"] for r in pool(main_sizes, task="pos2_is_one", pe="rope",
                                                     arch=arch, label_pos="append", size=s)]))
                   for s in ("small", "medium", "deeper")]
        print(f"pos2_is_one/rope {arch}-append by size: {'/'.join(by_size)}")

    gen = [r for r in rows if r["mask"] == "mdlm" and r["k"] == 0]
    for t, lp in (("ends_with_101", "append"), ("starts_with_101", "prepend"), ("pos2_is_one", "prepend")):
        g = pool(gen, task=t, pe="rope", label_pos=lp)
        lo = pool(main_sizes, task=t, pe="rope", arch="mdlm", label_pos=lp)
        print(f"generation {t}/rope-{lp}: mdlm-mask {fmt(mean([r['long'] for r in g]))} "
              f"vs label-only {fmt(mean([r['long'] for r in lo]))} (n={len(g)})")
    gv = [r["val"] for r in gen]
    print(f"generation-framing val: mean {mean(gv):.2f} min {min(gv):.2f}")

    for t in ("ends_with_1010", "ends_with_1000"):
        ar = pool(main_sizes, task=t, pe="rope", arch="ar", label_pos="append", size="small")
        md = pool(main_sizes, task=t, pe="rope", arch="mdlm", label_pos="append", size="small")
        print(f"periodicity {t} small/rope append AR/MDLM: "
              f"{fmt(mean([r['long'] for r in ar]))}/{fmt(mean([r['long'] for r in md]))}")

    print("probed-model behavior (test-long, measured on the probed checkpoints):")
    for r in json.loads(PROBE_JSON.read_text())["geometry"]:
        print(f"  {r['task']:16} {r['config']:18} {r['behavior_test_long']:.3f}")

    write_tables(rows, main_sizes, large, budget)


def _task(name):
    return r"\task{" + name.replace("_", r"\_") + "}"


def _bold(s):
    return r"\textbf{" + s + "}"


def _write(name, body):
    path = TMLR / name
    path.write_text("% generated by mdlm.paper_numbers; do not edit\n" + body + "\n")
    print(f"wrote {path}")


def _block(lines):
    return "\n".join(lines) + "\n"


def write_tables(rows, main_sizes, large, budget):
    # tab:nope + tab:ab sit in one float
    nope_rows = []
    for t, cls in NOPE_TASKS:
        ar = pool(main_sizes, task=t, pe="nope", arch="ar", label_pos="append")
        md = pool(main_sizes, task=t, pe="nope", arch="mdlm", label_pos="append")
        ar_long = fmt(mean([r["long"] for r in ar]))
        if cls == "prefix":
            ar_long = _bold(ar_long)
        nope_rows.append(
            f"{_task(t)} & {cls} & {fmt(mean([r['val'] for r in ar]))} & {ar_long} & "
            f"{fmt(mean([r['val'] for r in md]))} & {fmt(mean([r['long'] for r in md]))} \\\\"
        )
    ab_rows = []
    for t in AB_TASKS:
        app = pool(main_sizes, task=t, pe="rope", arch="mdlm", label_pos="append")
        pre = pool(main_sizes, task=t, pe="rope", arch="mdlm", label_pos="prepend")
        a = fmt(mean([r["long"] for r in app]))
        b = fmt(mean([r["long"] for r in pre]))
        cls = "prefix" if t in PREFIX else "suffix"
        if t not in APERIODIC:
            if float(a) >= float(b):
                a = _bold(a)
            else:
                b = _bold(b)
        ab_rows.append(f"{_task(t)} & {cls} & {a} & {b} \\\\")
    _write("generated_tab_nope_ab.tex", r"""
\begin{table}[t]
\centering\small
\begin{minipage}[t]{0.46\textwidth}
\centering\setlength{\tabcolsep}{4.5pt}
\caption{NoPE (pooled): in-distribution val / test-long. \mdlm-NoPE fails the ID gate everywhere (val $\ll$ 0.99), so the column is a trainability contrast rather than a gated OOD comparison; AR-NoPE fits the prefix tasks and length-generalizes. Bold marks AR test-long on the prefix tasks, where the causal-mask latch is isolated.}
\label{tab:nope}
\begin{tabular}{@{}llcccc@{}}
\toprule
 & & \multicolumn{2}{c}{AR} & \multicolumn{2}{c}{\mdlm} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
task & class & val & long & val & long \\
\midrule
""" + _block(nope_rows) + r"""
\bottomrule
\end{tabular}
\end{minipage}\hfill
\begin{minipage}[t]{0.5\textwidth}
\centering
\caption{A/B (readout-adjacency) under RoPE, test-long (pooled). Both columns are \mdlm: AR has no prepend readout (\S\ref{sec:setup}), so the A/B comparison is \mdlm-only. The contrast flips sign between suffix and prefix. Bold marks the higher accuracy except on the aperiodic suffixes, where the contrast is small and the cells are left unbolded.}
\label{tab:ab}
\begin{tabular}{@{}llcc@{}}
\toprule
task & class & append (B) & prepend (A) \\
\midrule
""" + _block(ab_rows) + r"""
\bottomrule
\end{tabular}
\end{minipage}
\end{table}
""".strip())

    ctrl_sels = (
        ("weight-tied looped", lambda r: r["task"] == "parity" and r["k"] > 0 and r["width"] == 0
                                          and r["udepth"] == 0 and r["size"] == "small" and r["pe"] == "rope"),
        ("untied $D$-stack", lambda r: r["task"] == "parity" and r["udepth"] > 0),
        ("param-matched loop", lambda r: r["task"] == "parity" and r["width"] > 0),
        (r"looped, \texttt{large} block ($d{=}384$)",
         lambda r: r["task"] == "parity" and r["k"] > 0 and r["size"] == "large"),
    )
    ctrl_lines = []
    for i, (tag, sel) in enumerate(ctrl_sels):
        if i == 3:
            ctrl_lines.append(r"\midrule")
        rs = [r for r in rows if sel(r)]
        cells = []
        for D in (1, 2, 4, 8, 16):
            ds = [r for r in rs if (r["udepth"] or r["k"]) == D]
            cells.append(f"{mean([r['val'] for r in ds]):.2f}/{mean([r['long'] for r in ds]):.2f}")
        ctrl_lines.append(tag + " & " + " & ".join(cells) + r" \\")
    _write("generated_tab_controls.tex", r"""
\begin{table}[t]
\centering\small
\caption{Counting controls on parity, cells = in-distribution val / OOD test-long. All variants acquire in-distribution with depth; none length-generalize. The last row is a scale check at the \texttt{large} block ($d_{\text{model}}{=}384$, $\sim$8$\times$ more parameters than the default block).}
\label{tab:controls}
\begin{tabular}{@{}lccccc@{}}
\toprule
variant (parity) & $D{=}1$ & $D{=}2$ & $D{=}4$ & $D{=}8$ & $D{=}16$ \\
\midrule
""" + _block(ctrl_lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""".strip())

    res_rows = []
    for t in GEOM_TASKS:
        cells = []
        for pe in ("rope", "learned"):
            for arch, lp in (("ar", "append"), ("mdlm", "append"), ("mdlm", "prepend")):
                rs = pool(main_sizes, task=t, pe=pe, arch=arch, label_pos=lp)
                vs = [r["long"] for r in rs]
                cells.append(fmt(mean(vs)) + r"{\scriptsize\,$\pm$" + f"{statistics.pstdev(vs):.2f}"[1:] + "}")
        res_rows.append(f"{_task(t)} & {CLS[t]} & " + " & ".join(cells) + r" \\")
    _write("generated_tab_results.tex", r"""
\begin{table}[h]
\centering\small\setlength{\tabcolsep}{4pt}
\caption{Test-long recognition accuracy, pooled over sizes and seeds, as mean $\pm$ standard deviation over the pooled runs. ``app''/``pre'' $=$ label appended/prepended. AR-prepend is degenerate (\S\ref{sec:setup}) and omitted. Classes: suf $=$ suffix, sink $=$ absorbing sink, pre $=$ prefix/fixed-position.}
\label{tab:results}
\begin{tabular}{@{}llcccccc@{}}
\toprule
 & & \multicolumn{3}{c}{RoPE} & \multicolumn{3}{c}{learned} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
task & cls & AR app & \mdlm{} app & \mdlm{} pre & AR app & \mdlm{} app & \mdlm{} pre \\
\midrule
""" + _block(res_rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""".strip())

    pos2_ar = [fmt(mean([r["long"] for r in pool(main_sizes, task="pos2_is_one", pe="rope",
                                                 arch="ar", label_pos="append", size=s)]))
               for s in ("small", "medium", "deeper")]
    pos2_md = [fmt(mean([r["long"] for r in pool(main_sizes, task="pos2_is_one", pe="rope",
                                                 arch="mdlm", label_pos="append", size=s)]))
               for s in ("small", "medium", "deeper")]
    gen = [r for r in rows if r["mask"] == "mdlm" and r["k"] == 0]
    gen_lines = []
    for t, lp in (("ends_with_101", "append"), ("starts_with_101", "prepend"), ("pos2_is_one", "prepend")):
        g = pool(gen, task=t, pe="rope", label_pos=lp)
        lo = pool(main_sizes, task=t, pe="rope", arch="mdlm", label_pos=lp)
        gen_lines.append(
            r"\quad " + _task(t) + f"/rope-{lp} & {fmt(mean([r['long'] for r in g]))} \\,/\\, "
            f"{fmt(mean([r['long'] for r in lo]))} \\\\"
        )
    per_lines = []
    for t, tag in (("ends_with_1010", "period-2"), ("ends_with_1000", "aperiodic")):
        ar = pool(main_sizes, task=t, pe="rope", arch="ar", label_pos="append", size="small")
        md = pool(main_sizes, task=t, pe="rope", arch="mdlm", label_pos="append", size="small")
        per_lines.append(
            r"\quad " + _task(t) + f" ({tag}) & {fmt(mean([r['long'] for r in ar]))} \\,/\\, "
            f"{fmt(mean([r['long'] for r in md]))} \\\\"
        )
    probes = {(r["task"], r["config"]): r for r in json.loads(PROBE_JSON.read_text())["geometry"]}
    beh = {key: probes[("ends_with_101", key)]["behavior_test_long"]
           for key in ("rope_append", "rope_prepend", "learned_append")}
    probe_lines = []
    for key, label in (("rope_append", "rope-append"), ("rope_prepend", "rope-prepend"),
                       ("learned_append", "learned-append")):
        dec = probes[("ends_with_101", key)]["test_long_acc"]
        probe_lines.append(
            f"\\quad {label} & {dec:.2f} \\,/\\, {beh[key]:.2f} \\\\"
        )
    _write("generated_tab_audit.tex", r"""
\begin{table}[h]
\centering\small
\caption{Per-size, generation-framing, periodicity, and probe values from \S\ref{sec:counterfree}--\S\ref{sec:probes} (test-long, pooled over seeds unless a per-size breakdown is given).}
\label{tab:audit}
\begin{tabular}{@{}ll@{}}
\toprule
quantity & value(s) \\
\midrule
""" + _task("pos2_is_one") + r"/rope, AR-append, by size (small/med/deeper) & " + " / ".join(pos2_ar) + r" \\" + "\n" +
        _task("pos2_is_one") + r"/rope, \mdlm-append, by size & " + " / ".join(pos2_md) + r" \\" + r"""
\midrule
Generation framing (mask symbols$+$label), \mdlm{} one-denoise vs.\ label-only: & \\
""" + "\n".join(gen_lines) + r"""
\midrule
Periodicity (small/rope, append), AR \,/\, \mdlm: & \\
""" + "\n".join(per_lines) + r"""
\midrule
Probe (""" + _task("ends_with_101") + r"""), OLS DFA-state decodability \,/\, behavior & \\
\quad (both columns on the probed checkpoints, small size, seeds 1337--1339): & \\
""" + _block(probe_lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""".strip())

    budget_rows = []
    for t, cls in BUDGET_TASKS:
        cells = []
        for pe in ("rope", "learned"):
            for arch, lp in (("ar", "append"), ("mdlm", "append"), ("mdlm", "prepend")):
                rs = pool(budget, task=t, pe=pe, arch=arch, label_pos=lp)
                cells.append(fmt(mean([r["long"] for r in rs])))
        budget_rows.append(f"{_task(t)} & {cls} & " + " & ".join(cells) + r" \\")
    _write("generated_tab_budget.tex", r"""
\begin{table}[h]
\centering\small
\caption{Budget control: the three prefix/fixed-position tasks and one suffix rerun for 50000 iterations with early stopping off ($20\times$ the main grid's usual 2500-iteration cap; 5 seeds, all 3 sizes), test-long. The pattern of Table~\ref{tab:results} is unchanged.}
\label{tab:budget}
\begin{tabular}{@{}llcccccc@{}}
\toprule
 & & \multicolumn{3}{c}{RoPE} & \multicolumn{3}{c}{learned} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
task & cls & AR app & \mdlm{} app & \mdlm{} pre & AR app & \mdlm{} app & \mdlm{} pre \\
\midrule
""" + _block(budget_rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""".strip())

    write_latch_table()
    write_patch_table()
    write_taskstats_table()

    large_rows = []
    for t, cls in LARGE_TASKS:
        cells = []
        for pe in ("rope", "learned"):
            for arch, lp in (("ar", "append"), ("mdlm", "append"), ("mdlm", "prepend")):
                rs = pool(large, task=t, pe=pe, arch=arch, label_pos=lp)
                cells.append(fmt(mean([r["long"] for r in rs])))
        large_rows.append(f"{_task(t)} & {cls} & " + " & ".join(cells) + r" \\")
    _write("generated_tab_large.tex", r"""
\begin{table}[h]
\centering\small
\caption{Scale check at $\sim$14.2M parameters (8 layers, $d_{\text{model}}{=}384$, 6 heads; $\sim$11$\times$ more parameters than the largest main-grid model), test-long, mean over 3 seeds. The same qualitative pattern as the $\leq$1.28M sweep, including the learned-prefix refinement (single fixed position generalizes for both; multi-symbol prefix partial for \mdlm).}
\label{tab:large}
\begin{tabular}{@{}llcccccc@{}}
\toprule
 & & \multicolumn{3}{c}{RoPE} & \multicolumn{3}{c}{learned} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
task & cls & AR app & \mdlm{} app & \mdlm{} pre & AR app & \mdlm{} app & \mdlm{} pre \\
\midrule
""" + _block(large_rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""".strip())


def write_latch_table():
    summary = json.loads(LATCH_JSON.read_text())["summary"]
    lines = []
    for task in ("pos2_is_one", "starts_with_101"):
        if lines:
            lines.append(r"\midrule")
        for arch, pe in (("ar", "rope"), ("mdlm", "rope"), ("ar", "learned"), ("mdlm", "learned")):
            s = summary[f"{task}/{arch}_small_{pe}_append_label_only"]
            ko = s["knockout_test_long"]
            att = s["readout_attention"]
            name = "AR" if arch == "ar" else r"\mdlm{}"
            lines.append(
                f"{_task(task)} & {name} {pe} & {ko['none']:.2f} & {ko['readout_to_decision']:.2f} & "
                f"{ko['only_readout_sees_decision']:.2f} & {ko['nobody_sees_decision']:.2f} & "
                f"{att['valid'][-1]:.2f} / {att['test_long'][-1]:.2f} & "
                f"{s['probe']['layer2']['65-128_refit']:.2f} \\\\"
            )
    _write("generated_tab_latch.tex", r"""
\begin{table}[t]
\centering\small
\caption{Where the readout gets a committed prefix decision (small models, append readout, mean of 5 seeds). The first four numeric columns are test-long accuracy with the model intact, with the readout unable to attend to the decisive tokens, with no other position able to attend to them, and with both cuts. Attention is the share of the readout's last-layer attention on the decisive tokens, in distribution / test-long. Probe is linear decodability of the decision at test-long positions 65--128, fit on half of those positions and scored on the other half (last layer).}
\label{tab:latch}
\begin{tabular}{@{}llcccccc@{}}
\toprule
task & model & intact & readout cut & readout only & all cut & attention & probe \\
\midrule
""" + _block(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""".strip())


def write_patch_table():
    summary = json.loads(PATCH_JSON.read_text())["summary"]
    lines = []
    for task in ("pos2_is_one", "starts_with_101"):
        if lines:
            lines.append(r"\midrule")
        for arch, pe in (("ar", "rope"), ("mdlm", "rope"), ("ar", "learned"), ("mdlm", "learned")):
            s = summary[f"{task}/{arch}_{pe}"]
            acc = s["acc"]
            cells = [acc["base"], acc["own"]]
            cells = [f"{v:.2f}" for v in cells]
            cells += [f"{acc[k]:.2f}" if k in acc else "--" for k in ("remap", "own_remap")]
            name = "AR" if arch == "ar" else r"\mdlm{}"
            lines.append(f"{_task(task)} & {name} {pe} & " + " & ".join(cells) + f" & {s['flip_follow']:.2f} \\\\")
    _write("generated_tab_patch.tex", r"""
\begin{table}[t]
\centering\small
\caption{Patching the readout's view of the decisive tokens (small models, append readout, test-long accuracy, mean of 5 seeds). Drift removed: the keys and values the readout sees at the decisive positions come from the same sample cut to 32 symbols. Offset removed: the readout gets position id 32 (RoPE only). Follow: share of predictions that match a donor with the opposite decision.}
\label{tab:patch}
\begin{tabular}{@{}llccccc@{}}
\toprule
task & model & intact & drift removed & offset removed & both & follow \\
\midrule
""" + _block(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""".strip())




def write_taskstats_table():
    res = json.loads(TASKSTATS_JSON.read_text())
    ten, main = res["ten_seed"], res["main"]

    def sg(x):
        return f"{x:+.3f}".replace("-", "$-$").replace("+", "$+$")

    def ci(v):
        return f"{sg(v['mean'])} [{sg(v['ci95'][0])}, {sg(v['ci95'][1])}]"

    lines = [f"{_task(t)} & {CLS[t]} & {ci(ten['per_task'][t])} & {ci(main['per_task'][t])} \\\\"
             for t in GEOM_TASKS]
    lines.append(r"\midrule")
    for part, name in (("all", "all 13 tasks"), ("prefix", "prefix (3)"), ("non_prefix", "other (10)")):
        lines.append(f"{name} & & {ci(ten[part])} & {ci(main[part])} \\\\")
    _write("generated_tab_taskstats.tex", r"""
\begin{table}[h]
\centering\small
\caption{Task-level uncertainty for the paired difference $\text{\mdlm}-\text{AR}$ (test-long, append, RoPE and learned, three sizes). Each entry is a mean with a 95\% bootstrap interval. Per-task rows resample seeds within the task. Summary rows weight tasks equally and resample tasks, then seeds within each task. Ten seeds: """ + str(ten["n_pairs"]) + """ pairs; main grid: """ + str(main["n_pairs"]) + r""" pairs.}
\label{tab:taskstats}
\begin{tabular}{@{}llcc@{}}
\toprule
task & cls & ten seeds & main grid \\
\midrule
""" + _block(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""".strip())


if __name__ == "__main__":
    main()
