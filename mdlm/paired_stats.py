"""Turn the universal negative "MDLM never beats AR" into a paired distribution +
sign test. For every matched (task, pe, size, seed) cell we
compute the paired difference MDLM_append - AR_append at test-long, then report the
distribution and a two-sided sign test against 'MDLM no different from AR'.

Default filters reproduce the paper's headline exactly: the main-grid sizes
(small/medium/deeper; `large` is a separate scale check, --include-large adds it),
the registered seeds 1337-1341, and the fair PEs (rope+learned). With the repo's
runs/ tree this prints n=250. --gated additionally restricts to pairs where both
models pass the in-distribution gate (val >= 0.99), the robustness check quoted
in the paper.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict

from mdlm.aggregate import DEFAULT_RUNS_ROOT, load_rows

SEEDS = (1337, 1338, 1339, 1340, 1341)
SEEDS_EXTENDED = tuple(range(1337, 1347))
GATE_VAL = 0.99


def _binom_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided sign-test p-value (prob of >= as-extreme split under p=0.5)."""
    if n == 0:
        return 1.0
    def cum(lo, hi):
        return sum(math.comb(n, i) for i in range(lo, hi + 1)) / 2 ** n
    k = min(k, n - k)
    return min(1.0, 2 * cum(0, k))


def _pairs_for(rows, pes, gated=False):
    idx: dict[tuple, dict] = defaultdict(dict)
    for r in rows:
        if r["pe"] not in pes:
            continue
        key = (r["task"], r["size"], r["pe"], r["seed"])
        if r["arch"] in idx[key]:
            raise SystemExit(
                f"duplicate run for {key} arch={r['arch']}: runs/ contains two runs of the "
                "same cell (stale copies belong in runs_attic/, see its README)"
            )
        idx[key][r["arch"]] = r
    pairs = {k: d for k, d in idx.items() if "ar" in d and "mdlm" in d}
    if gated:
        pairs = {k: d for k, d in pairs.items()
                 if d["ar"]["val"] >= GATE_VAL and d["mdlm"]["val"] >= GATE_VAL}
    return [(k, d["mdlm"]["long"] - d["ar"]["long"]) for k, d in pairs.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-large", action="store_true",
                    help="include the `large` scale-check runs (paper excludes them; footnote 1)")
    ap.add_argument("--gated", action="store_true",
                    help="keep only pairs where both models pass the ID gate (val>=0.99)")
    ap.add_argument("--extended", action="store_true",
                    help="10-seed analysis: seeds 1337-1339 from runs/ plus the s1340-s1346 "
                         "extension pulled into runs_ext/ (which supersedes the partial "
                         "s1340/s1341 cells in runs/)")
    a = ap.parse_args()

    if a.extended:
        pool = [r for r in load_rows(DEFAULT_RUNS_ROOT) if r["seed"] in (1337, 1338, 1339)]
        pool += load_rows(DEFAULT_RUNS_ROOT.parent / "runs_ext")
        seeds = SEEDS_EXTENDED
    else:
        pool = load_rows(DEFAULT_RUNS_ROOT)
        seeds = SEEDS
    rows = [r for r in pool
            if r["label_pos"] == "append" and r["mask"] == "label_only"
            and r["k"] == 0 and r["udepth"] == 0 and r["seed"] in seeds
            and (a.include_large or r["size"] != "large")]
    fair = _pairs_for(rows, {"rope", "learned"}, gated=a.gated)
    allpe = _pairs_for(rows, {"rope", "learned", "nope"}, gated=a.gated)
    print(f"[fair PEs rope+learned] n={len(fair)}   [all PEs incl nope] n={len(allpe)}")
    diffs = fair  # primary = fair PEs (NoPE MDLM fails the ID gate; reported separately)
    if not diffs:
        print("no matched AR/MDLM append pairs found")
        return

    vals = [v for _, v in diffs]
    n = len(vals)
    mean = sum(vals) / n
    sd = (sum((v - mean) ** 2 for v in vals) / n) ** 0.5
    THRESH = 0.05  # "win" = exceed by >5 pts (≈ the base suite seed noise floor)
    mdlm_wins = sum(1 for v in vals if v > THRESH)
    ar_wins = sum(1 for v in vals if v < -THRESH)
    ties = n - mdlm_wins - ar_wins
    # sign test on non-tie pairs (|diff|>THRESH)
    nonties = mdlm_wins + ar_wins
    p = _binom_two_sided_p(mdlm_wins, nonties)

    print(f"matched AR-vs-MDLM append pairs (test-long): n={n}")
    print(f"  paired diff (MDLM - AR): mean {mean:+.3f}  sd {sd:.3f}  min {min(vals):+.3f}  max {max(vals):+.3f}")
    print(f"  win threshold |diff|>{THRESH}:  MDLM wins {mdlm_wins}   AR wins {ar_wins}   ties {ties}")
    print(f"  sign test on {nonties} decisive pairs: MDLM>{THRESH} in {mdlm_wins}/{nonties}, two-sided p={p:.2e}")
    print(f"  => MDLM exceeds AR by >{THRESH} in {mdlm_wins}/{n} cells; max MDLM advantage {max(vals):+.3f}")

    # by task class
    print("\n  mean paired diff (MDLM-AR) by task:")
    bytask: dict[str, list] = defaultdict(list)
    for (task, size, pe, seed), v in diffs:
        bytask[task].append(v)
    for task in sorted(bytask):
        vs = bytask[task]
        print(f"    {task:18} n={len(vs):2}  mean {sum(vs)/len(vs):+.3f}  max {max(vs):+.3f}")


if __name__ == "__main__":
    main()
