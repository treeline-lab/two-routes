"""Robust multi-cell runner: runs a list of (task, arch, pe, label_pos, mask,
seed) cells in-process, isolating failures so one bad cell can't abort the batch.

Usage:
    uv run python scripts/run_cells.py --device mps --preset gate
    uv run python scripts/run_cells.py --device mps \
        --cells "ends_with_101:mdlm:rope:append:label_only:1337,ends_with_101:ar:rope:append:label_only:1337"
"""

from __future__ import annotations

import argparse
import traceback

from mdlm.train import TrainConfig, train

SEEDS5 = (1337, 1338, 1339, 1340, 1341)


def _norm(cell: tuple) -> tuple:
    """Normalize a preset/parsed cell to the 10-tuple form:
    (task, arch, pe, label_pos, mask, seed, num_loops, dense, block_width, untied_depth)."""
    cell = tuple(cell)
    if len(cell) == 6:
        return (*cell, 0, False, 0, 0)
    if len(cell) == 8:
        return (*cell, 0, 0)
    return cell


def _gate_cells() -> list[tuple]:
    """The narrow decision gate:
    - in-pipeline AR baseline vs MDLM on the discriminating suffix cells,
    - 5 seeds, suffix x {rope,learned} x {ar-append, mdlm-append, mdlm-prepend},
    - one sink as the commit-early control.
    AR is append-only (causal readout sits at the end); MDLM also gets prepend
    (condition A) so the A/B contrast is measured in the same run.
    """
    cells = []
    for seed in SEEDS5:
        for pe in ("rope", "learned"):
            # suffix — the discriminating task
            cells.append(("ends_with_101", "ar", pe, "append", "label_only", seed))
            cells.append(("ends_with_101", "mdlm", pe, "append", "label_only", seed))
            cells.append(("ends_with_101", "mdlm", pe, "prepend", "label_only", seed))  # condition A
            # sink — commit-early control
            cells.append(("no_three_zeros", "ar", pe, "append", "label_only", seed))
            cells.append(("no_three_zeros", "mdlm", pe, "append", "label_only", seed))
    return cells


def _prefix_gate_cells() -> list[tuple]:
    """The readout-geometry linchpin: prefix / fixed-position tasks where the
    decision is committed early but the decisive tokens are at the *front*.
    Tests whether bidirectional placement (MDLM prepend = condition A, readout
    adjacent to the prefix) length-generalizes where AR's mandatory end readout
    does not — or whether AR latches the decision and generalizes anyway
    (architecture-independent readout geometry)."""
    cells = []
    for seed in SEEDS5:
        for task in ("starts_with_101", "pos2_is_one"):
            for pe in ("rope", "learned"):
                cells.append((task, "ar", pe, "append", "label_only", seed))      # causal end readout
                cells.append((task, "mdlm", pe, "append", "label_only", seed))     # bidir, readout at end
                cells.append((task, "mdlm", pe, "prepend", "label_only", seed))    # bidir, readout at front (A)
    return cells


def _counting_sweep_cells() -> list[tuple]:
    """Bounded counting probe: does weight-tied iteration (k loops) rescue
    parity/mod-k where single-step MDLM and AR sit at chance? Dense per-prefix
    supervision is ON so we are not re-measuring the base suite's sparse-supervision
    artifact. Param count is fixed across k (weight-tied), so any climb with k is
    the iteration. k=1 is the no-iteration baseline. Pre-registered kill rule:
    flat at chance across the k-sweep at budget => 'iteration does not rescue
    counting'."""
    cells = []
    for seed in (1337, 1338, 1339):
        for task in ("parity", "mod_3_count_a"):
            for pe in ("nope", "rope"):
                for k in (1, 2, 4, 8, 16):
                    cells.append((task, "mdlm", pe, "append", "label_only", seed, k, True))
    return cells


SEEDS3 = (1337, 1338, 1339)

# Wide robustness families (size supplied separately via --model-size).
SUFFIX_FAMILY = (
    "ends_with_1", "ends_with_10", "ends_with_101", "ends_with_1010",
    "ends_with_1000", "ends_with_10101", "ends_with_10010",
)
SINK_FAMILY = ("no_three_zeros", "no_two_consecutive_ones", "contains_0010")
PREFIX_FAMILY = ("starts_with_101", "starts_with_1010", "pos2_is_one")
GEOM_TASKS = SUFFIX_FAMILY + SINK_FAMILY + PREFIX_FAMILY


def _geom_wide_cells() -> list[tuple]:
    """Architecture-independence, wide: matched AR vs MDLM (append) across the full
    suffix/sink/prefix families and {rope,learned}, plus the MDLM A/B contrast
    (prepend = condition A). Run once per --model-size."""
    cells = []
    for seed in SEEDS3:
        for task in GEOM_TASKS:
            for pe in ("rope", "learned"):
                cells.append((task, "ar", pe, "append", "label_only", seed, 0, False))
                cells.append((task, "mdlm", pe, "append", "label_only", seed, 0, False))
                cells.append((task, "mdlm", pe, "prepend", "label_only", seed, 0, False))
    return cells


# Scale check: four discriminating geometry tasks (one suffix, two prefix/fixed-pos,
# one sink) run at a larger model (--model-size large, ~14M) to show the geometry
# effects are not confined to the <=1.28M sweep.
GEOM_LARGE_TASKS = ("ends_with_101", "starts_with_101", "pos2_is_one", "no_three_zeros")


def _geom_large_cells() -> list[tuple]:
    cells = []
    for seed in SEEDS3:
        for task in GEOM_LARGE_TASKS:
            for pe in ("rope", "learned"):
                cells.append((task, "ar", pe, "append", "label_only", seed, 0, False))
                cells.append((task, "mdlm", pe, "append", "label_only", seed, 0, False))
                cells.append((task, "mdlm", pe, "prepend", "label_only", seed, 0, False))
    return cells


def _counting_wide_cells() -> list[tuple]:
    """Counting probe, wide: parity/mod_3/mod_5 × {rope,nope} × k∈{1,2,4,8,16},
    dense supervision, 3 seeds. Valid --model-size values are `small` (default
    width) and `large` (the wider-block check): the looped denoiser's depth is k,
    not num_layers, so medium/deeper alias small's width and are refused by
    build_looped_model (they would re-run the identical network under a new name)."""
    cells = []
    for seed in SEEDS3:
        for task in ("parity", "mod_3_count_a", "mod_5_count_a"):
            for pe in ("rope", "nope"):
                for k in (1, 2, 4, 8, 16):
                    cells.append((task, "mdlm", pe, "append", "label_only", seed, k, True))
    return cells


def _geom_nope_cells() -> list[tuple]:
    """NoPE column for §4: the causal-mask-as-latch prediction.
    A bidirectional MDLM under NoPE has NO positional signal at all, while AR-NoPE
    still has implicit position from the causal mask — so AR-NoPE should beat
    MDLM-NoPE decisively. Run once per --model-size."""
    cells = []
    for seed in SEEDS3:
        for task in GEOM_TASKS:
            cells.append((task, "ar", "nope", "append", "label_only", seed, 0, False, 0, 0))
            cells.append((task, "mdlm", "nope", "append", "label_only", seed, 0, False, 0, 0))
            cells.append((task, "mdlm", "nope", "prepend", "label_only", seed, 0, False, 0, 0))
    return cells


# Param-matched looped block width ~ untied D-stack params: w ≈ 128*sqrt(D), rounded to heads.
_PMATCH_WIDTH = {1: 128, 2: 192, 4: 256, 8: 384, 16: 512}


def _counting_controls_cells() -> list[tuple]:
    """Iteration-vs-depth controls. For parity & mod_3 (rope),
    depth D∈{1,2,4,8,16}, dense, 3 seeds:
    - untied: D distinct stacked blocks (depth/compute, D× params);
    - pmatch: looped denoiser with a widened block param-matched to the untied
      D-stack (iteration at equal params).
    Compare against the base weight-tied looped sweep (counting_wide)."""
    cells = []
    for seed in SEEDS3:
        for task in ("parity", "mod_3_count_a"):
            for D in (1, 2, 4, 8, 16):
                cells.append((task, "mdlm", "rope", "append", "label_only", seed, 0, True, 0, D))           # untied depth
                cells.append((task, "mdlm", "rope", "append", "label_only", seed, D, True, _PMATCH_WIDTH[D], 0))  # param-matched looped
    return cells


def _generation_probe_cells() -> list[tuple]:
    """Generation-framing fairness control. Instead of only
    ever masking the label, train a GENUINE masked-diffusion LM (mask_mode='mdlm':
    symbols AND label maskable at rate t~U(0,1)) — the natural MDLM use — then read
    recognition by a single denoise of the label. Tests whether the readout-geometry
    conclusion survives when the model is trained as a diffusion LM, not a single-
    token classifier. Headline suffix + prefix tasks, {rope,learned}, 3 seeds.
    Run per --model-size (small, medium)."""
    cells = []
    for seed in SEEDS3:
        for pe in ("rope", "learned"):
            cells.append(("ends_with_101", "mdlm", pe, "append", "mdlm", seed, 0, False, 0, 0))   # suffix
            cells.append(("starts_with_101", "mdlm", pe, "append", "mdlm", seed, 0, False, 0, 0))  # prefix B
            cells.append(("starts_with_101", "mdlm", pe, "prepend", "mdlm", seed, 0, False, 0, 0)) # prefix A
            cells.append(("pos2_is_one", "mdlm", pe, "append", "mdlm", seed, 0, False, 0, 0))      # fixed-pos B
            cells.append(("pos2_is_one", "mdlm", pe, "prepend", "mdlm", seed, 0, False, 0, 0))     # fixed-pos A
    return cells


PRESETS = {
    "gate": [_norm(c) for c in _gate_cells()],
    "generation_probe": _generation_probe_cells(),
    "prefix_gate": [_norm(c) for c in _prefix_gate_cells()],
    "counting": _counting_sweep_cells(),
    "geom_wide": _geom_wide_cells(),
    "geom_large": [_norm(c) for c in _geom_large_cells()],
    "counting_wide": _counting_wide_cells(),
    "geom_nope": _geom_nope_cells(),
    "counting_controls": _counting_controls_cells(),
}


def parse_cells(spec: str) -> list[tuple]:
    """Each cell is task:arch:pe:labelpos:mask:seed[:num_loops[:dense]].
    num_loops defaults 0 (stacked); dense is 0/1 (default 0)."""
    cells = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = chunk.split(":")
        task, arch, pe, lp, mask, seed = parts[:6]
        k = int(parts[6]) if len(parts) > 6 else 0
        dense = bool(int(parts[7])) if len(parts) > 7 else False
        width = int(parts[8]) if len(parts) > 8 else 0
        udepth = int(parts[9]) if len(parts) > 9 else 0
        cells.append((task, arch, pe, lp, mask, int(seed), k, dense, width, udepth))
    return cells


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", default=None, help="comma list task:arch:pe:labelpos:mask:seed")
    p.add_argument("--preset", default=None, choices=list(PRESETS))
    p.add_argument("--device", default=None)
    p.add_argument("--max-iters", type=int, default=2000)
    a = p.parse_args()

    cells = PRESETS[a.preset] if a.preset else parse_cells(a.cells or "")
    if not cells:
        raise SystemExit("no cells specified")

    summary = []
    for cell in cells:
        task, arch, pe, lp, mask, seed, k, dense, width, udepth = _norm(cell)
        cfg = TrainConfig(
            task=task, arch=arch, pos_encoding=pe, label_position=lp, mask_mode=mask,
            num_loops=k, dense_supervision=dense, block_width=width, untied_depth=udepth,
            seed=seed, max_iters=a.max_iters, device=a.device,
        )
        tag = f"{task}/{arch}/{pe}/{lp}/{mask}/k{k}/w{width}/uD{udepth}/d{int(dense)}/s{seed}"
        try:
            res = train(cfg, verbose=False)
            f = res["final"]
            summary.append((tag, f["val"], f["test_short"], f["test_long"], res["iters_run"]))
            print(f"OK   {tag:55} val {f['val']:.3f} short {f['test_short']:.3f} long {f['test_long']:.3f} it{res['iters_run']}", flush=True)
        except Exception:
            summary.append((tag, None, None, None, None))
            print(f"FAIL {tag}", flush=True)
            traceback.print_exc()

    print("\n==== SUMMARY ====")
    for tag, val, short, long, it in summary:
        if val is None:
            print(f"  {tag:55} FAILED")
        else:
            print(f"  {tag:55} val {val:.3f} short {short:.3f} long {long:.3f} it{it}")


if __name__ == "__main__":
    main()
