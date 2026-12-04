"""Extra tasks not in the base DFA suite: *prefix* / *fixed-position* recognition
languages. These are the linchpin of the readout-geometry account.

Motivation. For a counter-free language whose accept/reject decision is
*committed early* (in-range), a causal model can in principle latch the finite
decision into its residual stream and carry it to the mandatory end readout —
which is why the base suite's absorbing sinks generalize even under learned positions.
The open question for the geometry account is whether *bidirectional placement*
of the readout (condition A: prepend, adjacent to an early decision region) ever
buys length generalization that the causal end-readout cannot get. Prefix tasks
are the cleanest probe: the decision tokens sit at a fixed in-range position, and
MDLM can read them at a small fixed offset while AR must reach them from the far
(OOD) end.

We reuse the base suite's DFA class and balanced, deduped, sink-aware data generators
verbatim — only the DFA definitions and the output directory are new.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from blocksmith_dfa.dfa import DFA
from blocksmith_dfa.dataset import generate_dataset, to_stored_sample
from blocksmith_dfa.suite import FSM_VOCAB
from blocksmith_dfa.task_manifest import TaskManifest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRA_DATA_ROOT = REPO_ROOT / "data"


def _prefix_dfa(pattern: str) -> DFA:
    """Accept iff the string *starts with* `pattern` (over {0,1}).

    States 0..k track matched-prefix length; matching all k enters an absorbing
    ACCEPT sink; any mismatch enters an absorbing REJECT sink. The decision is
    committed by position k (in-range), but — unlike a suffix task — the decisive
    symbols are at the *front*.
    """
    if not pattern or any(c not in "01" for c in pattern):
        raise ValueError(f"prefix pattern must be non-empty over {{0,1}}, got {pattern!r}")
    k = len(pattern)
    accept = k  # absorbing accept sink
    reject = k + 1  # absorbing reject sink
    transitions: dict[tuple[int, str], int] = {}
    for i in range(k):
        for sym in ("0", "1"):
            transitions[(i, sym)] = (i + 1) if sym == pattern[i] else reject
    for sym in ("0", "1"):
        transitions[(accept, sym)] = accept
        transitions[(reject, sym)] = reject

    def length_feasible(length: int, label: str) -> bool:
        if label == "accept":
            return length >= k
        return length >= 1

    return DFA(
        name=f"starts_with_{pattern}",
        alphabet=("0", "1"),
        num_states=k + 2,
        start_state=0,
        accept_states=frozenset({accept}),
        transitions=transitions,
        reject_states=frozenset({reject}),
        accept_sink_states=frozenset({accept}),
        symbol_to_token_id={"0": FSM_VOCAB["0"], "1": FSM_VOCAB["1"]},
        length_feasible=length_feasible,
    )


def _position_is_one_dfa(k: int) -> DFA:
    """Accept iff the symbol at fixed position `k` (0-indexed) is '1'.

    A minimal fixed-position lookup: the decision is a single in-range token at
    position k, latched thereafter. Distinguishes 'read a fixed early position'
    from 'detect a pattern anywhere'.
    """
    if k < 0:
        raise ValueError("position must be >= 0")
    # states 0..k-1: counting up to position k (not yet decided)
    # state DECIDE=k: about to read position k
    # absorbing ACCEPT=k+1, REJECT=k+2
    accept = k + 1
    reject = k + 2
    transitions: dict[tuple[int, str], int] = {}
    for i in range(k):
        for sym in ("0", "1"):
            transitions[(i, sym)] = i + 1  # advance counter regardless of symbol
    for sym in ("0", "1"):
        transitions[(k, sym)] = accept if sym == "1" else reject
    for sym in ("0", "1"):
        transitions[(accept, sym)] = accept
        transitions[(reject, sym)] = reject

    def length_feasible(length: int, label: str) -> bool:
        return length >= k + 1  # need to reach position k

    return DFA(
        name=f"pos{k}_is_one",
        alphabet=("0", "1"),
        num_states=k + 3,
        start_state=0,
        accept_states=frozenset({accept}),
        transitions=transitions,
        reject_states=frozenset({reject}),
        accept_sink_states=frozenset({accept}),
        symbol_to_token_id={"0": FSM_VOCAB["0"], "1": FSM_VOCAB["1"]},
        length_feasible=length_feasible,
    )


EXTRA_DFAS: dict[str, DFA] = {
    "starts_with_101": _prefix_dfa("101"),
    "starts_with_1010": _prefix_dfa("1010"),
    "pos2_is_one": _position_is_one_dfa(2),
}


def build_extra_task(
    task: str,
    *,
    seed: int = 1234,
    num_train: int = 45_000,
    num_test: int = 5_000,
    out_root: Path | None = None,
) -> Path:
    """Generate train/test jsonl for an extra task into the local data dir,
    matching the base suite's on-disk format so `mdlm.data.load_splits` can read it."""
    dfa = EXTRA_DFAS[task]
    out_root = out_root or EXTRA_DATA_ROOT
    out_dir = out_root / task
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = TaskManifest(
        task=task,
        model_name=f"model_{task}",
        num_states=dfa.num_states,
        alphabet=list(dfa.alphabet),
        train_lengths=[4, 32],
        test_lengths=[33, 128],
        num_train_samples=num_train,
        num_test_samples=num_test,
    )
    rng = np.random.default_rng(seed)
    for split, fname in (("train", "train_metadata.jsonl"), ("test", "test_metadata.jsonl")):
        samples = generate_dataset(dfa, manifest, split=split, rng=rng)
        with (out_dir / fname).open("w") as f:
            for s in samples:
                f.write(json.dumps(to_stored_sample(s)) + "\n")
    (out_dir / "manifest.json").write_text(json.dumps(manifest.to_dict(), indent=2))
    return out_dir


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Build extra (prefix/fixed-position) task data.")
    p.add_argument("--task", default="all", help="task name or 'all'")
    a = p.parse_args()
    tasks = list(EXTRA_DFAS) if a.task == "all" else [a.task]
    for t in tasks:
        d = build_extra_task(t)
        print(f"built {t} -> {d}")
