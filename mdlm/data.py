"""Recognition data for the MDLM experiments.

We reuse the *exact* DFA suite, datasets, splits, and per-position DFA-state
ground truth from the shared task suite in ``blocksmith_dfa.suite`` — the
same 15 tasks, train [4,32] / test-short [33,64] / test-long [65,128], balanced
and deduped. Nothing about the language definitions or the data is re-derived
here; this module only re-frames each stored sample as a *recognition* sequence
for a bidirectional masked-diffusion model.

Recognition framing
-------------------
A stored sample is a symbol string with a known ACCEPT/REJECT label and the
exact DFA state after every prefix. We build a sequence consisting of the symbol
tokens plus a single label slot, and the model is trained (via the MDLM
objective in :mod:`mdlm.diffusion`) to denoise that label slot. The crux is
*where the label slot sits*, pre-registered as two conditions:

* ``label_position="prepend"`` — **Condition A.** The label slot is at a fixed
  in-range absolute position (index 0). Prediction: no OOD collapse.
* ``label_position="append"``  — **Condition B.** The label slot is at the
  sequence-final position, which is out-of-range at test length. This is the
  direct analog of the AR ``?``-readout token and is predicted to collapse for
  learned absolute positions, mirroring the base suite's position clamping.

The A-vs-B gap is the causal test. Both use right padding so symbol token ``i``
keeps absolute position ``i`` (+1 under prepend); only the label slot moves.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

# Reuse the base suite's vocabulary, DFA suite, splits and on-disk data loader verbatim.
from blocksmith_dfa.dataset import load_train_valid_test, task_dir
from blocksmith_dfa.suite import (
    FSM_VOCAB,
    ID_TO_TOKEN,
    STATE_PAD,
    TASK_DFAS,
    TOKEN_ACCEPT,
    TOKEN_PAD,
    TOKEN_REJECT,
)

# Base-suite datasets are built here by `python -m blocksmith_dfa.dataset`.
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent.parent / "data" / "fsm"

# ---------------------------------------------------------------------------
# Vocabulary: the base suite's FSM vocab plus a single absorbing <MASK> token.
# ---------------------------------------------------------------------------

TOKEN_MASK = max(FSM_VOCAB.values()) + 1  # 9
MDLM_VOCAB: dict[str, int] = {**FSM_VOCAB, "<MASK>": TOKEN_MASK}
MDLM_ID_TO_TOKEN: dict[int, str] = {**ID_TO_TOKEN, TOKEN_MASK: "<MASK>"}
VOCAB_SIZE = len(MDLM_VOCAB)

LABEL_TOKENS = (TOKEN_ACCEPT, TOKEN_REJECT)

LABEL_POSITIONS = ("prepend", "append")  # Condition A, Condition B


def label_str_to_id(label: str) -> int:
    return TOKEN_ACCEPT if label.upper() == "ACCEPT" else TOKEN_REJECT


# ---------------------------------------------------------------------------
# Per-sample recognition sequence
# ---------------------------------------------------------------------------


@dataclass
class RecognitionSample:
    """A single recognition sequence (clean, unpadded).

    ``seq`` holds symbol tokens with one label slot inserted; ``states`` is the
    aligned exact DFA state per position (``STATE_PAD`` at the label slot).
    """

    seq: list[int]
    states: list[int]
    label_pos: int
    label_id: int
    length: int  # number of symbols (not counting the label slot)


def build_recognition_sample(sample: dict, label_position: str) -> RecognitionSample:
    symbols: list[int] = list(sample["tokens"])
    states: list[int] = list(sample["states"])
    label_id = label_str_to_id(sample["label"])
    # Placeholder token in the clean sequence; the diffusion process masks it.
    # We store the *true* label id at the label slot so the clean target is
    # available; noising replaces it with <MASK>.
    if label_position == "prepend":
        seq = [label_id] + symbols
        st = [STATE_PAD] + states
        label_pos = 0
    elif label_position == "append":
        seq = symbols + [label_id]
        st = states + [STATE_PAD]
        label_pos = len(symbols)
    else:
        raise ValueError(f"label_position must be one of {LABEL_POSITIONS}, got {label_position!r}")
    return RecognitionSample(seq=seq, states=st, label_pos=label_pos, label_id=label_id, length=len(symbols))


def build_recognition_samples(samples: list[dict], label_position: str) -> list[RecognitionSample]:
    return [build_recognition_sample(s, label_position) for s in samples]


# ---------------------------------------------------------------------------
# Collation -> padded clean tensors (noising is applied later, on device)
# ---------------------------------------------------------------------------


def collate(
    samples: list[RecognitionSample],
    device: torch.device,
    *,
    pad_to: int | None = None,
) -> dict[str, torch.Tensor]:
    """Right-pad a batch of recognition samples to clean tensors.

    Returns:
        clean_ids:       (B, T) token ids, label slot holds the *true* label id.
        states:          (B, T) exact DFA state per position (STATE_PAD elsewhere).
        attention_mask:  (B, T) True at real (non-pad) positions.
        maskable_mask:   (B, T) positions the diffusion process may corrupt
                         (all real positions, incl. the label slot).
        label_mask:      (B, T) True only at the label slot.
        label_pos:       (B,) absolute index of the label slot.
        label_id:        (B,) true label token id.
        lengths:         (B,) number of symbols.
    """
    batch = len(samples)
    natural_max = max(len(s.seq) for s in samples)
    max_len = max(pad_to or 0, natural_max)

    clean_ids = torch.full((batch, max_len), TOKEN_PAD, dtype=torch.long)
    states = torch.full((batch, max_len), STATE_PAD, dtype=torch.long)
    attention_mask = torch.zeros((batch, max_len), dtype=torch.bool)
    maskable_mask = torch.zeros((batch, max_len), dtype=torch.bool)
    label_mask = torch.zeros((batch, max_len), dtype=torch.bool)
    label_pos = torch.zeros(batch, dtype=torch.long)
    label_id = torch.zeros(batch, dtype=torch.long)
    lengths = torch.zeros(batch, dtype=torch.long)

    for i, s in enumerate(samples):
        n = len(s.seq)
        clean_ids[i, :n] = torch.tensor(s.seq, dtype=torch.long)
        states[i, :n] = torch.tensor(s.states, dtype=torch.long)
        attention_mask[i, :n] = True
        maskable_mask[i, :n] = True
        label_mask[i, s.label_pos] = True
        label_pos[i] = s.label_pos
        label_id[i] = s.label_id
        lengths[i] = s.length

    out = {
        "clean_ids": clean_ids,
        "states": states,
        "attention_mask": attention_mask,
        "maskable_mask": maskable_mask,
        "label_mask": label_mask,
        "label_pos": label_pos,
        "label_id": label_id,
        "lengths": lengths,
    }
    return {k: v.to(device) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Loading splits (delegates to the base suite's on-disk data)
# ---------------------------------------------------------------------------


def _extra_registry():
    """Lazy import to avoid a circular import at module load."""
    from mdlm.extra_tasks import EXTRA_DATA_ROOT, EXTRA_DFAS

    return EXTRA_DATA_ROOT, EXTRA_DFAS


def resolve_data_dir(task: str, output_root: Path | None = None) -> Path:
    if output_root is not None:
        return task_dir(output_root, task)
    extra_root, extra_dfas = _extra_registry()
    if task in extra_dfas:
        return extra_root / task
    return task_dir(DEFAULT_OUTPUT_ROOT, task)


def load_splits(
    task: str,
    label_position: str,
    *,
    output_root: Path | None = None,
    seed: int = 1337,
) -> dict[str, list[RecognitionSample]]:
    """Load train / valid / test-short / test-long recognition samples for a task."""
    data_dir = resolve_data_dir(task, output_root)
    if not (data_dir / "train_metadata.jsonl").exists():
        raise FileNotFoundError(
            f"No built data for task {task!r} at {data_dir}. Build it first with "
            f"`python -m blocksmith_dfa.dataset --task {task} --output-root data/fsm`, "
            f"or `python -m mdlm.extra_tasks --task {task}` for a prefix or fixed-position task."
        )
    train, valid, test_short, test_long = load_train_valid_test(data_dir, seed=seed)
    return {
        "train": build_recognition_samples(train, label_position),
        "valid": build_recognition_samples(valid, label_position),
        "test_short": build_recognition_samples(test_short, label_position),
        "test_long": build_recognition_samples(test_long, label_position),
    }


def num_states(task: str) -> int:
    _, extra_dfas = _extra_registry()
    if task in extra_dfas:
        return extra_dfas[task].num_states
    return TASK_DFAS[task].num_states


def dfa_accept_states(task: str) -> frozenset[int]:
    _, extra_dfas = _extra_registry()
    dfa = extra_dfas[task] if task in extra_dfas else TASK_DFAS[task]
    return dfa.accept_states


def available_tasks() -> list[str]:
    _, extra_dfas = _extra_registry()
    return sorted(set(TASK_DFAS.keys()) | set(extra_dfas.keys()))
