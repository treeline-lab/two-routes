"""MDLM: masked diffusion language models against autoregressive transformers
on regular-language recognition.

One model with one flag flipped, causal or bidirectional attention, is trained
to recognize regular languages and answers through a single label token. The
question is whether the bidirectional model length-generalizes where the
causal model's final-position answer falls outside the trained range. In the
matched comparison it does not. Out-of-distribution accuracy follows whether
the label token can reach the tokens that decide the answer. A weight-tied
looped model covers the counting tasks.

The DFA suite, exact per-position state ground truth, datasets and splits come
from `blocksmith_dfa`, and the AR baseline runs in this repository's own
pipeline, so both models are measured the same way.
"""

__version__ = "0.1.0"
