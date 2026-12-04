#!/usr/bin/env bash
# Regenerate every figure and result table from the run JSON under runs/,
# runs_ext/ and runs_long/. CPU only, a few seconds, no training.
#
# The probe figure redraws from analysis/probe_results.json. Recomputing that
# cache needs checkpoints: `uv run python -m mdlm.run_probes`.
set -euo pipefail
cd "$(dirname "$0")"
uv run python -m mdlm.plot_counting
uv run python -m mdlm.plot_geometry
uv run python -m mdlm.run_probes --replot
uv run python -m mdlm.task_stats
uv run python -m mdlm.paper_numbers
echo "rebuild_all: figures and tables refreshed"
