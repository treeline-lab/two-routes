# runs_attic

Run directories kept out of `runs/`, so that `runs/**/metrics.json` holds
exactly the runs the paper's numbers are computed from. No reported number
uses anything here.

- **Looped counting runs at `medium` and `deeper` size**
  (`mdlm_{medium,deeper}_*_k*_dense_*` under `parity/`, `mod_3_count_a/`,
  `mod_5_count_a/`). The looped denoiser takes its depth from the loop count
  and reads only `d_model` and `num_heads` from the size config, which
  `small`, `medium` and `deeper` share. These runs build the same network as
  `small` and repeat its metrics exactly; `build_looped_model` rejects the
  two sizes.
- **Directories without an `mdlm_`/`ar_` prefix** (under `ends_with_101/`,
  `no_three_zeros/`, `parity/`). Runs from an older code state that repeat
  seed-1337 configurations already in `runs/`, plus parity single-step
  recognition runs that feed no table or figure.
- **Seeds outside 1337-1341** (`ends_with_101/mdlm_deeper_rope_append_label_only_s1`,
  `parity/mdlm_medium_rope_append_label_only_k16_dense_s1`,
  `starts_with_101/mdlm_small_rope_prepend_label_only_s{98,99}`). Exploratory
  runs that are not part of the seed protocol.
- **`stale_checkpoints/`** (checkpoints only, not tracked). For seeds 1337-1339
  of the configurations behind the knockouts, patches, counting probes and
  geometry probe, `runs/` once held checkpoints from earlier runs of the same
  configurations, while its `metrics.json` came from the later runs. `runs/` now
  holds the later runs' checkpoints, which reproduce their `metrics.json`
  exactly; the earlier ones are kept here.
