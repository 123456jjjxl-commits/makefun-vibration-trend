# Vibration Trend Classification and Onset Estimation

Entry for make.fun's "Vibration Trend Classification and Onset Estimation"
bounty ($20 in USDC).

`main.py` (Python 3, standard library only) reads one irregularly sampled
vibration series per `.in` file — a JSON line with `timestamps` (elapsed
days, strictly increasing) and `values` (positive amplitudes) — from
`MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line per case to
`MAKEFUN_OUTPUT_DIR` (default `/output`) with the same stem:

```json
{"label": "sustained_rise", "onset_time": 42.0869}
```

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`. `onset_time` is a number for a change and `null`
otherwise.

## Method

All analysis is in log-amplitude space, and the program is fully
deterministic (no randomness, no wall clock, stable ordering):

1. **Floor split** — low readings logged during inactive periods are cut
   off at the largest gap in sorted log-amplitudes, when the low cluster
   sits far below the active level. A pure time-prefix split with similar
   sampling density on both sides is a step, not floor, and is rejected.
2. **Rules A/B** — fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data`.
3. **Glitch removal** — isolated readings far from their neighbours'
   median are excluded from level estimation (their timestamps still count
   for the rules).
4. **Changepoint scan** — a prefix-sum scan over a rolling-70th-percentile
   smoothed series finds the best upward changepoint, verified with
   70th/75th percentiles of the raw levels; a separate peak scan catches
   spikes whose post-change median is diluted by the recovery.
5. **Shape** — a post-change level that peaks and returns toward the
   baseline is `spike_recovery`; one that keeps climbing is
   `sustained_rise`; a flat new plateau is `step_stable`; a return to an
   earlier high regime is `no_change`.
6. **Onset** — walk back from the changepoint along the run of smoothed
   values above a noise-aware threshold (tolerating up to two dipping
   readings); the onset is the midpoint of the bracketing active readings.
7. **Rule C** — with no confirmed change, a clear upward departure
   confined to the last 2–5 elevated readings (under 7 days from its
   midpoint) is `insufficient_data`; a restart transient, a return to an
   earlier high regime, or a lone glitch does not trigger it.

## Local check

```sh
MAKEFUN_INPUT_DIR=/path/to/examples/input MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
```

On the 8 public examples the entry passes the kit's checker 8/8, runs in
~0.05 s per case, and is byte-identical across repeated runs. A 30,000
reading series runs in ~0.3 s (cap 1.2 s).

## License

MIT — see `LICENSE`.
