# Vibration Trend Classification and Onset Estimation

[![u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/competition/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Rank](https://make.fun/badge/rank/Zikri167/makefun-vibration-trend-01.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![Reward](https://make.fun/badge/reward/Zikri167/makefun-vibration-trend-01.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A single-file Python 3.13 program (`main.py`, standard library only) that reads an
irregularly sampled vibration series and classifies its trend while estimating
the onset of any change.

## Usage

`main.py` reads one JSON line `{"timestamps": [...], "values": [...]}` from a
`.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line
`{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`), using the same stem.

## Labels

- `sustained_rise` — the baseline keeps rising through the end.
- `step_stable` — the baseline moves to a persistent higher plateau.
- `spike_recovery` — a genuine multi-reading, multi-day elevation that peaks
  and then recovers fully or mostly toward the earlier baseline.
- `no_change` — the baseline stays essentially unchanged.
- `insufficient_data` — too few active readings, too short an active span,
  or only a very short elevated tail at the end (rules A/B/C).

## Method

Every threshold is relative to the series' own scale, so the same code works
across amplitudes from fractions to thousands. The program separates inactive
floor readings from active readings, removes isolated sensor glitches, finds
the baseline with robust medians, then tests the candidate shapes in order:
insufficient-data rules first, then spike recovery, then step, then sustained
rise, and finally no change. Onset is the time the baseline first departs,
estimated from the readings bracketing the change so it can fall inside a gap.

## Verification

- Development examples: 8/8 pass the official checker
  (`node examples/reference/checker/main.ts`).
- Determinism: two runs on every development case produce byte-identical output.
- Performance: a 30,000-reading series runs in about 0.2 seconds, far under
  the 1.2-second cap per case.
