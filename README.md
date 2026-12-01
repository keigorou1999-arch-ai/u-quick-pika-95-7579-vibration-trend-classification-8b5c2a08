# Vibration trend classification

Entry for the make.fun bounty "Vibration Trend Classification and Onset Estimation".

`main.py` (Python 3.13, standard library only) reads each `*.in` JSON line from
`MAKEFUN_INPUT_DIR`, classifies the series as `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change` or `insufficient_data`, estimates the onset of a
change, and writes `{"label": ..., "onset_time": ...}` to the matching `*.out`
in `MAKEFUN_OUTPUT_DIR`.

Method: log amplitudes; inactive floor readings split off by a multiplicative
gap; lone glitches and brief transients dropped; a running median tracks the
level; the end level is compared with the pre-change band (median and 90th
percentile) to find the first persistent departure; spikes are elevations that
recover; the final trend decides rise versus plateau; rules A-C give
`insufficient_data`.

License: MIT.
