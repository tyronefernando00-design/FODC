# FODC V1.0 sensor-selection benchmark (300 systems)

In practice a sensor measures one physical variable. In every case here, each row of C is a
unit vector e_j^T (distinct j): the p sensors measure p distinct states. The question is what
these physically realistic measurement structures mean for observability, functional
observability and the minimum observer order.

| Cases | Class | A matrix |
|---|---|---|
| 1-100 | SENSOR_DENSE | dense small-integer A (generic coupling) |
| 101-200 | SENSOR_SPARSE | sparse integer A, density 0.15-0.35 |
| 201-300 | SENSOR_NETWORK | very sparse A: self-dynamics plus 1-3 couplings per state |

Functionals (`L_type` in `case_index.csv`):
- UNIT: each row of L picks one unmeasured state (estimate selected states);
- GENERAL: small-integer rows (estimate combinations of states).

All entries are integers. n = 5..30, p = 1..5, r = 1..5, m = 1..3, seed 20261129.
Observability and functional observability are not forced; `case_index.csv` records n0
(rank of the observability matrix), `observable`, `functionally_observable` and the sensed
states, from exact rank computations. A NOT_FUNCTIONALLY_OBSERVABLE result is a correct
answer for those cases; the runner prints it as `status=FAILED`, with the reason in the
`reason` column of `case_results.csv`.

| Class | observable | unobservable, functionally observable | not functionally observable |
|---|---|---|---|
| SENSOR_DENSE | 100 | 0 | 0 |
| SENSOR_SPARSE | 68 | 7 | 25 |
| SENSOR_NETWORK | 27 | 19 | 54 |

## Running

```
cd FODC_V1_Sensor_Benchmark
python3 run_cases.py --all --skip-existing --engine ~/Documents/FODC_V1.0_macOS_arm64/bin/FODC_Solver --workers 4 --wall-timeout 3600
```

Results go to `results/` (one folder per case plus `case_results.csv`). `--skip-existing`
lets an interrupted run continue. From MATLAB, `FODC_benchmark(1:300)` runs the `.m` files
through FODC.m.

`generate_sensor.py` regenerates the cases exactly (`python3 generate_sensor.py <dir>`;
requires SymPy).
