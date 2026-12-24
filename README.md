# planar-estimation

Offline state estimation for noisy, irregularly sampled planar position observations. The library uses a constant-velocity Kalman filter, optional innovation gating and a fixed-interval Rauch–Tung–Striebel smoother. It is intended for numerical research and replay experiments, not operational navigation or control.

## What you can do with it

- Import position logs recorded at uneven intervals (CSV).
- Estimate position and velocity through temporary measurement gaps.
- Flag measurements inconsistent with the predicted state.
- Export estimates and uncertainty to spreadsheets, notebooks or plotting tools.

![Result of a seeded synthetic trajectory replay](docs/replay.svg)

This plot is generated from the library, not an interface mock-up. [Input CSV](examples/noisy-replay.csv) / [Estimated output CSV](examples/estimated-replay.csv) / [Plot generation](tools/render_replay.py).

## Installation

Python 3.10 or later. From a checkout:

```sh
python -m pip install .
python -m unittest discover -s tests -v
planar-estimation fit examples/observations.csv --initial 0 0 1 0 --prior-variance 4 4 1 1 --intensity 0.15 --gate 9.21034 --smooth
```

Input columns are `time,x,y,variance`. Both position fields must be empty for missing observations. Timestamps must increase. Position variance is isotropic and strictly positive. The initial prior is specified at the first timestamp. All inputs must use a consistent time and length unit system.

### Replay the example or use your own CSV

```sh
planar-estimation fit examples/noisy-replay.csv --initial 0 0 1 0.4 --prior-variance 4 4 1 1 --intensity 0.15 --gate 9.210340371976184 --smooth --format csv --output result.csv
```

Replace the input path and prior/model parameters to match your own experiment. Open the output in a spreadsheet or import it into a notebook. CSV includes estimated positions, velocities, marginal variances, acceptance and innovation scores; JSON also retains the complete covariance matrices.

## Numerical experiments

```sh
planar-estimation benchmark --trials 64 --samples 240 --seed 2026
planar-estimation benchmark --trials 64 --samples 240 --seed 2026 --clean
```

The simulator generates trajectories from the assumed linear Gaussian model and adds synthetic measurement noise, dropouts and occasional outliers. The gated filter and ungated filter see exactly the same input. The smoother uses future measurements and is not a real-time baseline. Raw [benchmark reports](benchmarks/) and [methodology](docs/method.md) are included.

Median position RMSE over 64 trials per condition (synthetic length units):

| Synthetic measurements | Ungated filter | Gated filter | Offline smoother |
| --- | ---: | ---: | ---: |
| With outliers and missing observations | 2.274 | 1.024 | 0.438 |
| Clean Gaussian measurements | 0.710 | 0.735 | 0.400 |

Gating helps in the contaminated experiment, but slightly worsens the clean experiment. The smoother is noncausal. These results do not establish performance on physical sensors. Full per-seed results are in the benchmark JSON files.

## Verification

The test suite compares the filtered and smoothed means and covariances with a separate dense block-Gaussian posterior calculation on small irregular trajectories. It also checks covariance propagation, rejection behavior, dropouts, reproducible seeded trials and innovation statistics under the assumed model.

The software has not been evaluated on physical robot recordings or safety-critical systems. Model mismatch, persistent bad measurements and incorrect covariances can produce inaccurate or overconfident estimates. The gate is a statistical heuristic, not a fault-tolerance guarantee. See [security](SECURITY.md) and [license](LICENSE).
