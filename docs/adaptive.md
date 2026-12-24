# Adaptive causal tracking

The new API combines a two-mode interacting multiple model (IMM) filter with a contaminated-Gaussian measurement likelihood. The low/high acceleration spectral densities are 0.15 and 8. At each observation interval, the Markov transition matrix mixes the previous Gaussian mode posteriors, including their between-mean covariance. Each mixed prior is propagated with its mode-specific process covariance.

The measurement model is a mixture of nominal Gaussian noise (95%) and a broad Gaussian component (5%, variance multiplied by 225). Each component is updated with a Joseph covariance formula; likelihoods are normalized in log space. Moment matching retains the conditional means, within-component covariances and between-component dispersion. The mode likelihood sums both measurement components. Missing observations perform prediction without measurement likelihoods.

This is an approximate recursive Bayesian filter, not a new invention or an exact full Gaussian-sum posterior over all past mode paths. The high-process-noise mode probability and broad-component probability are model-dependent posterior probabilities, not verified maneuver or sensor-fault labels.

## Usage

```python
from planar_estimation import Observation, adaptive_estimate
import numpy as np

observations = [
    Observation(0.0, (0.1, 0.2)),
    Observation(0.4, None),
    Observation(0.9, (1.1, 0.3)),
]
result = adaptive_estimate(observations, [0, 0, 1, 0], np.eye(4))
print(result.filtered)
print(result.maneuver_probability)
print(result.outlier_probability)
```

## Reproduction

```sh
python -m unittest discover -s tests -v
python tools/adaptive_benchmark.py
python tools/render_adaptive.py
```

The render script requires Pillow and FFmpeg. The benchmark compares three causal filters on identical synthetic measurements in three conditions, 32 paired seeds per condition (8200–8231), 240 observations each. The clean and contaminated scenarios reuse the previous simulator; the maneuver case changes the true acceleration spectral density during two intervals, with outliers and a measurement gap. All methods see identical data; no ground truth is passed to the estimators. The high-noise intensity matches the synthetic maneuver generator, so the study is not blind to the generating model.

The single-measurement test independently calculates the Gaussian-mixture posterior using information matrices. Other tests check exact reduction to ordinary Kalman filtering, causal prefix invariance, positive covariance, and invalid inputs.

![Computed comparison and probabilities](adaptive.png)

[GIF](adaptive.gif) | [MP4](adaptive.mp4) | [Per-seed numerical data](../benchmarks/adaptive.json)

## Measured median position RMSE (synthetic length units)

| Condition | Plain KF | Gated KF | Adaptive IMM |
| --- | ---: | ---: | ---: |
| clean | 0.699 | 0.718 | 0.749 |
| faults | 2.226 | 0.919 | 0.972 |
| maneuver | 3.379 | 147.963 | 2.255 |

The fixed-gate filter can lock out valid observations during the maneuver case. The adaptive filter reduces that failure in this designed stress test, but is worse than the gated filter on contaminated non-maneuvering inputs and worse than the ordinary filter on clean inputs. These are comparative local results, not a general guarantee.

## Limits

No external sensor validation, online calibration, association, timestamp-invariant Markov transitions or safety certification. Mode switches are per observation interval, not per second. Persistent biased sensors, model mismatch and correlated observations can invalidate the probabilities. In clean data, the simpler matched Kalman filter can outperform the adaptive model. Use the reported tradeoffs rather than treating this method as universally superior.

Background: [Contaminated measurement distributions in robust Kalman filtering](https://www.mdpi.com/1424-8220/16/5/629), section 3; this implementation uses Gaussian-mixture posterior moments rather than that paper's M-estimation method.
