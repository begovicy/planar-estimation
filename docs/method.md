# Model and verification

The state is [x,y,vx,vy]. The time transition has identity diagonal blocks and dt I in the upper right. For continuous white acceleration noise with spectral density q, the process covariance is q times the block matrix with blocks dt^3 I / 3, dt^2 I / 2, dt^2 I / 2 and dt I. A measurement observes the first two components with isotropic variance.

The update solves linear systems for the gain and normalized innovation squared, rather than explicitly inverting the innovation covariance. The Joseph covariance expression preserves symmetry and improves numerical behavior. A rejected observation does not update either the predicted mean or covariance. With two-dimensional Gaussian residuals under correct model assumptions, NIS has chi-square distribution with two degrees of freedom; the optional 99% upper gate is 9.21034. Selection by the gate changes the distribution of accepted innovations.

The RTS backward pass uses the next prediction covariance to compute smoothing gains. It uses future observations and cannot be compared as a causal estimator.

## Independent calculation

For short trajectories, assemble the joint Gaussian precision matrix from the prior, transition residuals and measurement likelihoods. Solve for the joint posterior mean and marginal covariance blocks. This differs from the recursive implementation and tests both the prefix filter and full-interval smoother, without claiming independent third-party validation.

## Reproducibility

The benchmark records each trial seed, sample count, error, rejection counts and NumPy version. PCG64 generates the pseudo-random sequence. The fault-free benchmark tests the stated generative model; the contaminated benchmark intentionally violates its Gaussian observation assumption. Position RMSE is the square root of the mean squared Euclidean position error. Report the distribution across trials rather than cherry-picking a single seed. Floating-point and random multivariate sampling details can vary across NumPy versions/platforms.

References:
- Simo S?rkk? and Lennart Svensson, *Bayesian Filtering and Smoothing*, 2nd ed., Cambridge University Press, 2023. https://doi.org/10.1017/9781108917407
- https://kalman-filter.com/normalized-innovation-squared/
- https://www.anuncommonlab.com/articles/how-kalman-filters-work/part2.html

No real sensor measurements or physical safety validation are included.
