# Model and assumptions

## State and measurements

The AC state contains the 56 non-reference voltage angles in radians and all
57 voltage magnitudes in per unit. The reference angle is fixed at zero. The
AC measurement vector contains active and reactive injections at buses with
load or generation, active and reactive flows at both ends of all
80 branches, and voltage magnitudes and angles at all buses.

The DC state contains the 56 non-reference angles. Its measurement vector
contains active injections, directed active branch flows and all bus-angle
readings. DC values are selected from the same noise realization used for the
AC measurement set.

## Estimation and detection

Both estimators use equal, independent Gaussian measurement errors with the
configured standard deviation. The AC estimator uses constrained Gauss-Newton
weighted least squares; the DC estimator uses constrained linear weighted
least squares. Zero active and reactive injections are imposed in the AC
estimator, and zero active injections in the DC estimator.

The test statistic is the squared residual norm divided by the noise variance.
Its 95-percent threshold uses a chi-square distribution with the residual
degrees of freedom after applying the zero-injection constraints. Normalized
residuals use the diagonal of the projected residual covariance.

## Attack comparison

All three AC attack constructions use the same normalized angle-only state
direction. It changes bus 2 relative to the fixed reference while satisfying
the linearized AC and DC zero-injection constraints. The DC design uses the DC
measurement matrix; the Jacobian design uses the AC measurement Jacobian; the
nonlinear design uses the change in the complete nonlinear AC measurement
function. The sweep is performed with one seeded noise draw and again without
measurement noise.

Large AC estimation failures are retained as explicit `non_convergent` rows in
the attack CSV. Monte Carlo AC non-convergences are recorded with their count
and error message; summaries use only converged AC draws and all DC draws.
