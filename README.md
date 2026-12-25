# Curvature bounds on excess entropy production

Numerical calculations for the three Maes–Netočný (MN) examples in the accompanying paper: relaxation in a fixed potential, relaxation under constant or time-dependent rotational forces, and a moving trap. The same density solver and MN projection are used for harmonic and quartic potentials. Excess EPR and its bounds are evaluated separately.

## Run

The pinned dependencies were tested with Python 3.9.6.
From this directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

The command computes all eight cases, checks convergence, and writes five figures to `results/`. Each figure is saved as PDF and PNG, with the plotted data in a CSV file. Two grid solves run in parallel by default; use `--workers 1` for sequential execution.

```sh
python checks.py                  # Fast checks on small grids
python run.py --plot-only          # Redraw saved, validated results
python run.py --output ../results  # Write to the manuscript's results directory
```

The last command assumes this repository is next to the manuscript's `results` directory. It preserves the figure filenames used by the manuscript:

| Example | Output stem (PDF, PNG, CSV) |
| --- | --- |
| Fixed potential | `01_MN_static` |
| Constant rotational force | `02_MN_driven` |
| Time-dependent rotational force | `02_MN_time_dependent` |
| Moving trap: EPR | `02_2_MN_rotating_trap` |
| Moving trap: mean position | `02_2_MN_rotating_trap_trajectories` |

Raw grid solves and extrapolated observables are saved under `results/data/` as NPZ files. `results/validation.json` records all checks and measured differences. Completed grid solves are cached using the solver source, resolved model parameters, final time, spatial grid and time steps; interrupted solves are recomputed. Saved results and their validation record include these parameters. `--plot-only` checks the current solver/validation code, configuration and hashes of every saved production file before plotting. Removing `results/` starts a fresh calculation. Generated outputs are excluded from Git by `.gitignore`.

The common rotation amplitude and the sinusoidal period can be changed without editing the solver:

```sh
python run.py --rotation-amplitude 0.5 --rotation-period 3 --output results/custom
python run.py --plot-only --output results/custom
```

The default amplitude is `1/3` for both rotational cases. The default period is `2`, so the time-dependent coefficient is `sin(πt)/3` and its derivative is `π cos(πt)/3`. The constant rotational force and the moving trap do not use this period. Custom settings undergo the same checks and may require finer grids or a larger domain.

## Files

| File | Role |
| --- | --- |
| `numerics.py` | Models, density evolution, MN projection, observables, bounds, Richardson extrapolation |
| `run.py` | Paper parameters, execution, saved results, full validation |
| `plotting.py` | The five figures and their CSV data |
| `checks.py` | Independent checks and convergence comparisons |
| `requirements.txt` | NumPy, SciPy, Matplotlib versions |

No notebook, LaTeX installation, external data, or manuscript directory is required.

## Models and numerical method

The diffusion coefficient, mobility and inverse temperature are one. In coordinates `z = x - c(t)`, the potential is `U(z) = k|z|²/2 + λ|z|⁴/4`. In two dimensions the drift is `b = -∇U + ω(t)Rz`, where `R(x,y) = (-y,x)`. Both `λ = 0` and `λ = 0.25` are computed for every example.

| Case | Dimension | k | c(t) | ω(t) | Final time | Box in z | Cells per direction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `static` | 1 | 1 | 0 | 0 | 2 | [−8, 8] | 128, 256 |
| `rotating` | 2 | 1.5 | (0, 0) | 1/3 | 2 | [−6, 6]² | 96, 192 |
| `rotating_driven` | 2 | 1.5 | (0, 0) | sin(πt)/3 | 2 | [−6, 6]² | 96, 192 |
| `moving` | 2 | 2 | 0.5(cos(πt/2), sin(πt/2)) | 0.5 | 4 | [−6, 6]² | 96, 192 |

The initial density is proportional to `exp[-U(z) - a z₁]`. The tilt is `a = 1` for the fixed trap and both rotational protocols. In the moving trap, Brent's method chooses the tilt so that the initial mean position in the laboratory frame is zero. Initial densities are normalized on each grid.

The calculation proceeds as follows:

1. Evolve the full density with cell-centered Scharfetter–Gummel finite volumes and third-order strong-stability-preserving Runge–Kutta integration, SSPRK(3,3). The finite box has zero flux in the moving frame. The time step is at most `0.9 / max_exit_rate`, where the rate bound holds at every protocol time and Runge–Kutta stage. Output times are separated by 0.01.
2. Convert the face current to the laboratory frame: `J = J_relative + ċ ρ_face`, with the arithmetic mean of adjacent densities at each face. Solve the discrete weighted Poisson equation for the gradient component of `v = J/ρ_face`. A central value fixes the additive constant; density scaling conditions the sparse direct solve.
3. Evaluate excess EPR `E = ⟨|∇φ|²⟩`, housekeeping EPR `HK = ⟨|v−∇φ|²⟩`, total EPR, the source `B = ⟨∇φ·∂ₜb⟩`, and `G = ⟨|∂ₜb|²⟩¹ᐟ²`. Here the brackets denote the face-density weighted sum, and `∂ₜb` is taken at fixed laboratory position. The mean position uses the cell density.
4. Repeat the density solve independently at spacings `h` and `h/2`. Extrapolate each instantaneous observable as `(4 Q(h/2) − Q(h))/3` to remove its leading quadratic spatial error.
5. With `κ = k`, compute the theorem bound as `exp(−2κt)[E(0) + 2∫₀ᵗ exp(2κs) B(s) ds]` and the corollary bound as `exp(−2κt)[√E(0) + ∫₀ᵗ exp(κs) G(s) ds]²`, using cumulative Simpson quadrature on the extrapolated inputs.

`history_bounds()` receives the initial EPR, source and driving norm; it does not receive the EPR time series. Even when the theorem bound and excess EPR coincide analytically, the plotted curves are computed through these separate formulas. Their density and projection inputs are shared. Gaussian formulas are used only in validation. The constant-force plots show the bound from Theorem 1. The time-dependent rotation and moving-trap plots show the bounds from Theorem 2 and Corollary 1.

Approximations are the finite box, spatial and temporal discretization, discrete projection and quadrature, and Richardson extrapolation. No density floor, clipping, tail removal or mass renormalization is applied during evolution. Neither bound nor EPR is adjusted to enforce an inequality. Small signed differences in analytically coincident curves are retained.

## Validation

`python run.py` runs `core_checks()` and five independent density solves for each of the eight cases. The production pair is compared with a third grid of spacing `2h`, half the internal time-step cap, and a larger box at the same fine spacing. The larger half-widths are 9 in one dimension and 6.5 in two dimensions. The half-step and larger-box runs save outputs every 0.05; histories are reintegrated at matching output times for comparison. A separate comparison doubles the quadrature interval from 0.01 to 0.02. Harmonic results are checked against Gaussian moments whose mean evolves with an independent DOP853 integrator. Their bounds are also checked against independently integrated Gaussian driving histories. The checks use the actual model parameters, including custom rotation amplitudes and periods.

The small-grid checks test mass conservation, positivity, the laboratory-frame drift derivative, the sparse projection against dense weighted least squares, third-order time convergence, and analytically integrable driving histories. They also check the rotation period and its derivative, reject nonfinite solver output, and check that changing later EPR values leaves the bounds unchanged.

The report preserves measured convergence differences and signed bound gaps. Checks cover all reported observables, including the mean position and both bounds. Each bound has its own comparison scale; a quadrature discrepancy for Corollary 1 cannot relax the check for Theorem 2. All thresholds are empirical numerical criteria for the plotted accuracy, not rigorous error bounds. A failed check stops execution before figure generation.

For sinusoidal rotation, the driving norm contains `|cos(2πt/period)|`. Its zeros are points where the derivative changes discontinuously. At the default period, the production interval 0.01 places these points at boundaries of Simpson panels, whereas the coarser 0.02 comparison places them inside panels. The coarse comparison can therefore differ by more than the production error. The independent Gaussian check splits adaptive quadrature at these points and reports the production quadrature error separately.

Richardson extrapolation does not preserve positivity exactly: quantities that vanish analytically can have tiny negative extrapolated values. Raw EPRs are nonnegative, and signed extrapolated values are retained rather than clipped. Increasing the amplitude, shortening the period, extending the time interval or changing other parameters requires renewed convergence checks. Nonfinite inputs or solver results raise an error.

## License

No license has been specified.
