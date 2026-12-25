"""Independent checks of the numerical method and its convergence.

Run ``python checks.py`` for small-grid checks. The full-grid comparisons are
called by ``run.py`` and report observed differences, not rigorous
error bounds. Reference solutions are never used to generate the figures.
"""

import json

import numpy as np
from scipy.integrate import quad, solve_ivp

from numerics import FiniteVolume, combine, history_bounds, model_for, solve_case

CASES = ("static", "rotating", "rotating_driven", "moving")
OBSERVABLES = ("E", "HK", "total", "B", "G", "mean", "upper", "corollary")
# Empirical acceptance criteria for the paper's dimensionless examples. These
# are resolution checks, not certified bounds on the error of the continuum PDE.
TOLERANCES = dict(spatial=3e-3, time=2e-5, domain=2e-5, gaussian=2e-4,
                  gaussian_quadrature=2e-6,
                  output_quadrature={"upper": 2e-5, "corollary": 1e-3})


def _require(condition, message):
    """Keep validation active even when Python is invoked with -O."""
    if not condition:
        raise RuntimeError(message)


def _rejects(call):
    try:
        call()
    except (ValueError, RuntimeError, FloatingPointError):
        return
    raise RuntimeError("A nonfinite numerical input was accepted.")


def _close(actual, expected, atol=1e-11, rtol=1e-10):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


def _drift(model, lam, positions, t):
    """Continuum drift at fixed laboratory positions."""
    z = positions - model.protocol(t)[0][:, None]
    value = -(model.stiffness + lam*np.sum(z*z, axis=0))*z
    if model.dimension == 2:
        value += model.protocol(t)[2]*np.vstack((-z[1], z[0]))
    return value


def core_checks():
    """Check conservation, frame conversion, projection, time order and bounds."""
    maxima = dict(mass_error=0., drift_derivative_error=0., projection_error=0.)
    for case in CASES:
        for lam in (0., .25):
            model = model_for(case)
            grid = FiniteVolume(model, lam, n=8, half_width=2.)
            p, _ = grid.initial_density()
            p *= 1 + .08*np.sin(grid.coordinates[0])
            p /= p.sum()*grid.volume
            for t in (0., .37, np.pi/2, np.pi, 4.):
                # Recover the generator by its action on the coordinate basis.
                generator = np.column_stack([
                    grid.rhs(e.reshape(grid.shape), t).ravel()
                    for e in np.eye(grid.size)])
                offdiag = generator.copy()
                np.fill_diagonal(offdiag, 0.)
                _require(offdiag.min() >= 0., "Negative transition rate.")
                _require(generator.diagonal().max() <= 0., "Positive generator diagonal.")
                _close(generator.sum(axis=0), 0., atol=2e-14)
                _require((-generator.diagonal()).max() <= grid.max_exit_rate*(1+1e-14),
                         "Outgoing rate exceeds the time-step bound.")
                dt = grid.positive_dt
                q1 = p + dt*grid.rhs(p, t)
                q2 = .75*p + .25*(q1 + dt*grid.rhs(q1, t+dt))
                q3 = p/3 + (2/3)*(q2 + dt*grid.rhs(q2, t+dt/2))
                for q in (q1, q2, q3):
                    error = abs(float(q.sum()*grid.volume)-1.)
                    maxima["mass_error"] = max(maxima["mass_error"], error)
                    _require(q.min() > 0. and error < 1e-13,
                             "Runge--Kutta stage violates positivity or conservation.")
                _close(grid.step(p, t, dt), q3, atol=0., rtol=0.)
            if case == "static":
                equilibrium = np.exp(-grid.potential)
                equilibrium /= equilibrium.sum()*grid.volume
                _close(grid.rhs(equilibrium, 0.), 0., atol=2e-14)

            t, epsilon = .63, 2e-6
            weight, current, db = grid.physical_faces(p, t)
            center, speed, _, _ = model.protocol(t)
            expected_current, expected_db = [], []
            for edge, (right, left) in zip(grid.edges, grid.rates(t)):
                axis, lo, hi = edge["axis"], edge["lo"], edge["hi"]
                flux = grid.h*(right*p[lo]-left*p[hi])
                expected_current.append((flux + speed[axis]*(p[lo]+p[hi])/2).ravel())
                x = np.vstack([z.ravel() for z in edge["face"]]) + center[:, None]
                derivative = (_drift(model, lam, x, t+epsilon)
                              - _drift(model, lam, x, t-epsilon))/(2*epsilon)
                expected_db.append(derivative[axis])
            _close(current, np.concatenate(expected_current))
            expected_db = np.concatenate(expected_db)
            _close(db, expected_db, atol=2e-8, rtol=2e-8)
            maxima["drift_derivative_error"] = max(
                maxima["drift_derivative_error"], float(np.max(abs(db-expected_db))))

            # A dense least-squares reference avoids the sparse Laplacian,
            # gauge choice and scaling used in the production Poisson solve.
            gradient = np.zeros((len(weight), grid.size))
            gradient[np.arange(len(weight)), grid.i] = -1/grid.h
            gradient[np.arange(len(weight)), grid.j] = 1/grid.h
            velocity = current/weight
            phi = np.linalg.lstsq(np.sqrt(weight)[:, None]*gradient,
                                 np.sqrt(weight)*velocity, rcond=None)[0]
            projected = np.sum(gradient*phi[None, :], axis=1)
            residual = velocity-projected
            expected = dict(E=np.sum(weight*projected**2)*grid.volume,
                            HK=np.sum(weight*residual**2)*grid.volume,
                            total=np.sum(weight*velocity**2)*grid.volume,
                            B=np.sum(weight*projected*db)*grid.volume,
                            G=np.sqrt(np.sum(weight*db**2)*grid.volume))
            measured, diagnostics = grid.observe(p, t)
            for key, value in expected.items():
                _close(measured[key], value, atol=2e-10, rtol=2e-10)
                maxima["projection_error"] = max(
                    maxima["projection_error"], float(abs(measured[key]-value)))
            _close(measured["total"], measured["E"]+measured["HK"], atol=2e-11)
            _require(diagnostics["poisson_residual"] < 2e-10,
                     "Poisson residual is too large.")

    # Check the nondefault period as well as its fixed-position derivative.
    model = model_for("rotating_driven", rotation_amplitude=.41, rotation_period=1.3)
    for t in (0., .17, .325, .78, 1.3):
        frequency = 2*np.pi/1.3
        _, _, omega, derivative = model.protocol(t)
        _close(omega, .41*np.sin(frequency*t))
        _close(derivative, .41*frequency*np.cos(frequency*t))
        _close(model.protocol(t+1.3)[2], omega)
        epsilon = 1e-6
        numerical = (model.protocol(t+epsilon)[2]-model.protocol(t-epsilon)[2])/(2*epsilon)
        _close(derivative, numerical, atol=2e-9, rtol=2e-9)
    grid = FiniteVolume(model, .25, n=8, half_width=2.)
    density, _ = grid.initial_density()
    t, epsilon = .21, 1e-6
    measured_db = grid.physical_faces(density, t)[2]
    expected_db = []
    for edge in grid.edges:
        x = np.vstack([z.ravel() for z in edge["face"]])
        expected_db.append(((_drift(model, .25, x, t+epsilon)
                             - _drift(model, .25, x, t-epsilon))/(2*epsilon))[edge["axis"]])
    _close(measured_db, np.concatenate(expected_db), atol=2e-8, rtol=2e-8)

    # Regression for a failed sparse solve: NaN must not be hidden by max().
    from unittest.mock import patch
    with patch("numerics.spsolve", return_value=np.full(grid.size, np.nan)):
        _rejects(lambda: grid.observe(density, .21))

    bad_density = density.copy()
    bad_density.flat[0] = np.nan
    _rejects(lambda: grid.observe(bad_density, 0.))
    for times in ([0., .01, np.nan], [0., .01, np.inf]):
        _rejects(lambda times=times: solve_case("static", 0., times, n=8, half_width=2.))
    for options in ({"stiffness": np.nan}, {"stiffness": np.inf}):
        _rejects(lambda options=options: solve_case(
            "static", 0., [0., .01, .02], n=8, half_width=2., **options))
    _rejects(lambda: solve_case("static", np.nan, [0., .01, .02], n=8, half_width=2.))

    grid = FiniteVolume(model_for("moving"), .25, n=8, half_width=2.)
    p, _ = grid.initial_density()
    start, stop = .37, .57
    reference = solve_ivp(lambda t, y: grid.rhs(y.reshape(grid.shape), t).ravel(),
                          (start, stop), p.ravel(), method="DOP853",
                          rtol=3e-13, atol=3e-15)
    _require(reference.success, reference.message)
    errors = []
    minimum_steps = int(np.ceil((stop-start)/grid.positive_dt))
    for count in (2*minimum_steps, 4*minimum_steps, 8*minimum_steps):
        q, dt = p.copy(), (stop-start)/count
        for k in range(count):
            q = grid.step(q, start+k*dt, dt)
        errors.append(float(np.sum(abs(q.ravel()-reference.y[:, -1]))*grid.volume))
    ratios = [a/b for a, b in zip(errors[:-1], errors[1:])]
    _require(min(ratios) > 6.5, f"Third-order time convergence failed: {errors}, {ratios}")

    t = np.linspace(0., 1., 101)
    kappa, initial, amplitude, norm = 1.7, .8, -.7, .4
    upper, corollary = history_bounds(t, initial, amplitude*np.exp(-2*kappa*t),
                                      norm*np.exp(-kappa*t), kappa)
    # The negative source also detects clipping of the theorem's right side.
    _close(upper, np.exp(-2*kappa*t)*(initial+2*amplitude*t), 3e-15, 3e-15)
    _close(corollary, np.exp(-2*kappa*t)*(np.sqrt(initial)+norm*t)**2, 3e-15, 3e-15)
    result = solve_case("moving", .25, np.linspace(0., .12, 7), n=8, half_width=2.)
    arguments = (result["t"], result["E"][0], result["B"], result["G"], 2.)
    original = history_bounds(*arguments)
    _require(all(np.array_equal(a, result[key])
                 for a, key in zip(original, ("upper", "corollary"))),
             "Stored bounds differ from the history calculation.")
    result["E"][1:] = np.linspace(1e5, 1e8, len(result["E"])-1)
    perturbed = history_bounds(result["t"], result["E"][0], result["B"], result["G"], 2.)
    _require(all(np.array_equal(a, b) for a, b in zip(original, perturbed)),
             "Bounds depend on later excess EPR values.")
    changed = history_bounds(result["t"], result["E"][0], result["B"]+.1, result["G"], 2.)
    _require(np.max(abs(changed[0]-original[0])) > 1e-3, "Source does not affect the theorem bound.")
    _require(np.array_equal(changed[1], original[1]), "Source affects the norm bound.")
    custom = solve_case("static", .25, np.linspace(0., .04, 5), n=8,
                        half_width=2., stiffness=2.)
    sampled = _sample(custom, custom["t"])
    _close(sampled["upper"], custom["upper"], atol=0., rtol=0.)
    _close(sampled["corollary"], custom["corollary"], atol=0., rtol=0.)
    custom_reference = gaussian_reference("moving", np.array([0., .03]),
                                           {"initial_mean_x": .17, "radius": .4})
    _close(custom_reference["mean"][0], [.17, 0.], atol=0., rtol=0.)
    return dict(passed=True, **maxima, time_refinement_ratios=ratios,
                analytic_histories=True, bounds_independent_of_later_epr=True,
                nonfinite_inputs_rejected=True, nonfinite_solver_output_rejected=True,
                rotation_period_derivative=True,
                custom_model_options=True)


def gaussian_reference(case, times, model_options=None):
    """Harmonic moments and independently integrated bounds on the whole space.

    The mean is integrated by DOP853 with dense output. Bound histories use
    adaptive quadrature, not ``history_bounds``. For sinusoidal
    rotation, zeros of cos(2*pi*t/period) split the driving-norm cusps. For the
    paper's period 2 these lie at 0.5 and 1.5, between the even nodes of the
    0.02 comparison mesh. That mesh can therefore give a visibly larger
    Simpson error than the production 0.01 mesh, without changing the PDE.
    """
    model = model_for(case, **(model_options or {}))
    times = np.asarray(times, float)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or times[0] != 0. or np.any(np.diff(times) <= 0)):
        raise ValueError("Reference times must be finite and increase from zero.")
    initial = np.zeros(model.dimension)
    if case == "moving":
        initial[0] = model.initial_mean_x
    else:
        initial[0] = -1/model.stiffness

    def rotate(z):
        return np.array([-z[1], z[0]]) if model.dimension == 2 else np.zeros(1)

    def rhs(t, mean):
        center, _, omega, _ = model.protocol(t)
        z = mean-center
        return -model.stiffness*z + omega*rotate(z)

    solution = solve_ivp(rhs, (0., times[-1]), initial, t_eval=times,
                         method="DOP853", rtol=2e-13, atol=2e-14, dense_output=True)
    _require(solution.success, solution.message)

    def moment(t):
        mean = solution.sol(t)
        center, speed, omega, domega = model.protocol(t)
        velocity = rhs(t, mean)
        db = model.stiffness*speed - omega*rotate(speed) + domega*rotate(mean-center)
        hk = 2*omega**2/model.stiffness if model.dimension == 2 else 0.
        return (velocity@velocity, hk, velocity@db,
                np.sqrt(db@db + 2*domega**2/model.stiffness))

    rows = [moment(t) for t in times]
    epr, hk, source, norm = np.asarray(rows).T
    cusps = np.array([])
    if case == "rotating_driven":
        count = int(np.ceil(2*times[-1]/model.rotation_period))+1
        cusps = model.rotation_period*(.25+.5*np.arange(count))
        cusps = cusps[(cusps > 0.) & (cusps < times[-1])]
    integrals = np.zeros((len(times), 2))
    estimated_errors = np.zeros(2)
    kappa = model.stiffness
    for index, (start, stop) in enumerate(zip(times[:-1], times[1:]), 1):
        points = cusps[(cusps > start) & (cusps < stop)].tolist()
        for component, exponent, field in ((0, 2*kappa, 2), (1, kappa, 3)):
            value, error = quad(lambda t: np.exp(exponent*t)*moment(t)[field],
                                start, stop, points=points, epsabs=2e-12,
                                epsrel=2e-12, limit=100)
            integrals[index, component] = integrals[index-1, component]+value
            estimated_errors[component] += error
    upper = np.exp(-2*kappa*times)*(epr[0]+2*integrals[:, 0])
    corollary = (np.exp(-kappa*times)*(np.sqrt(epr[0])+integrals[:, 1]))**2
    _require(np.isfinite(integrals).all() and np.isfinite(upper).all()
             and np.isfinite(corollary).all(), "Nonfinite Gaussian bound reference.")
    simpson = history_bounds(times, epr[0], source, norm, kappa)
    quadrature_errors = {key: float(np.max(abs(approx-exact)))
                         for key, approx, exact in zip(
                             ("upper", "corollary"), simpson, (upper, corollary))}
    return dict(E=epr, HK=hk, total=epr+hk, B=source, G=norm, mean=solution.y.T,
                upper=upper, corollary=corollary,
                simpson_vs_quad=quadrature_errors, norm_cusp_times=cusps.tolist(),
                quad_accumulated_error_estimates=estimated_errors.tolist())


def _errors(a, b):
    return {key: float(np.max(abs(a[key]-b[key])))
            for key in OBSERVABLES
            if key in a and key in b}


def _sample(result, times):
    """Recompute both histories after selecting common output times."""
    indices = np.abs(result["t"][:, None]-np.asarray(times)[None, :]).argmin(axis=0)
    _close(result["t"][indices], times, atol=1e-14, rtol=1e-14)
    sampled = {key: value[indices] if isinstance(value, np.ndarray)
               and value.ndim > 0 and len(value) == len(result["t"]) else value
               for key, value in result.items()}
    sampled["upper"], sampled["corollary"] = history_bounds(
        sampled["t"], sampled["E"][0], sampled["B"], sampled["G"],
        model_for(result["case"], **result.get("model_options", {})).stiffness)
    return sampled


def validate_case(coarse, fine, third, half_step, enlarged):
    """Compare three grids, half time step, larger box and output quadrature.

    ``third`` has twice the coarse spacing; ``half_step`` and ``enlarged``
    have the fine spacing. Domain enlargement retains spatial spacing but
    can change the global positivity step cap. Raw runs are never clipped.
    """
    raw_runs = (coarse, fine, third, half_step, enlarged)
    for result in raw_runs:
        if (result["case"] != fine["case"] or result["lam"] != fine["lam"]
                or result.get("model_options", {}) != fine.get("model_options", {})):
            raise ValueError("Convergence runs must use the same physical model.")
        times = np.asarray(result["t"])
        if (times.ndim != 1 or len(times) < 3 or not np.isfinite(times).all()
                or times[0] != 0. or np.any(np.diff(times) <= 0)):
            raise ValueError("Invalid times in a convergence run.")
        for key in OBSERVABLES:
            if len(result[key]) != len(times) or not np.isfinite(result[key]).all():
                raise ValueError(f"Invalid {key} in a convergence run.")
    if (not np.isclose(half_step["h"], fine["h"], rtol=1e-14, atol=0.)
            or half_step["half_width"] != fine["half_width"]
            or not np.isclose(enlarged["h"], fine["h"], rtol=1e-14, atol=0.)
            or enlarged["half_width"] <= fine["half_width"]):
        raise ValueError("Time/domain comparisons must preserve the fine spacing and enlarge the box.")
    if not half_step["diagnostics"]["max_dt"] < fine["diagnostics"]["max_dt"]:
        raise ValueError("The time-refinement run did not reduce the internal time step.")
    production, previous = combine(coarse, fine), combine(third, coarse)
    spatial = _errors(production, previous)
    time = _errors(half_step, _sample(fine, half_step["t"]))
    domain = _errors(enlarged, _sample(fine, enlarged["t"]))
    sampled = _sample(production, production["t"][::2])
    quadrature = {key: float(np.max(abs(production[key][::2]-sampled[key])))
                  for key in ("upper", "corollary")}
    raw_changes = [float(np.max(abs(a["E"]-b["E"])))
                   for a, b in ((third, coarse), (coarse, fine))]
    gaps = {key: float(np.min(production[key][1:]-production["E"][1:]))
            for key in ("upper", "corollary")}
    # Keep the two bounds' uncertainty estimates separate. In particular,
    # the coarse Simpson norm integral can straddle a cusp and must not
    # relax the test of the theorem's smooth signed driving integral.
    scales = {key: max(1e-8, spatial["E"]+spatial[key],
                       2*(time["E"]+time[key]),
                       2*(domain["E"]+domain[key]), 2*quadrature[key])
              for key in ("upper", "corollary")}
    diagnostics = [result["diagnostics"] for result in raw_runs]
    refinement_ratio = raw_changes[0]/raw_changes[1] if raw_changes[1] else None
    second_order = (max(raw_changes) < 1e-8 or
                    (refinement_ratio is not None and 3. <= refinement_ratio <= 5.))
    checks = dict(
        finite=all(np.isfinite(production[key]).all()
                   for key in ("E", "HK", "total", "B", "G", "mean", "upper", "corollary")),
        raw_epr_nonnegative=all(float(result[key].min()) >= 0.
                                for result in raw_runs for key in ("E", "HK", "total")),
        mass_conserved=all(d["mass_error"] < 2e-9 for d in diagnostics),
        projection_solved=all(d["poisson_residual"] < 2e-8 for d in diagnostics),
        decomposition_satisfied=all(d["decomposition_error"] < 2e-8 for d in diagnostics),
        orthogonality_satisfied=all(d["orthogonality_error"] < 2e-8 for d in diagnostics),
        grid_difference_reduced=raw_changes[1] < raw_changes[0] or max(raw_changes) < 1e-8,
        quadratic_grid_convergence=second_order)
    for key in OBSERVABLES:
        checks[f"space_{key}"] = spatial[key] < TOLERANCES["spatial"]
        checks[f"time_{key}"] = time[key] < TOLERANCES["time"]
        checks[f"domain_{key}"] = domain[key] < TOLERANCES["domain"]
    for key in ("upper", "corollary"):
        checks[f"output_quadrature_{key}"] = quadrature[key] < TOLERANCES["output_quadrature"][key]
        checks[f"bound_comparison_{key}"] = gaps[key] >= -scales[key]
    report = dict(grids=[third["n"], coarse["n"], fine["n"]],
                  raw_E_refinement_ratio=refinement_ratio,
                  extrapolated_grid_change=spatial, half_time_step_change=time,
                  larger_domain_change=domain, output_quadrature_change=quadrature,
                  minimum_bound_gaps=gaps, comparison_scales=scales,
                  acceptance_tolerances=TOLERANCES,
                  interpretation="Empirical resolution checks; no rigorous continuum error bound.",
                  model_options=fine.get("model_options", {}),
                  diagnostics={name: result["diagnostics"] for name, result in zip(
                      ("coarse", "fine", "third", "half_step", "enlarged"), raw_runs)})
    if fine["lam"] == 0.:
        reference = gaussian_reference(fine["case"], production["t"],
                                       fine.get("model_options", {}))
        report["gaussian_reference_errors"] = _errors(production, reference)
        raw_errors = [_errors(run, reference)["E"] for run in (third, coarse, fine)]
        report["raw_gaussian_E_errors"] = raw_errors
        report["independently_computed_theorem_gap"] = float(
            np.max(abs(production["upper"]-production["E"])))
        for key, error in report["gaussian_reference_errors"].items():
            checks[f"gaussian_{key}"] = error < TOLERANCES["gaussian"]
        report["gaussian_simpson_vs_quad"] = reference["simpson_vs_quad"]
        report["driving_norm_cusp_times"] = reference["norm_cusp_times"]
        report["quad_accumulated_error_estimates"] = reference["quad_accumulated_error_estimates"]
        for key, error in reference["simpson_vs_quad"].items():
            checks[f"gaussian_quadrature_{key}"] = error < TOLERANCES["gaussian_quadrature"]
        checks["gaussian_refinement"] = all(a > b for a, b in zip(raw_errors[:-1], raw_errors[1:]))
    report["checks"] = {key: bool(value) for key, value in checks.items()}
    report["passed"] = all(report["checks"].values())
    return report


if __name__ == "__main__":
    print(json.dumps(core_checks(), indent=2))
