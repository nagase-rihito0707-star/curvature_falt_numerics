"""Common numerical method for the MN examples in the accompanying paper.

All cases, including harmonic potentials, solve the density equation with
Scharfetter--Gummel finite volumes and SSPRK(3,3).  EPRs are instantaneous
weighted projections of the physical current. Bounds are computed in a
separate function from the initial EPR and the driving history.

The finite box has zero relative-frame flux at its boundary. No clipping,
density floor, tail removal, or mass renormalization is used in evolution.
"""

from dataclasses import dataclass, replace
import time

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.optimize import brentq
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class Model:
    case: str
    dimension: int
    stiffness: float
    rotation_amplitude: float = 1.0 / 3.0  # shared default for constant and sinusoidal rotation
    rotation: float = 0.5
    radius: float = 0.5
    frequency: float = np.pi / 2
    initial_mean_x: float = 0.0
    rotation_period: float = 2.0  # period of the sinusoidal rotation in rotating_driven

    def protocol(self, t):
        if self.case == "static":
            return np.zeros(1), np.zeros(1), 0.0, 0.0
        if self.case == "rotating":
            return (np.zeros(2), np.zeros(2),
                    self.rotation_amplitude, 0.0)
        if self.case == "rotating_driven":
            rotation_frequency = 2*np.pi/self.rotation_period
            return (np.zeros(2), np.zeros(2),
                    self.rotation_amplitude * np.sin(rotation_frequency*t),
                    self.rotation_amplitude * rotation_frequency * np.cos(rotation_frequency*t))
        a = self.frequency * t
        c = self.radius * np.array([np.cos(a), np.sin(a)])
        cdot = self.radius * self.frequency * np.array([-np.sin(a), np.cos(a)])
        return c, cdot, self.rotation, 0.0


def model_for(case, **options):
    defaults = {"static": (1, 1.0), "rotating": (2, 1.5),
                "rotating_driven": (2, 1.5), "moving": (2, 2.0)}
    if case not in defaults:
        raise ValueError(f"Unknown example: {case}")
    dimension, stiffness = defaults[case]
    model = replace(Model(case, dimension, stiffness), **options)
    parameters = (model.stiffness, model.rotation_amplitude, model.rotation,
                  model.radius, model.frequency, model.initial_mean_x,
                  model.rotation_period)
    if not np.isfinite(parameters).all():
        raise ValueError("All model parameters must be finite.")
    if model.stiffness <= 0:
        raise ValueError("The stiffness must be positive.")
    if not np.isfinite(model.rotation_period) or model.rotation_period <= 0:
        raise ValueError("The rotation period must be finite and positive.")
    return model


def bernoulli(z):
    """z/(exp(z)-1), evaluated without cancellation near zero."""
    z = np.asarray(z, dtype=float)
    ans = np.empty_like(z)
    small = np.abs(z) < 1e-5
    v = z[small]
    ans[small] = 1 - v/2 + v*v/12 - v**4/720
    ans[~small] = z[~small] / np.expm1(z[~small])
    return ans


def history_bounds(times, initial_epr, source, driving_norm, kappa):
    """Evaluate theorem and corollary; never receives an EPR time series.

    source=<grad(phi),partial_t b> and driving_norm=||partial_t b||.
    Both use the physical drift differentiated at fixed laboratory position.
    """
    t = np.asarray(times, float)
    if (t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all()
            or t[0] != 0 or np.any(np.diff(t) <= 0)):
        raise ValueError("Bounds require finite increasing output times starting at zero.")
    if not np.isfinite([initial_epr, kappa]).all() or initial_epr < 0:
        raise ValueError("The initial EPR must be finite and nonnegative, and kappa finite.")
    for name, values in (("source", source), ("driving_norm", driving_norm)):
        values = np.asarray(values)
        if values.shape != t.shape or not np.isfinite(values).all():
            raise ValueError(f"{name} must have one finite value per output time.")
    decay = np.exp(-2*kappa*t)
    upper = decay * (float(initial_epr) + 2*cumulative_simpson(
        np.asarray(source)/decay, x=t, initial=0.0))
    corollary = (np.exp(-kappa*t) * (np.sqrt(float(initial_epr))
                 + cumulative_simpson(np.asarray(driving_norm)*np.exp(kappa*t),
                                      x=t, initial=0.0)))**2
    if not np.isfinite(upper).all() or not np.isfinite(corollary).all():
        raise RuntimeError("The history integral is nonfinite; check its numerical range.")
    return upper, corollary


class FiniteVolume:
    """Cell-centered density and face-centered physical currents."""

    def __init__(self, model, lam, n, half_width):
        if not np.isfinite([lam, n, half_width]).all() or int(n) != n:
            raise ValueError("Use finite grid parameters and an integer number of cells.")
        self.model, self.lam = model, float(lam)
        self.n, self.half_width = int(n), float(half_width)
        if self.n < 8 or self.n % 2 or self.half_width <= 0 or self.lam < 0:
            raise ValueError("Use an even n>=8, a positive box size, and lambda>=0.")
        self.d = model.dimension
        self.h = 2*self.half_width/self.n
        self.volume = self.h**self.d
        axis = -self.half_width + (np.arange(self.n)+0.5)*self.h
        self.coordinates = tuple(np.meshgrid(*([axis]*self.d), indexing="ij"))
        self.shape = (self.n,)*self.d
        self.size = self.n**self.d
        r2 = sum(x*x for x in self.coordinates)
        self.potential = 0.5*model.stiffness*r2 + 0.25*self.lam*r2*r2
        if not np.isfinite(self.potential).all():
            raise ValueError("The potential exceeds the finite numerical range.")
        nodes = np.arange(self.size).reshape(self.shape)
        self.edges = []
        for direction in range(self.d):
            lo, hi = [slice(None)]*self.d, [slice(None)]*self.d
            lo[direction], hi[direction] = slice(None, -1), slice(1, None)
            lo, hi = tuple(lo), tuple(hi)
            face = tuple(0.5*(x[lo]+x[hi]) for x in self.coordinates)
            rot = (np.zeros_like(face[0]) if self.d == 1 else
                   (-face[1] if direction == 0 else face[0]))
            self.edges.append(dict(lo=lo, hi=hi, axis=direction,
                                   i=nodes[lo].ravel(), j=nodes[hi].ravel(),
                                   jump=self.potential[hi]-self.potential[lo],
                                   face=face, rot=rot))
        self.i = np.concatenate([e["i"] for e in self.edges])
        self.j = np.concatenate([e["j"] for e in self.edges])
        self.rows = np.r_[self.i, self.j, self.i, self.j]
        self.cols = np.r_[self.i, self.j, self.j, self.i]
        # A global upper bound on every outgoing rate, including all RK stages.
        omega_max = (abs(model.rotation_amplitude) if model.case in ("rotating", "rotating_driven")
                     else abs(model.rotation) if model.case == "moving" else 0.)
        cdot_max = abs(model.radius*model.frequency) if model.case == "moving" else 0.
        exit_rates = np.zeros(self.shape)
        for e in self.edges:
            spread = self.h*(omega_max*np.abs(e["rot"])+cdot_max)
            right = bernoulli(e["jump"]-spread)/self.h**2
            left = bernoulli(-e["jump"]-spread)/self.h**2
            exit_rates[e["lo"]] += right
            exit_rates[e["hi"]] += left
        self.max_exit_rate = float(exit_rates.max())
        if not np.isfinite(self.max_exit_rate) or self.max_exit_rate <= 0:
            raise RuntimeError("The global outgoing-rate bound must be finite and positive.")
        self.positive_dt = 0.9/self.max_exit_rate
        self.fixed_rates = self.rates(0.) if model.case == "static" else None

    def rates(self, t):
        _, cdot, omega, _ = self.model.protocol(t)
        rates = []
        for e in self.edges:
            jump = e["jump"] - self.h*omega*e["rot"] + self.h*cdot[e["axis"]]
            rates.append((bernoulli(jump)/self.h**2,
                          bernoulli(-jump)/self.h**2))
        return rates

    def initial_density(self):
        x = self.coordinates[0]
        def density(tilt):
            logp = -self.potential-tilt*x
            p = np.exp(logp-logp.max())
            return p/(p.sum()*self.volume)
        if self.model.case == "moving":
            target = self.model.initial_mean_x-self.model.radius
            if not -self.half_width < target < self.half_width:
                raise ValueError("The initial mean must lie inside the box.")
            def error(tilt):
                return float(np.sum(density(tilt)*x)*self.volume-target)
            bound = 1.
            while error(-bound)*error(bound) > 0:
                bound *= 2
                if bound > 1e5:
                    raise RuntimeError("Cannot bracket the initial tilt.")
            tilt = brentq(error, -bound, bound, xtol=5e-14)
        else:
            tilt = 1.
        p = density(tilt)
        if not np.isfinite(p).all() or np.any(p <= 0):
            raise RuntimeError("Initial density underflow: reduce the finite box.")
        return p, float(tilt)

    def rhs(self, p, t):
        rates = self.fixed_rates if self.fixed_rates is not None else self.rates(t)
        out = np.zeros_like(p)
        for e, (right, left) in zip(self.edges, rates):
            transfer = right*p[e["lo"]]-left*p[e["hi"]]
            out[e["lo"]] -= transfer
            out[e["hi"]] += transfer
        return out

    def step(self, p, t, dt):
        if not np.isfinite([t, dt]).all() or dt <= 0:
            raise ValueError("The step time and positive step size must be finite.")
        if dt > self.positive_dt*(1+1e-12):
            raise ValueError("Time step exceeds the positivity bound.")
        q1 = p + dt*self.rhs(p, t)
        q2 = 0.75*p + 0.25*(q1+dt*self.rhs(q1, t+dt))
        return p/3 + (2/3)*(q2+dt*self.rhs(q2, t+dt/2))

    def physical_faces(self, p, t):
        """Return rho_face, physical J, and partial_t b at fixed laboratory x."""
        _, cdot, omega, domega = self.model.protocol(t)
        weights, currents, driving = [], [], []
        rates = self.fixed_rates if self.fixed_rates is not None else self.rates(t)
        for e, (right, left) in zip(self.edges, rates):
            weight = 0.5*(p[e["lo"]]+p[e["hi"]])
            relative_current = self.h*(right*p[e["lo"]]-left*p[e["hi"]])
            current = relative_current + cdot[e["axis"]]*weight
            if self.d == 1:
                db = np.zeros_like(weight)
            else:
                x, y = e["face"]
                r2 = x*x+y*y
                if e["axis"] == 0:
                    db = ((self.model.stiffness+self.lam*(r2+2*x*x))*cdot[0]
                          +(2*self.lam*x*y+omega)*cdot[1]-domega*y)
                else:
                    db = ((2*self.lam*x*y-omega)*cdot[0]
                          +(self.model.stiffness+self.lam*(r2+2*y*y))*cdot[1]
                          +domega*x)
            weights.append(weight.ravel())
            currents.append(current.ravel())
            driving.append(db.ravel())
        return np.concatenate(weights), np.concatenate(currents), np.concatenate(driving)

    def observe(self, p, t):
        if not np.isfinite(t) or not np.isfinite(p).all() or np.any(p <= 0):
            raise RuntimeError("Density is nonpositive or nonfinite; no clipping is allowed.")
        weight, current, db = self.physical_faces(p, t)
        if (not all(np.isfinite(a).all() for a in (weight, current, db))
                or np.any(weight <= 0)):
            raise RuntimeError("Face densities, currents, or driving are invalid.")
        velocity = current/weight
        coeff = weight/self.h**2
        L = coo_matrix((np.r_[coeff, coeff, -coeff, -coeff],
                        (self.rows, self.cols)), shape=(self.size, self.size)).tocsr()
        rhs = (np.bincount(self.j, weights=current/self.h, minlength=self.size)
               -np.bincount(self.i, weights=current/self.h, minlength=self.size))
        flat = p.ravel()
        pin = np.ravel_multi_index((self.n//2,)*self.d, self.shape)
        gauge = np.zeros(self.size)
        gauge[pin] = flat[pin]/self.h**2
        invsqrt = 1/np.sqrt(flat)
        scale = diags(invsqrt)
        matrix = scale@(L+diags(gauge))@scale
        if not np.isfinite(matrix.data).all() or not np.isfinite(rhs*invsqrt).all():
            raise RuntimeError("The scaled Poisson system is nonfinite.")
        phi = invsqrt*spsolve(matrix.tocsc(), rhs*invsqrt)
        if not np.isfinite(phi).all():
            raise RuntimeError("The Poisson solver returned a nonfinite potential.")
        gradient = (phi[self.j]-phi[self.i])/self.h
        if not np.isfinite(gradient).all() or not np.isfinite(velocity).all():
            raise RuntimeError("The physical or projected velocity is nonfinite.")
        housekeeping = velocity-gradient
        E = float(np.dot(weight, gradient**2)*self.volume)
        HK = float(np.dot(weight, housekeeping**2)*self.volume)
        total = float(np.dot(weight, velocity**2)*self.volume)
        source = float(np.dot(weight, gradient*db)*self.volume)
        norm = float(np.sqrt(np.dot(weight, db**2)*self.volume))
        c = self.model.protocol(t)[0]
        mean = c + np.array([np.sum(p*x)*self.volume for x in self.coordinates])
        boundary = np.zeros(self.shape, dtype=bool)
        for axis in range(self.d):
            sl = [slice(None)]*self.d
            sl[axis] = [0, -1]
            boundary[tuple(sl)] = True
        diagnostics = dict(
            mass_error=abs(float(p.sum()*self.volume)-1),
            negative_mass=float(-np.minimum(p, 0).sum()*self.volume),
            edge_mass=float(p[boundary].sum()*self.volume),
            boundary_density=float(p[boundary].max()),
            poisson_residual=float(np.linalg.norm((L@phi-rhs)*invsqrt)*np.sqrt(self.volume)),
            orthogonality_error=abs(float(np.dot(weight, gradient*housekeeping)*self.volume)),
            decomposition_error=abs(total-E-HK),
        )
        if (not np.isfinite([E, HK, total, source, norm]).all()
                or not np.isfinite(mean).all()
                or not np.isfinite(list(diagnostics.values())).all()):
            raise RuntimeError("An observable or numerical diagnostic is nonfinite.")
        return dict(E=E, HK=HK, total=total, B=source, G=norm, mean=mean), diagnostics


def solve_case(case, lam, times, n=96, half_width=6., time_step_scale=1., **model_options):
    """Solve one initial-value problem without using harmonic closed forms."""
    started = time.perf_counter()
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or len(times) < 3 or not np.isfinite(times).all()
            or times[0] != 0 or np.any(np.diff(times) <= 0)):
        raise ValueError("At least three increasing output times starting at zero are needed.")
    if not 0 < time_step_scale <= 1:
        raise ValueError("time_step_scale must be in (0,1].")
    model = model_for(case, **model_options)
    grid = FiniteVolume(model, lam, n, half_width)
    p, initial_tilt = grid.initial_density()
    records, diagnostics = [], {}
    min_dt, max_dt, steps_count = np.inf, 0., 0
    def record(t):
        data, checks = grid.observe(p, t)
        records.append(data)
        for key, value in checks.items():
            if not np.isfinite(value):
                raise RuntimeError(f"Nonfinite numerical diagnostic: {key}")
            diagnostics[key] = max(diagnostics.get(key, 0.), value)
    record(times[0])
    for ta, tb in zip(times[:-1], times[1:]):
        steps = max(1, int(np.ceil((tb-ta)/(grid.positive_dt*time_step_scale))))
        dt = (tb-ta)/steps
        min_dt, max_dt = min(min_dt, dt), max(max_dt, dt)
        for k in range(steps):
            p = grid.step(p, ta+k*dt, dt)
        steps_count += steps
        record(tb)
    data = {key: np.asarray([row[key] for row in records]) for key in records[0]}
    upper, corollary = history_bounds(times, data["E"][0], data["B"], data["G"], model.stiffness)
    if diagnostics["mass_error"] > 2e-9 or diagnostics["poisson_residual"] > 2e-8:
        raise RuntimeError(f"Conservation/projection diagnostics failed: {diagnostics}")
    if diagnostics["decomposition_error"] > 2e-8:
        raise RuntimeError(f"EPR decomposition failed: {diagnostics}")
    diagnostics.update(min_dt=float(min_dt), max_dt=float(max_dt), internal_steps=steps_count,
                       positivity_cfl=float(max_dt*grid.max_exit_rate),
                       elapsed_seconds=time.perf_counter()-started)
    return dict(t=times, **data, hk=data["HK"].copy(), upper=upper, corollary=corollary,
                n=n, h=grid.h, half_width=half_width, lam=float(lam), case=case,
                initial_tilt=initial_tilt, diagnostics=diagnostics, **diagnostics,
                model_options=model_options,
                method="SG finite volume / SSPRK3 / physical-current weighted Poisson / Simpson")


def combine(coarse, fine):
    """Extrapolate instantaneous observables, then integrate the two bounds.

    Both inputs are independent density solves on the same box and time grid,
    with twice as many cells per direction in the fine calculation.
    """
    if (fine["case"] != coarse["case"] or fine["lam"] != coarse["lam"]
            or fine["n"] != 2*coarse["n"]
            or fine["half_width"] != coarse["half_width"]
            or fine["model_options"] != coarse["model_options"]
            or not np.array_equal(fine["t"], coarse["t"])):
        raise ValueError("Richardson extrapolation requires matching h and h/2 solves.")
    result = dict(fine)
    result["grid_change"] = {}
    for key in ("E", "HK", "total", "B", "G", "mean"):
        result["grid_change"][key] = float(np.max(np.abs(fine[key]-coarse[key])))
        result[key] = (4*fine[key]-coarse[key])/3
    result["hk"] = result["HK"].copy()
    model = model_for(fine["case"], **fine["model_options"])
    result["upper"], result["corollary"] = history_bounds(
        fine["t"], result["E"][0], result["B"], result["G"], model.stiffness)
    result["diagnostics"] = {"coarse": coarse["diagnostics"], "fine": fine["diagnostics"]}
    result["coarse_n"], result["fine_n"] = coarse["n"], fine["n"]
    result["method"] += " / two-density-grid Richardson"
    return result
