"""Reproduce and validate the four MN protocols and five numerical figures."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform

# Each worker solves one grid; avoid also parallelizing small BLAS calls.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import scipy

from numerics import combine, model_for, solve_case


CONFIG = {
    "static": dict(n=128, half_width=8., stop=2.),
    "rotating": dict(n=96, half_width=6., stop=2.),
    "rotating_driven": dict(n=96, half_width=6., stop=2.),
    "moving": dict(n=96, half_width=6., stop=4.),
}
LAMBDAS = (0., .25)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


CODE_HASH = digest(Path(__file__).with_name("numerics.py"))
VALIDATION_HASH = hashlib.sha256(b"".join(
    Path(__file__).with_name(name).read_bytes()
    for name in ("numerics.py", "run.py", "checks.py"))).hexdigest()


def configuration(options):
    return dict(grids=CONFIG, lambdas=list(LAMBDAS), model_options=options,
                models={case: asdict(model_for(case, **options[case])) for case in CONFIG})


def save_result(path, result):
    arrays = {k: v for k, v in result.items() if isinstance(v, np.ndarray)}
    metadata = {k: v for k, v in result.items() if k not in arrays}
    temporary = path.with_name(f"{path.stem}.{os.getpid()}.partial.npz")
    try:
        np.savez_compressed(temporary, **arrays, metadata=json.dumps(metadata, allow_nan=False))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_result(path):
    with np.load(path, allow_pickle=False) as data:
        result = {k: data[k].copy() for k in data.files if k != "metadata"}
        result.update(json.loads(str(data["metadata"])))
    return result


def cached_solve(task):
    output, job, options = task
    case, lam, n, half_width, spacing, scale = job
    stop = CONFIG[case]["stop"]
    identity = dict(code_sha256=CODE_HASH, case=case, lam=lam, n=n,
                    half_width=half_width, stop=stop, spacing=spacing,
                    time_step_scale=scale, model=asdict(model_for(case, **options)))
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    cache = output / "data" / f"{case}_lambda{lam:g}_n{n}_{key}.npz"
    if cache.exists():
        result = load_result(cache)
        if result.get("run_identity") != identity:
            raise RuntimeError(f"Cached parameters do not match: {cache}")
        return job, result
    print(f"Solving {case}, lambda={lam:g}, n={n}, L={half_width:g}, "
          f"output dt={spacing:g}, step scale={scale:g}", flush=True)
    times = np.linspace(0, stop, int(round(stop/spacing))+1)
    result = solve_case(case, lam, times, n, half_width, scale, **options)
    result["run_identity"] = identity
    save_result(cache, result)
    return job, result


def reproduce(output, workers, options):
    from checks import core_checks, validate_case

    core = core_checks()
    jobs = []
    for case, c in CONFIG.items():
        for lam in LAMBDAS:
            for n in (c["n"]//2, c["n"], 2*c["n"]):
                jobs.append((case, lam, n, c["half_width"], .01, 1.))
            jobs.append((case, lam, 2*c["n"], c["half_width"], .05, .5))
            enlarged_n = 288 if case == "static" else 208
            enlarged_width = enlarged_n*c["half_width"]/(2*c["n"])
            jobs.append((case, lam, enlarged_n, enlarged_width, .05, 1.))
    tasks = [(output, job, options[job[0]]) for job in jobs]
    if workers == 1:
        runs = dict(map(cached_solve, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            runs = dict(pool.map(cached_solve, tasks))

    results, reports, files = {}, {}, {}
    for case, c in CONFIG.items():
        results[case] = {}
        for lam in LAMBDAS:
            def get(n, width=c["half_width"], spacing=.01, scale=1.):
                return runs[(case, lam, n, width, spacing, scale)]
            coarse, fine = get(c["n"]), get(2*c["n"])
            third = get(c["n"]//2)
            half_step = get(2*c["n"], spacing=.05, scale=.5)
            enlarged_n = 288 if case == "static" else 208
            enlarged = get(enlarged_n, enlarged_n*c["half_width"]/(2*c["n"]), .05)
            result = combine(coarse, fine)
            if case == "moving":
                model = model_for(case, **options[case])
                result["center"] = np.asarray([model.protocol(t)[0] for t in result["t"]])
            results[case][lam] = result
            path = output / "data" / f"{case}_lambda{lam:g}.npz"
            save_result(path, result)
            files[str(path.relative_to(output))] = digest(path)
            reports[f"{case},lambda={lam:g}"] = validate_case(coarse, fine, third, half_step, enlarged)
    report = dict(code_sha256=CODE_HASH, validation_sha256=VALIDATION_HASH,
                  configuration=configuration(options), data_sha256=files,
                  environment=dict(python=platform.python_version(), numpy=np.__version__,
                                   scipy=scipy.__version__, platform=platform.platform()),
                  core=core, cases=reports,
                  passed=core["passed"] and all(r["passed"] for r in reports.values()))
    path = output / "validation.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    if not report["passed"]:
        raise RuntimeError(f"Numerical validation failed; see {path}.")
    return results


def validated_results(output, options):
    """Require current checks, matching parameters, and the exact validated data."""
    report = json.loads((output / "validation.json").read_text())
    if (not report["passed"] or report.get("validation_sha256") != VALIDATION_HASH
            or report.get("configuration") != configuration(options)):
        raise RuntimeError("Run without --plot-only to validate this code and configuration first.")
    expected = {f"data/{case}_lambda{lam:g}.npz" for case in CONFIG for lam in LAMBDAS}
    if set(report.get("data_sha256", {})) != expected:
        raise RuntimeError("The validation record does not cover all saved results.")
    for name, expected_hash in report["data_sha256"].items():
        if digest(output / name) != expected_hash:
            raise RuntimeError(f"Saved data changed after validation: {name}")
    return {case: {lam: load_result(output / "data" / f"{case}_lambda{lam:g}.npz")
                   for lam in LAMBDAS} for case in CONFIG}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"), help="output directory (default: results)")
    parser.add_argument("--workers", type=int, default=2, help="parallel grid solves (default: 2)")
    parser.add_argument("--rotation-amplitude", type=float, help="rotation amplitude (default: 1/3)")
    parser.add_argument("--rotation-period", type=float, help="sinusoidal rotation period (default: 2)")
    parser.add_argument("--plot-only", action="store_true", help="redraw previously validated saved results")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    (args.output / "data").mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        report = json.loads((args.output / "validation.json").read_text())
        options = report["configuration"]["model_options"]
    else:
        options = {case: {} for case in CONFIG}
    if args.rotation_amplitude is not None:
        for case in ("rotating", "rotating_driven"):
            options[case]["rotation_amplitude"] = args.rotation_amplitude
    if args.rotation_period is not None:
        options["rotating_driven"]["rotation_period"] = args.rotation_period
    try:
        configuration(options)
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    if args.plot_only:
        results = validated_results(args.output, options)
    else:
        results = reproduce(args.output, args.workers, options)
    from plotting import render_all
    render_all(results, args.output)
    print(f"Validated results and five PDF/PNG/CSV figures: {args.output.resolve()}")


if __name__ == "__main__":
    main()
