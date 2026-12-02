"""Command line entry points. None of these commands are run by importing the package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bogqt import __version__
from bogqt.config import dump_config, load_config
from bogqt.errors import BogqtError
from bogqt.records import to_jsonable


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except BogqtError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bogqt", description="Backward-observable quantum trajectories"
    )
    parser.add_argument("--version", action="version", version=f"bogqt {__version__}")
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--config", type=Path, required=True)
    shared.add_argument("--gamma", type=float)
    shared.add_argument("--device", choices=("cpu", "cuda"))
    shared.add_argument("--seed", type=int)
    shared.add_argument("--time-step", type=float)
    shared.add_argument("--n-spins", type=int)
    shared.add_argument("--batch-size", type=int)
    shared.add_argument("--feature-basis", choices=("singles", "singles_and_nearest_pairs"))
    sub = parser.add_subparsers(dest="command", required=True)

    env = sub.add_parser("env", help="Print package versions and a complex-tensor smoke test")
    env.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    env.set_defaults(func=_env)

    reference = sub.add_parser(
        "reference", parents=[shared], help="Continuous and discrete references"
    )
    reference.add_argument("--out", type=Path, required=True)
    reference.set_defaults(func=_reference)

    sample = sub.add_parser("sample", parents=[shared], help="Run one batch of trajectories")
    sample.add_argument("--method", default="ordinary")
    sample.add_argument("--trajectories", type=int, default=256)
    sample.add_argument("--model", type=Path)
    sample.add_argument("--out", type=Path, required=True)
    sample.set_defaults(func=_sample)

    generate = sub.add_parser(
        "generate-data", parents=[shared], help="Short ordinary trajectories for the ridge model"
    )
    generate.add_argument("--out", type=Path, required=True)
    generate.add_argument("--states", type=int)
    generate.set_defaults(func=_generate)

    fit = sub.add_parser(
        "fit", parents=[shared], help="Fit the propagation matrix and freeze a guide"
    )
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--out", type=Path, required=True)
    fit.set_defaults(func=_fit)

    oracle = sub.add_parser(
        "oracle-check", parents=[shared], help="Exact-guide variance check on a tiny system"
    )
    oracle.add_argument("--out", type=Path, required=True)
    oracle.add_argument("--force", action="store_true")
    oracle.set_defaults(func=_oracle)

    benchmark = sub.add_parser(
        "benchmark", parents=[shared], help="Pilot and production replicates"
    )
    benchmark.add_argument("--out", type=Path)
    benchmark.add_argument("--model", type=Path)
    benchmark.add_argument("--methods", help="Comma-separated method names")
    benchmark.add_argument("--dry-run", action="store_true")
    benchmark.set_defaults(func=_benchmark)

    profile = sub.add_parser("profile", parents=[shared], help="Batch-size throughput sweep")
    profile.add_argument("--out", type=Path, required=True)
    profile.add_argument("--method", default="ordinary")
    profile.add_argument("--model", type=Path)
    profile.add_argument("--trajectories", type=int, default=256)
    profile.set_defaults(func=_profile)

    plot = sub.add_parser("plot", help="Plot a benchmark summary")
    plot.add_argument("--results", type=Path, required=True)
    plot.add_argument("--profile", type=Path)
    plot.add_argument("--out", type=Path, required=True)
    plot.set_defaults(func=_plot)
    return parser


def _load(args):
    config = load_config(args.config)
    sections: dict = {}
    physics = {}
    numerics = {}
    learning = {}
    benchmark = {}
    if args.gamma is not None:
        physics["gamma"] = args.gamma
    if args.n_spins is not None:
        physics["n_spins"] = args.n_spins
    if args.time_step is not None:
        numerics["time_step"] = args.time_step
    if args.feature_basis is not None:
        learning["feature_basis"] = args.feature_basis
    if args.device is not None:
        benchmark["device"] = args.device
    if args.seed is not None:
        benchmark["seed"] = args.seed
    if args.batch_size is not None:
        benchmark["batch_size"] = args.batch_size
    if physics:
        sections["physics"] = physics
    if numerics:
        sections["numerics"] = numerics
    if learning:
        sections["learning"] = learning
    if benchmark:
        sections["benchmark"] = benchmark
    if sections:
        config = config.updated(**sections)
    return config


def _env(args) -> int:
    from bogqt.records import collect_environment, complex_smoke

    device = args.device
    report = {"environment": collect_environment(), "complex_smoke": complex_smoke(device)}
    if device == "cpu" and report["environment"]["torch"].get("cuda_available"):
        report["cuda_complex_smoke"] = complex_smoke("cuda")
    print(json.dumps(to_jsonable(report), indent=2))
    smokes = [report["complex_smoke"]]
    if "cuda_complex_smoke" in report:
        smokes.append(report["cuda_complex_smoke"])
    return 0 if all(item["matches_expected"] for item in smokes) else 1


def _reference(args) -> int:
    from bogqt.records import collect_environment, save_json
    from bogqt.reference import reference_pair, solver_stability
    from bogqt.trajectories import Simulation

    config = _load(args)
    simulation = Simulation(config)
    payload = {
        "references": reference_pair(config, simulation.cache),
        "solver_stability": solver_stability(config, simulation.cache),
        "environment": collect_environment(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    dump_config(config, args.out / "resolved_config.yaml")
    save_json(args.out / "reference.json", payload)
    print(
        f"discrete={payload['references']['discrete']:.8f} "
        f"continuous={payload['references']['continuous']:.8f} "
        f"bias={payload['references']['discretization_bias']:.8f}"
    )
    return 0


def _sample(args) -> int:
    import numpy as np

    from bogqt.guides import GuideTables
    from bogqt.learning import load_model
    from bogqt.records import save_json
    from bogqt.trajectories import Simulation, run_many

    config = _load(args)
    simulation = Simulation(config)
    guides = None
    if args.model is not None:
        model = load_model(args.model, config)
        guides = GuideTables(model["guide_grid"], model["guide_post_noise"], kind="learned")
    result = run_many(
        simulation,
        args.trajectories,
        method=args.method,
        batch_size=config.benchmark.batch_size,
        seed=config.benchmark.seed,
        guides=guides,
        profile=config.benchmark.profile,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    dump_config(config, args.out / "resolved_config.yaml")
    np.save(args.out / "observables.npy", result.observables)
    np.save(args.out / "corrections.npy", result.corrections)
    save_json(
        args.out / "sample.json",
        {
            "method": args.method,
            "mean": float(np.mean(result.observables)),
            "variance": float(np.var(result.observables, ddof=1))
            if args.trajectories > 1
            else None,
            "wall_seconds": result.wall_seconds,
            "fallback_fraction": result.n_fallback / result.n_noise_updates
            if result.n_noise_updates
            else 0.0,
            "profile_seconds": result.profile_seconds,
            "seed": config.benchmark.seed,
        },
    )
    print(f"mean={float(np.mean(result.observables)):.8f} wall_s={result.wall_seconds:.4f}")
    return 0


def _generate(args) -> int:
    from bogqt.learning import generate_dataset, save_dataset
    from bogqt.trajectories import Simulation

    config = _load(args)
    simulation = Simulation(config)
    dataset = generate_dataset(simulation, n_states=args.states, progress=True)
    save_dataset(args.out, dataset, config)
    print(f"states={dataset['meta']['n_states']} seconds={dataset['meta']['elapsed_seconds']:.3f}")
    return 0


def _fit(args) -> int:
    from bogqt.learning import fit_dataset, load_dataset, save_model
    from bogqt.trajectories import Simulation

    config = _load(args)
    simulation = Simulation(config)
    dataset = load_dataset(args.data)
    model = fit_dataset(simulation, dataset)
    save_model(args.out, model, config)
    meta = model["meta"]
    print(
        f"lambda={meta['lambda']} val_rmse={meta['validation_one_step_rmse']:.6g} "
        f"preparation_s={meta['preparation_seconds']:.3f} "
        f"within_budget={meta['within_preparation_budget']}"
    )
    return 0


def _oracle(args) -> int:
    from bogqt.checks import oracle_check
    from bogqt.records import save_json

    config = _load(args)
    payload = oracle_check(config, force=args.force)
    args.out.mkdir(parents=True, exist_ok=True)
    dump_config(config, args.out / "resolved_config.yaml")
    save_json(args.out / "oracle.json", payload)
    print(
        f"passed={payload['passed']} max_deviation={payload['max_trajectory_deviation']:.3e} "
        f"channel={payload['channel_discrepancy']:.3e}"
    )
    return 0 if payload["passed"] else 1


def _benchmark(args) -> int:
    from bogqt.benchmark import dry_run_plan, run_benchmark

    config = _load(args)
    methods = (
        None
        if not args.methods
        else [item.strip() for item in args.methods.split(",") if item.strip()]
    )
    if args.dry_run:
        plan = dry_run_plan(config, methods)
        print(json.dumps(to_jsonable(plan), indent=2))
        return 0
    if args.out is None:
        raise ValueError("benchmark needs --out unless --dry-run is set")
    summary = run_benchmark(config, args.out, methods=methods, model_dir=args.model)
    for record in summary["methods"]:
        print(
            f"{record['method']}: status={record['status']} "
            f"rmse={record.get('rmse')} single_answer_s={record.get('single_answer_seconds')}"
        )
    return 0


def _profile(args) -> int:
    from bogqt.benchmark import profile_batch_sizes
    from bogqt.guides import GuideTables
    from bogqt.learning import load_model
    from bogqt.records import save_json
    from bogqt.trajectories import Simulation

    config = _load(args)
    simulation = Simulation(config)
    guides = None
    if args.model is not None:
        model = load_model(args.model, config)
        guides = GuideTables(model["guide_grid"], model["guide_post_noise"], kind="learned")
    rows = profile_batch_sizes(
        simulation,
        trajectories=args.trajectories,
        method=args.method,
        guides=guides,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    dump_config(config, args.out / "resolved_config.yaml")
    save_json(args.out / "profile.json", rows)
    for row in rows:
        print(
            f"batch={row['batch_size']} traj/s={row['trajectories_per_second']:.3f} "
            f"wall_s={row['wall_seconds']:.4f}"
        )
    return 0


def _plot(args) -> int:
    from bogqt.plotting import load_method_records, plot_results
    from bogqt.records import load_json

    records = load_method_records(args.results)
    profile = None if args.profile is None else load_json(args.profile)
    written = plot_results(records, args.out, profile_rows=profile)
    print("wrote " + ", ".join(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
