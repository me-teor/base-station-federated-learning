"""Configuration, federated experiment, and plotting command-line entry points."""

import argparse
from pathlib import Path
from typing import Sequence

import yaml

from .utils.config import ConfigError, load_config
from .utils.logging import configure_logging


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="base-station-fl")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run an experiment from a YAML file")
    run.add_argument("--config", type=Path, required=True, help="experiment YAML")
    run.add_argument("--dry-run", action="store_true", help="validate configuration only")
    run.add_argument("--show-config", action="store_true", help="print resolved YAML")
    plot = commands.add_parser("plot", help="plot completed experiment logs")
    plot.add_argument("--runs", nargs="+", required=True, type=Path, help="run directories")
    plot.add_argument("--output-dir", required=True, type=Path, help="directory for new PNGs")
    simulate = commands.add_parser("simulate", help="simulate synchronous resources without training")
    simulate.add_argument("--config", nargs="+", required=True, type=Path, help="simulation YAML files")
    simulate.add_argument("--plot", action="store_true", help="write simulation figures from the new logs")
    analyze = commands.add_parser("analyze-fedeff", help="run FedEff feasibility and EDF sweeps without training")
    analyze.add_argument("--config", type=Path, required=True)
    eff_plot = commands.add_parser("plot-fedeff", help="plot closed-loop FedEff training logs")
    eff_plot.add_argument("--static", nargs="+", type=Path, required=True)
    eff_plot.add_argument("--dynamic", type=Path, required=True)
    eff_plot.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "analyze-fedeff":
        from .fedeff_analysis import run_analysis

        try:
            print(run_analysis(args.config))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))
        return 0

    if args.command == "plot-fedeff":
        from .fedeff_plotting import plot_training

        try:
            plot_training(args.static, args.dynamic, args.output_dir)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
        return 0

    if args.command == "simulate":
        from .simulator.runner import run_simulations

        try:
            output = run_simulations(args.config, make_figures=args.plot)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))
        print(output)
        return 0

    if args.command == "plot":
        from .plotting import plot_run_curves

        try:
            plot_run_curves(args.runs, args.output_dir)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return 0

    try:
        config = load_config(args.config)
        logger = configure_logging(config["logging"].get("level", "INFO"))
    except (ConfigError, AttributeError, ValueError) as exc:
        parser.error(str(exc))

    experiment = config["experiment"]
    logger.info("Validated %s (algorithm=%s, seed=%d)",
                experiment["name"], experiment["algorithm"], experiment["seed"])
    if args.show_config:
        print(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), end="")
    if args.dry_run:
        return 0
    if config["training"].get("enabled") is not True:
        parser.error("Training is not enabled in this configuration. Choose a run YAML with training.enabled: true.")

    if experiment["deterministic"] and config["training"].get("device") == "cuda":
        # cuBLAS reads this before the CUDA context is initialized.
        import os

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from .data.dataset import DatasetUnavailable
    from .experiment import run_experiment

    try:
        run_dir = run_experiment(config, logger)
    except (ValueError, DatasetUnavailable) as exc:
        parser.error(str(exc))
    print(run_dir)
    return 0
