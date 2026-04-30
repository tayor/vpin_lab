#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CLI for VPIN Lab Lab.
"""

from __future__ import annotations

import argparse
import importlib.resources
import json
from pathlib import Path
from typing import Optional

from .runner import ExperimentRunner, SweepRunner
from .export import Exporter, PromotionPolicy
from .tracking.store import TrackingStore
from .config_schema import ExperimentConfig
import yaml


def _load_config(path: str) -> ExperimentConfig:
    try:
        data = yaml.safe_load(Path(path).read_text())
    except FileNotFoundError as exc:
        raise ValueError(f"Config file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in config {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Config must be a YAML mapping/object")

    try:
        return ExperimentConfig(**data)
    except Exception as exc:
        if exc.__class__.__name__ == "ValidationError":
            raise ValueError(f"Invalid lab config: {exc}") from exc
        raise


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="vpin-lab")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_cmd = subparsers.add_parser("init", help="Create template experiment YAML")
    init_cmd.add_argument("--output", required=True, help="Output path for template")

    run_cmd = subparsers.add_parser("run", help="Run a single experiment")
    run_cmd.add_argument("--config", required=True)

    sweep_cmd = subparsers.add_parser("sweep", help="Run a parameter sweep")
    sweep_cmd.add_argument("--config", required=True)

    report_cmd = subparsers.add_parser("report", help="Get run report")
    report_cmd.add_argument("--run-id", required=True)
    report_cmd.add_argument(
        "--format",
        choices=["table", "json", "yaml"],
        default="table",
        help="Output format",
    )

    export_cmd = subparsers.add_parser("export", help="Export run config")
    export_cmd.add_argument("--run-id", required=True)
    export_cmd.add_argument("--config", required=True, help="Experiment config path")
    export_cmd.add_argument("--output", default="output/lab/exports")

    dataset_cmd = subparsers.add_parser("dataset", help="Dataset operations")
    dataset_sub = dataset_cmd.add_subparsers(dest="dataset_command", required=True)
    snapshot_cmd = dataset_sub.add_parser("snapshot", help="Snapshot dataset")
    snapshot_cmd.add_argument("--config", required=True)

    args = parser.parse_args(argv)

    if args.command == "init":
        template_file = importlib.resources.files(
            "vpin_lab.lab.templates"
        ).joinpath("baseline_tick_rule.yaml")
        template_payload = yaml.safe_load(template_file.read_text(encoding="utf-8"))
        template_text = yaml.safe_dump(template_payload, sort_keys=False)
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(template_text)
        print(f"Template written to {args.output}")
        return 0

    if args.command == "run":
        try:
            with ExperimentRunner() as runner:
                run_id = runner.run(args.config)
        except ValueError as exc:
            print(f"Config error: {exc}")
            return 2
        print(f"Run complete: {run_id}")
        return 0

    if args.command == "sweep":
        try:
            with SweepRunner() as runner:
                run_ids = runner.run(args.config)
        except ValueError as exc:
            print(f"Config error: {exc}")
            return 2
        print("Sweep complete:")
        for run_id in run_ids:
            print(f"- {run_id}")
        return 0

    if args.command == "report":
        with TrackingStore("output/lab/tracking.db") as store:
            run = store.get_run(args.run_id)
        if args.format == "json":
            print(json.dumps(run, indent=2, sort_keys=True))
        elif args.format == "yaml":
            print(yaml.safe_dump(run, sort_keys=True).strip())
        else:
            if not run:
                print(f"Run not found: {args.run_id}")
                return 1
            for key in sorted(run.keys()):
                print(f"{key}: {run[key]}")
        return 0

    if args.command == "export":
        with TrackingStore("output/lab/tracking.db") as store:
            run = store.get_run(args.run_id)
            if not run:
                raise SystemExit(f"Run not found: {args.run_id}")
            exporter = Exporter(store, args.output)
            policy = PromotionPolicy()
            promotable, reasons = exporter.evaluate_promotion(args.run_id, policy)
            if not promotable:
                reason_lines = "\n".join(f"- {reason}" for reason in reasons)
                raise SystemExit(f"Run does not meet promotion policy:\n{reason_lines}")
            config = _load_config(args.config)
            export_payload = (
                config.model_dump() if hasattr(config, "model_dump") else config.dict()
            )
            export_dir = exporter.export_run(args.run_id, export_payload)
        print(f"Exported to {export_dir}")
        return 0

    if args.command == "dataset":
        if args.dataset_command == "snapshot":
            config = _load_config(args.config)
            with ExperimentRunner() as runner:
                manifest = runner.prepare_dataset(config)
            print(json.dumps(manifest, indent=2, sort_keys=True))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
