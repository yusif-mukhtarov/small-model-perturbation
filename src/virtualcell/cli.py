"""Command-line interface for downloading, training, and evaluating the method."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from virtualcell.datasets import DatasetDownloader
from virtualcell.inference import infer_one
from virtualcell.pipeline import CanonicalPipeline
from virtualcell.ranking import rank_summary
from virtualcell.verification import verify_results
from virtualcell.version import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="virtualcell",
        description="Reproduce the perturbation-response model reported in the paper.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="download and prepare all data")
    download.add_argument("--data-dir", type=Path, default=Path("datasets"))
    download.add_argument("--dry-run", action="store_true")
    download.add_argument("--no-convert", action="store_true")

    verify = commands.add_parser("verify-data", help="verify downloaded source files")
    verify.add_argument("--data-dir", type=Path, default=Path("datasets"))

    verify_metrics = commands.add_parser(
        "verify-results", help="compare seed-0 metrics with the paper"
    )
    verify_metrics.add_argument("--run-dir", type=Path, default=Path("runs/canonical"))

    rank = commands.add_parser(
        "rank",
        help="average rank of scored test results among the 26 published entries",
    )
    rank.add_argument("summaries", type=Path, nargs="+", metavar="SUMMARY_JSON")

    stage_help = {
        "prepare": "build source profiles, DE labels and the H1 training cache",
        "train": "prepare inputs and fit every model component",
        "evaluate": "score a fitted run on the validation and/or test split",
        "run-all": "train, then evaluate",
    }
    for name, description in stage_help.items():
        command = commands.add_parser(name, help=description)
        command.add_argument(
            "--manifest", type=Path, default=Path("datasets/manifest.json")
        )
        command.add_argument("--run-dir", type=Path, default=Path("runs/canonical"))
        if name in {"prepare", "train", "run-all"}:
            command.add_argument("--force-prepare", action="store_true")
        if name in {"evaluate", "run-all"}:
            command.add_argument(
                "--split",
                choices=("validation", "test", "both"),
                default="both",
            )
            command.add_argument("--response-seed", type=int, default=0)

    infer = commands.add_parser("infer", help="export one perturbation prediction")
    infer.add_argument("--run-dir", type=Path, default=Path("runs/canonical"))
    infer.add_argument("--gene", required=True)
    infer.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "download":
        path = DatasetDownloader(args.data_dir).download_all(
            dry_run=args.dry_run, convert=not args.no_convert
        )
        if not args.dry_run:
            print(path)
        return
    if args.command == "verify-data":
        downloader = DatasetDownloader(args.data_dir)
        downloader.verify()
        print("All source and converted datasets are present and valid.")
        return
    if args.command == "verify-results":
        report = verify_results(args.run_dir)
        print(report.format())
        if not report.passed:
            raise SystemExit(
                f"Reproduction check failed (absolute tolerance {report.tolerance})."
            )
        print(f"All metrics are within {report.tolerance} of the paper's values.")
        return
    if args.command == "rank":
        for path in args.summaries:
            try:
                average, ranks = rank_summary(json.loads(path.read_text()))
            except ValueError as error:
                raise SystemExit(f"{path}: {error}") from error
            per_metric = "  ".join(f"{name}={value}" for name, value in ranks.items())
            print(f"{average:6.2f}  {per_metric}  {path}")
        return
    if args.command == "infer":
        print(infer_one(args.run_dir, args.gene, args.output))
        return

    pipeline = CanonicalPipeline(args.manifest, args.run_dir)
    if args.command == "prepare":
        pipeline.prepare(force=args.force_prepare)
    elif args.command == "train":
        pipeline.train(force_prepare=args.force_prepare)
    elif args.command == "evaluate":
        print(pipeline.evaluate(args.split, response_seed=args.response_seed))
    elif args.command == "run-all":
        pipeline.train(force_prepare=args.force_prepare)
        print(pipeline.evaluate(args.split, response_seed=args.response_seed))
