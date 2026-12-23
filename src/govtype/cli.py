"""Command line entry point: ``govtype <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="govtype", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    clean = sub.add_parser("clean", help="clean and validate a raw CSV export")
    clean.add_argument("raw", type=Path)
    clean.add_argument("out", type=Path)
    sub.add_parser("experiment", help="tune, benchmark, ablate and select features")
    sub.add_parser("train", help="fit, calibrate, test and save the final model")
    sub.add_parser("figures", help="redraw every figure from the saved reports")
    predict = sub.add_parser("predict", help="classify one JSON profile (file or stdin)")
    predict.add_argument("profile", nargs="?", type=argparse.FileType("r"), default=sys.stdin)
    serve = sub.add_parser("serve", help="run the web app locally")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Imports are local so `serve` never pays for matplotlib or scikit-learn plots.
    if args.command == "clean":
        import pandas as pd

        from govtype import data

        data.validate(data.clean_raw(pd.read_csv(args.raw))).to_csv(args.out, index=False)
    elif args.command == "experiment":
        from govtype import experiment

        experiment.run()
    elif args.command == "train":
        from govtype import train

        train.run()
    elif args.command == "figures":
        from govtype import figures

        figures.run()
    elif args.command == "predict":
        from govtype.predictor import InvalidProfile, Predictor

        try:
            result = Predictor.load().predict(json.load(args.profile))
        except (InvalidProfile, json.JSONDecodeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(result.to_dict(), indent=2))
    elif args.command == "serve":
        from govtype.web import create_app

        create_app().run(host=args.host, port=args.port)
    return 0
