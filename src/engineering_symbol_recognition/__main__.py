"""Command-line entry point for the same inference engine used by the app."""

import argparse
from pathlib import Path
import sys

from . import AnalysisOptions, Engine, ModelConfig
from .options import RESOLUTIONS
from .worker import run_worker
from .pipeline import MODES


def main():
    parser = argparse.ArgumentParser(description="Analyze one engineering drawing page locally.")
    parser.add_argument("drawing", type=Path, nargs="?")
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--mode", choices=MODES, default="vector")
    parser.add_argument("--references", type=Path)
    parser.add_argument("--model-dir", type=Path, help="Local verified model slots. Defaults to ESR_MODEL_DIR.")
    parser.add_argument("--json", type=Path, dest="json_path")
    parser.add_argument("--csv", type=Path, dest="csv_path")
    parser.add_argument("--native-mask", action="store_true", help="Use the optional diagnostic projection.")
    parser.add_argument("--profile", choices=("standard", "large"), default="standard")
    parser.add_argument("--dpi", type=int, choices=RESOLUTIONS, default=144)
    parser.add_argument("--confidence", type=float, default=.05)
    parser.add_argument("--region", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                        help="Rectangle in original crop-relative PDF points or image pixels.")
    parser.add_argument("--minimum-saturation", type=float, help="Enable experimental color filtering.")
    parser.add_argument("--availability", action="store_true")
    args = parser.parse_args()
    engine = Engine(ModelConfig.from_directory(args.model_dir) if args.model_dir else None)
    if args.availability:
        for mode, info in engine.availability().items():
            print(f"{mode}: {'available' if info['available'] else info['requirement']}")
        return 0
    if args.drawing is None:
        parser.error("Supply a drawing or use --availability.")
    try:
        options = AnalysisOptions(args.profile, args.dpi, args.confidence, args.region, args.minimum_saturation)
        settings = dict(page=args.page, mode=args.mode, references=args.references,
                        native_mask=args.native_mask, options=options)
        if args.profile == "large":
            result = run_worker(args.drawing, models=engine.models, **settings)
        else:
            result = engine.analyze(args.drawing, **settings)
        if args.json_path:
            args.json_path.write_text(result.to_json(), encoding="utf-8")
        if args.csv_path:
            args.csv_path.write_text(result.to_csv(), encoding="utf-8")
        if not (args.json_path or args.csv_path):
            print(result.to_json(), end="")
    except (ValueError, OSError) as exc:
        print(f"Analysis unavailable: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
