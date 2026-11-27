"""Entry point to ``bd_hot.train``: fine-tune an OBB checkpoint on chips + bridge labels; write ``<name>.pt`` and ``.onnx``.

    python scripts/finetune.py --chips data/aoi/chips --labels data/aoi/labels.geojson \
        --weights weights/yolo26s-obb.pt --window-size 1024 --out data/runs/bridges_v1 --epochs 20 \
        --set model_gsd_m=0.45 --set cut_policy=grey

The chips are ``OAM-<x>-<y>-<z>`` files, the labels one GeoJSON of OSM bridge ways or outlines (or a folder holding one).
``--weights`` must be a local file: nothing is downloaded. The run folder gets ``train.log``, ``<name>.pt`` (the best
epoch), ``<name>.onnx`` (``bd_hot.export``, with ``model_gsd_m`` in its metadata) and ``metrics.json`` (per-epoch history,
the best checkpoint's validation, window counts, the hyperparameters). The training windows are written to a temporary
folder and removed; Ultralytics' run folder is removed too unless ``--keep-run``. Every ``training.*`` key of
``bd_hot.params`` (``TrainParams``, ``DatasetParams``, the preprocessing keys) can be given with ``--set key=value``;
options left out keep the library defaults. Needs the ``train`` extra; with a local CUDA torch use the venv python, not a
plain ``uv run``.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from bd_hot.export import export_onnx_bytes
from bd_hot.train import train

log = logging.getLogger("finetune")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--chips", required=True, type=Path, help="folder of OAM-x-y-z chips")
    parser.add_argument(
        "--labels", required=True, type=Path, help="bridge labels GeoJSON, or a folder holding one"
    )
    parser.add_argument(
        "--weights", required=True, type=Path, help="the local checkpoint to start from (.pt)"
    )
    parser.add_argument(
        "--window-size", required=True, type=int, help="S: training imgsz and ONNX input size"
    )
    parser.add_argument("--out", required=True, type=Path, help="output folder; must be empty or new")
    parser.add_argument("--name", default="bridges", help="output file stem: <name>.pt and <name>.onnx")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float, help="learning rate (Ultralytics lr0)")
    parser.add_argument("--device", help="auto, cpu, cuda or a GPU index")
    parser.add_argument("--freeze-encoder", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--set", action="append", default=[], metavar="KEY=VALUE", help="any training key, repeatable"
    )
    parser.add_argument(
        "--keep-run", action="store_true", help="keep Ultralytics' run folder in <out>/ultralytics"
    )
    parser.add_argument(
        "--verbose-ultralytics", action="store_true", help="show Ultralytics' own log and bars"
    )
    return parser


def _hyperparameters(args: argparse.Namespace) -> dict[str, object]:
    options = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "device": args.device,
        "freeze_encoder": args.freeze_encoder,
    }
    given = {key: value for key, value in options.items() if value is not None}
    for item in args.set:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        given[key.strip()] = value.strip()  # the parsers read numbers and booleans from strings
    return given


def _prepare_out_dir(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; choose a new --out")
    out.mkdir(parents=True, exist_ok=True)


def _configure_logging(out: Path) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(out / "train.log", encoding="utf-8"),
        ],
    )


def main() -> None:
    args = _build_parser().parse_args()
    out = args.out
    _prepare_out_dir(out)
    _configure_logging(out)
    hyperparameters = _hyperparameters(args)
    result = train(
        args.chips,
        args.labels,
        args.weights,
        window_size=args.window_size,
        hyperparameters=hyperparameters,
        run_dir=out / "ultralytics" if args.keep_run else None,
        verbose_ultralytics=args.verbose_ultralytics,
    )
    pt_path, onnx_path = out / f"{args.name}.pt", out / f"{args.name}.onnx"
    pt_path.write_bytes(result.checkpoint)
    onnx_path.write_bytes(export_onnx_bytes(result.checkpoint, model_gsd_m=result.model_gsd_m))
    report = {
        "hyperparameters": hyperparameters,
        "window_size": result.window_size,
        "model_gsd_m": result.model_gsd_m,
        "epochs_run": result.epochs_run,
        "best_epoch": result.best_epoch,
        "final_metrics": dict(result.final_metrics),
        "history": [dict(epoch) for epoch in result.history],
        "windows": dict(result.stats),
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info(
        "wrote %s (%.1f MB), %s (%.1f MB) and metrics.json",
        pt_path,
        pt_path.stat().st_size / 1e6,
        onnx_path,
        onnx_path.stat().st_size / 1e6,
    )


if __name__ == "__main__":
    main()
