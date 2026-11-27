"""Entry point to ``bd_hot.export``: write an OBB checkpoint as an ONNX file with the bd-hot contract.

    python scripts/export_onnx.py data/runs/bridges_v1/bridges.pt data/runs/bridges_v1/bridges.onnx --model-gsd-m 0.45

``--model-gsd-m`` is the ground size of one model pixel the checkpoint was trained at (``metrics.json`` of
``scripts/finetune.py`` records it); it is written into the ONNX metadata, where ``predict_session`` reads it. The size
``S`` defaults to the checkpoint's training ``imgsz``. Needs the ``train`` extra; the output runs with
``bd_hot.predict_session``.
"""

import argparse
import logging
import sys
from pathlib import Path

from bd_hot.export import export_onnx_bytes


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("weights", type=Path, help="a local Ultralytics OBB checkpoint (.pt)")
    parser.add_argument("out", type=Path, help="the ONNX file to write")
    parser.add_argument(
        "--model-gsd-m", required=True, type=float, help="training ground metres per model pixel"
    )
    parser.add_argument("--imgsz", type=int, help="S; default: the checkpoint's training imgsz")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    args.out.write_bytes(export_onnx_bytes(args.weights, model_gsd_m=args.model_gsd_m, imgsz=args.imgsz))


if __name__ == "__main__":
    main()
