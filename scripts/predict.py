"""Entry point to ``bd_hot.predict_session`` and ``postprocess_outputs``: an exported ONNX over chips -> GeoJSON.

    python scripts/predict.py --onnx data/runs/bridges_v1/bridges.onnx --chips data/aoi/chips \
        --out predictions.geojson [--params '{"confidence_threshold": 0.3}'] [--bbox WEST SOUTH EAST NORTH]

The chips are ``OAM-<x>-<y>-<z>`` files (one folder, as fAIr serves them). ``--params`` holds ``inference.*`` keys without
the prefix; ``--bbox`` (EPSG:4326) keeps the boxes centred inside it, as live serving does. The output is the pack's
FeatureCollection: one merged box polygon per bridge with ``class`` and ``confidence``. Runs on CPU with ``onnxruntime``
(the ``infer`` extra); no torch.
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from bd_hot import postprocess_outputs, predict_session

log = logging.getLogger("predict")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--onnx", required=True, type=Path, help="the exported model (.onnx)")
    parser.add_argument("--chips", required=True, type=Path, help="folder of OAM-x-y-z chips")
    parser.add_argument("--out", required=True, type=Path, help="GeoJSON file to write")
    parser.add_argument("--params", default="{}", help='JSON, for example {"confidence_threshold": 0.3}')
    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
        help="EPSG:4326 request box",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    import onnxruntime as ort  # the infer extra; imported here so --help works without it

    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    params = json.loads(args.params)
    collection = postprocess_outputs(predict_session(session, args.chips, params), params, bbox=args.bbox)
    args.out.write_text(json.dumps(collection), encoding="utf-8")
    log.info("wrote %d feature(s) to %s", len(collection["features"]), args.out)
    return collection


if __name__ == "__main__":
    main()
