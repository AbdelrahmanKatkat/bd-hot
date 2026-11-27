"""Entry point to ``bd_hot.evaluate``: score an exported ONNX on a fAIr dataset (chips + bridge labels); metrics JSON.

    python scripts/evaluate.py --onnx data/runs/bridges_v1/bridges.onnx --chips data/aoi/chips \
        --labels data/aoi/labels.geojson [--split val|all | --val-names split.json] [--params '{"val_ratio": 0.2}'] \
        [--sweep [T ...]] [--roads roads.json] [--predictions-out scored.geojson] [--out metrics.json]

- ``--split val`` (default) rebuilds the validation split as training does; ``all`` scores every chip (a held-out test
  area, a zero-shot baseline); ``--val-names`` scores the chips named in a JSON file (a list, or the pack's
  ``split_info`` with ``val_chip_names``).
- ``--params``: the run's hyperparameters without prefix (split, window and label keys) and the ``inference.*`` keys of
  the serving path (``confidence_threshold``, ``nms_threshold``, ``merge_*``). The evaluation settings are not
  parameters (``bd_hot.evaluate.EvalSettings``).
- ``--sweep``: also the cartographic scores at each confidence threshold (default grid ``SWEEP_THRESHOLDS``), from the
  same model run.
- ``--roads``: reference roads (Overpass JSON or GeoJSON LineStrings, as ``scripts/score_bridges.py`` reads them): also
  the network metrics of the scored area, computed by ``scripts/score_bridges.py`` (``bd_hot.evaluate_network``; the
  ``eval`` extra).

Writes ``{"metrics": the pack's five keys, "detail": both levels with counts, "sweep": ..., "network": ...}`` to
``--out`` or stdout. Runs on CPU with ``onnxruntime`` (the ``infer`` extra); no torch.
"""

import argparse
import importlib.util
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import Any

from bd_hot.evaluate import SWEEP_THRESHOLDS, SplitEvaluation, evaluate_split

log = logging.getLogger("evaluate")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--onnx", required=True, type=Path, help="the exported model (.onnx)")
    parser.add_argument("--chips", required=True, type=Path, help="folder of OAM-x-y-z chips")
    parser.add_argument(
        "--labels", required=True, type=Path, help="bridge labels GeoJSON, or a folder holding one"
    )
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--split", choices=("val", "all"), default="val")
    which.add_argument(
        "--val-names", type=Path, help="JSON list of chip names, or split_info with val_chip_names"
    )
    parser.add_argument("--params", default="{}", help='JSON, for example {"confidence_threshold": 0.3}')
    parser.add_argument(
        "--sweep", nargs="*", type=float, metavar="T", help="confidence thresholds (default grid)"
    )
    parser.add_argument("--roads", type=Path, help="reference roads: also the network metrics (eval extra)")
    parser.add_argument("--predictions-out", type=Path, help="write the scored FeatureCollection here")
    parser.add_argument("--out", type=Path, help="write the JSON here instead of stdout")
    return parser


def _val_names(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("val_chip_names", data.get("val"))
    if not isinstance(data, list):
        raise SystemExit(f"{path}: expected a list of chip names or a dict with 'val_chip_names'")
    return [str(name) for name in data]


def _network(result: SplitEvaluation, roads: Path) -> dict[str, Any]:
    """Network metrics of the scored area, through scripts/score_bridges.py (its readers and UTM projection)."""
    import shapely  # the eval extra

    spec = importlib.util.spec_from_file_location(
        "score_bridges", Path(__file__).with_name("score_bridges.py")
    )
    score_bridges = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score_bridges)
    area = shapely.unary_union([shapely.box(*bounds) for bounds in result.tile_bounds_lonlat()])
    with tempfile.TemporaryDirectory(prefix="bd_hot_network_") as tmp:
        predictions, aoi, out = (
            Path(tmp) / name for name in ("predictions.geojson", "aoi.geojson", "network.json")
        )
        predictions.write_text(json.dumps(result.predictions), encoding="utf-8")
        feature = {"type": "Feature", "properties": {}, "geometry": shapely.geometry.mapping(area)}
        aoi.write_text(json.dumps(feature), encoding="utf-8")
        args = [
            "--reference",
            str(roads),
            "--predictions",
            str(predictions),
            "--aoi",
            str(aoi),
            "--out",
            str(out),
        ]
        return score_bridges.main(args)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    import onnxruntime as ort  # the infer extra; imported here so --help works without it

    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    split = _val_names(args.val_names) if args.val_names else args.split
    thresholds = None if args.sweep is None else (args.sweep or SWEEP_THRESHOLDS)
    result = evaluate_split(
        session, args.chips, args.labels, json.loads(args.params), split=split, thresholds=thresholds
    )
    out: dict[str, Any] = {"metrics": result.metrics, "detail": result.detail}
    if result.sweep is not None:
        out["sweep"] = result.sweep
    if args.roads:
        out["network"] = _network(result, args.roads)
    if args.predictions_out:
        args.predictions_out.write_text(json.dumps(result.predictions), encoding="utf-8")
    text = json.dumps(out, indent=2)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        log.info("wrote %s", args.out)
    else:
        sys.stdout.write(text + "\n")
    return out


if __name__ == "__main__":
    main()
