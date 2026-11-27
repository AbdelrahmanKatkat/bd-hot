"""ONNX export of an Ultralytics OBB checkpoint (``train`` extra; import explicitly, not from ``bd_hot``).

The graph is Ultralytics' own export with the bd-hot contract (docs/inference.md 2-3, R1, R4):

- ``nms=None``: the one-to-many head with NMS outside the graph, input ``images`` float32 ``[1, 3, S, S]``, output
  ``output0`` float32 ``[1, 4 + nc + 1, N]`` (``cx, cy, w, h``, class scores, angle). ``nms=True`` (NMS in the graph)
  and YOLO26's end-to-end ``nms=False`` are never produced; ``predict_session`` refuses both;
- static ``S``, batch 1, opset left to Ultralytics (18 with torch >= 2.4, ``utils/export/engine.py:62-86``), onnxslim
  simplification, exported on the CPU in float32;
- ``onnx.checker``, then the bytes are loaded in onnxruntime and passed through ``predict_session``'s model checks;
- Ultralytics' metadata (``task``, ``imgsz``, ``names``, ``end2end``, ``stride`` ...) is kept, and ``model_gsd_m`` is
  added: the ground metres per model pixel the model was trained at. ``predict_session`` reads it when a request does
  not set ``model_gsd_m`` (fAIr's promotion does not carry a fine-tuned ``training.model_gsd_m`` to inference,
  docs/fair_compliance.md row 51).

Nothing is downloaded: the checkpoint is a local file or its bytes. onnx, onnxslim and onnxruntime must be installed
(the ``train`` extra), so Ultralytics never tries to install them during the export.
"""

import logging
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

MODEL_GSD_KEY = "model_gsd_m"  # the ONNX metadata key; same name as the training and inference key


def _require_export_stack() -> Any:
    try:
        import onnx
        import onnxruntime  # noqa: F401  (checked here: Ultralytics would try to install it)
        import onnxslim  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            f"the ONNX export needs onnx, onnxslim and onnxruntime (install bd-hot[train]): {exc}"
        ) from exc
    return onnx


def _square_size(value: Any) -> int:
    sizes = list(value) if isinstance(value, (list, tuple)) else [value]
    if len(sizes) == 1:
        sizes *= 2
    if (
        len(sizes) != 2
        or sizes[0] != sizes[1]
        or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in sizes)
    ):
        raise ValueError(f"the export size must be one square size S; got {value!r}")
    return sizes[0]


def add_model_gsd(onnx_model: Any, model_gsd_m: float) -> None:
    """Write ``model_gsd_m`` into the ONNX metadata (as Ultralytics writes values: a string), replacing an old one."""
    kept = [p for p in onnx_model.metadata_props if p.key != MODEL_GSD_KEY]
    del onnx_model.metadata_props[:]
    onnx_model.metadata_props.extend(kept)
    entry = onnx_model.metadata_props.add()
    entry.key, entry.value = MODEL_GSD_KEY, repr(float(model_gsd_m))


def export_onnx_bytes(
    checkpoint: str | Path | bytes,
    *,
    model_gsd_m: float,
    imgsz: int | None = None,
) -> bytes:
    """Export an OBB checkpoint to ONNX with the bd-hot contract; returns the file bytes.

    Args:
        checkpoint: a local ``.pt`` path or its bytes (the pack's ``trained_model_artifact``).
        model_gsd_m: ground metres per model pixel the model was trained at (``TrainResult.model_gsd_m``, or the
            training ``model_gsd_m`` key); written into the ONNX metadata.
        imgsz: ``S``; by default the checkpoint's training ``imgsz`` (Ultralytics' own default for an export).
    """
    if isinstance(model_gsd_m, bool) or not math.isfinite(float(model_gsd_m)) or float(model_gsd_m) <= 0:
        raise ValueError(f"model_gsd_m must be a positive number of metres, got {model_gsd_m!r}")
    onnx = _require_export_stack()
    import onnxruntime as ort
    from ultralytics import YOLO

    from bd_hot.serve import inspect_model

    with tempfile.TemporaryDirectory(prefix="bd_hot_export_") as tmp:
        # Ultralytics writes the ONNX next to the checkpoint it loads, so export from a copy in a temporary folder.
        pt = Path(tmp) / "model.pt"
        if isinstance(checkpoint, (bytes, bytearray)):
            pt.write_bytes(checkpoint)
        else:
            source = Path(checkpoint)
            if not source.is_file():
                raise FileNotFoundError(f"checkpoint {source} not found; bd-hot never downloads weights")
            shutil.copyfile(source, pt)
        model = YOLO(str(pt))
        if model.task != "obb":
            raise ValueError(
                f"the checkpoint is a {model.task!r} model; bd-hot exports oriented-box (obb) models"
            )
        size = _square_size(model.model.args.get("imgsz") if imgsz is None else imgsz)
        path = Path(
            model.export(
                format="onnx", imgsz=size, batch=1, dynamic=False, simplify=True, nms=None, device="cpu"
            )
        )
        onnx_model = onnx.load(str(path))

    onnx.checker.check_model(onnx_model)
    meta = {p.key: p.value for p in onnx_model.metadata_props}
    if meta.get("end2end") == "True":  # never expected with nms=None (engine/exporter.py:731-733)
        raise RuntimeError("Ultralytics exported an end-to-end graph although nms=None was asked")
    add_model_gsd(onnx_model, model_gsd_m)
    data = onnx_model.SerializeToString()

    # The bytes must load in onnxruntime and pass the serving checks: input [1, 3, S, S], task obb, the nms=None output,
    # a class named bridge (or one class), and model_gsd_m read back from the metadata.
    session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    checked = inspect_model(session)
    if checked.size != size or checked.model_gsd_m != float(model_gsd_m):
        raise RuntimeError(
            f"the exported ONNX reads back as S {checked.size}, model_gsd_m {checked.model_gsd_m}; expected {size}, "
            f"{float(model_gsd_m)}"
        )
    output = session.get_outputs()[0]
    log.info(
        "exported ONNX: input %s, output %s %s, opset %s, %d class(es) (bridge = %d), model_gsd_m %g, %.1f MB",
        session.get_inputs()[0].shape,
        output.name,
        output.shape,
        ", ".join(f"{o.domain or 'ai.onnx'} {o.version}" for o in onnx_model.opset_import),
        checked.channels - 5,
        checked.class_index,
        float(model_gsd_m),
        len(data) / 1e6,
    )
    return data
