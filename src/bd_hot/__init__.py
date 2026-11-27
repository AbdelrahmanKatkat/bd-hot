"""bd-hot: helpers for a bridge detection model on fAIr (oriented boxes, ONNX on CPU).

The inference path needs only numpy and Pillow. The network metrics are evaluation-only modules (``eval`` extra) and are
not imported here: import them explicitly.
"""

from bd_hot.chips import Chip, list_chips, read_chip
from bd_hot.dataset import bridge_boxes, iter_training_windows, plan_training_windows, split_chips
from bd_hot.decode import DOTA_BRIDGE_CLASS, decode_obb
from bd_hot.evaluate import METRIC_KEYS, EvalSettings, SplitEvaluation, evaluate_split, sweep_confidence
from bd_hot.mosaic import (
    PAD_VALUE,
    MosaicMeta,
    MosaicPlan,
    WindowMeta,
    build_mosaic,
    iter_window_images,
    plan_mosaics,
    render_region,
    window_starts,
)
from bd_hot.params import (
    DatasetParams,
    DecodeParams,
    InferenceParams,
    MergeParams,
    PreprocessParams,
    TrainParams,
    parse_dataset_params,
    parse_decode_params,
    parse_inference_params,
    parse_merge_params,
    parse_preprocess_params,
    parse_train_params,
)
from bd_hot.postprocess import BRIDGE_CLASS_VALUE, postprocess_outputs
from bd_hot.preprocess import preprocess_windows, window_to_tensor
from bd_hot.serve import WindowOutput, predict_session
from bd_hot.tiles import (
    ground_resolution_m,
    lonlat_to_mercator,
    mercator_to_lonlat,
    parse_oam_tile,
    row_latitude,
    tile_bounds_3857,
    tile_size_m,
)
from bd_hot.yolo_dataset import yolo_dataset

__all__ = [
    "BRIDGE_CLASS_VALUE",
    "DOTA_BRIDGE_CLASS",
    "METRIC_KEYS",
    "PAD_VALUE",
    "Chip",
    "DatasetParams",
    "DecodeParams",
    "EvalSettings",
    "InferenceParams",
    "MergeParams",
    "MosaicMeta",
    "MosaicPlan",
    "PreprocessParams",
    "SplitEvaluation",
    "TrainParams",
    "WindowMeta",
    "WindowOutput",
    "bridge_boxes",
    "build_mosaic",
    "decode_obb",
    "evaluate_split",
    "ground_resolution_m",
    "iter_training_windows",
    "iter_window_images",
    "list_chips",
    "lonlat_to_mercator",
    "mercator_to_lonlat",
    "parse_dataset_params",
    "parse_decode_params",
    "parse_inference_params",
    "parse_merge_params",
    "parse_oam_tile",
    "parse_preprocess_params",
    "parse_train_params",
    "plan_mosaics",
    "plan_training_windows",
    "postprocess_outputs",
    "predict_session",
    "preprocess_windows",
    "read_chip",
    "render_region",
    "row_latitude",
    "split_chips",
    "sweep_confidence",
    "tile_bounds_3857",
    "tile_size_m",
    "window_starts",
    "window_to_tensor",
    "yolo_dataset",
]
