"""Parameter parsing: defaults, None, aliases, the CI smoke-test keys, ranges, training-data and fine-tuning keys."""

import math

import pytest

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


@pytest.mark.parametrize("given", [None, {}, {"model_gsd_m": None, "confidence_threshold": None}])
def test_none_and_missing_keys_give_the_defaults(given):
    assert parse_inference_params(given) == InferenceParams(PreprocessParams(), DecodeParams(), MergeParams())


def test_the_defaults():
    pre = parse_preprocess_params(None)
    assert (pre.model_gsd_m, pre.window_overlap_px, pre.max_upscale) == (0.45, None, 2.0)
    assert (pre.max_windows, pre.max_mosaic_px) == (1000, 8192 * 8192)
    assert parse_decode_params(None) == DecodeParams(confidence_threshold=0.25, nms_threshold=0.7)
    assert parse_merge_params(None) == MergeParams(12.0, 4.0, 15.0, True, 4.0)


def test_the_ci_smoke_test_parameters_are_accepted():
    # fAIr-models scripts/smoke_test_inference_image.py sends these three keys.
    params = parse_inference_params(
        {"confidence_threshold": 0.5, "iou_threshold": 0.45, "min_class_value": 1}
    )
    assert (params.decode.confidence_threshold, params.decode.nms_threshold) == (0.5, 0.45)
    assert params.preprocess == PreprocessParams() and params.merge == MergeParams()


def test_aliases_are_read_and_canonical_names_win():
    assert parse_decode_params({"score_thresh": 0.4}).confidence_threshold == 0.4
    assert parse_decode_params({"nms_thresh": 0.2}).nms_threshold == 0.2
    both = parse_decode_params({"nms_threshold": 0.6, "iou_threshold": 0.1, "confidence_threshold": 0.3})
    assert (both.nms_threshold, both.confidence_threshold) == (0.6, 0.3)


def test_values_are_parsed_from_strings_and_whole_floats():
    pre = parse_preprocess_params(
        {"model_gsd_m": "0.3", "window_overlap_px": 256.0, "max_windows": "50", "max_upscale": 1}
    )
    assert (pre.model_gsd_m, pre.window_overlap_px, pre.max_windows, pre.max_upscale) == (0.3, 256, 50, 1.0)
    assert parse_merge_params({"merge_requires_edge": "false"}).merge_requires_edge is False
    assert parse_merge_params({"merge_requires_edge": 1}).merge_requires_edge is True


@pytest.mark.parametrize(
    ("parser", "params"),
    [
        (parse_preprocess_params, {"model_gsd_m": 0}),
        (parse_preprocess_params, {"model_gsd_m": math.nan}),
        (parse_preprocess_params, {"window_overlap_px": -1}),
        (parse_preprocess_params, {"window_overlap_px": 25.5}),
        (parse_preprocess_params, {"max_upscale": 0.5}),
        (parse_preprocess_params, {"max_windows": 0}),
        (parse_preprocess_params, {"max_mosaic_px": 0}),
        (parse_decode_params, {"confidence_threshold": 1.5}),
        (parse_decode_params, {"iou_threshold": -0.1}),
        (parse_merge_params, {"merge_angle_deg": 90}),
        (parse_merge_params, {"merge_gap_m": -1}),
        (parse_merge_params, {"min_length_m": math.inf}),
        (parse_merge_params, {"merge_requires_edge": "maybe"}),
        (parse_merge_params, {"merge_requires_edge": 2}),
    ],
)
def test_out_of_range_values_are_refused(parser, params):
    with pytest.raises(ValueError):
        parser(params)


def test_a_bool_is_not_a_number():
    with pytest.raises(TypeError):
        parse_preprocess_params({"max_windows": True})
    with pytest.raises(TypeError):
        parse_decode_params({"confidence_threshold": False})


# ------------------------------------------------------------------------------------------- training-data keys


@pytest.mark.parametrize(
    "given", [None, {}, {"val_ratio": None, "cut_policy": None}, {"epochs": 10, "batch_size": 4}]
)
def test_dataset_keys_default_when_none_missing_or_unrelated(given):
    assert parse_dataset_params(given) == DatasetParams()


def test_the_dataset_defaults():
    cfg = parse_dataset_params(None)
    assert (cfg.val_ratio, cfg.split_seed, cfg.split_buffer_m) == (0.2, 42, 0.0)
    assert (cfg.cut_policy, cfg.cut_iof_thr, cfg.cut_length_ratio) == ("grey", 0.7, 2.0)
    assert cfg.bridge_centred_windows is True and cfg.empty_window_ratio == pytest.approx(1 / 3)
    assert cfg.default_width_m == 10.0


def test_dataset_values_are_parsed_from_strings():
    cfg = parse_dataset_params(
        {
            "val_ratio": "0.25",
            "split_seed": "7",
            "cut_policy": " Clip ",
            "cut_iof_thr": "0.5",
            "bridge_centred_windows": "false",
            "empty_window_ratio": 2,
            "split_buffer_m": "30",
            "default_width_m": "8.5",
        }
    )
    assert (cfg.val_ratio, cfg.split_seed, cfg.cut_policy, cfg.cut_iof_thr) == (0.25, 7, "clip", 0.5)
    assert (cfg.bridge_centred_windows, cfg.empty_window_ratio, cfg.split_buffer_m) == (False, 2.0, 30.0)
    assert cfg.default_width_m == 8.5


@pytest.mark.parametrize(
    "params",
    [
        {"val_ratio": 0},
        {"val_ratio": 1},
        {"cut_policy": "drop"},
        {"cut_policy": 1},
        {"cut_iof_thr": 1.5},
        {"cut_length_ratio": -1},
        {"empty_window_ratio": -0.1},
        {"split_buffer_m": -5},
        {"default_width_m": 0},
        {"default_width_m": math.nan},
        {"bridge_centred_windows": "sometimes"},
        {"split_seed": 1.5},
    ],
)
def test_out_of_range_dataset_values_are_refused(params):
    with pytest.raises(ValueError):
        parse_dataset_params(params)


def test_dataset_keys_do_not_change_the_inference_parameters():
    assert parse_inference_params({"val_ratio": 0.3, "cut_policy": "clip"}) == parse_inference_params(None)
    with pytest.raises(TypeError):
        parse_dataset_params({"split_seed": True})


# ------------------------------------------------------------------------------------------------- fine-tuning keys


@pytest.mark.parametrize(
    "given", [None, {}, {"epochs": None, "optimizer": None}, {"val_ratio": 0.3, "confidence_threshold": 0.5}]
)
def test_train_keys_default_when_none_missing_or_unrelated(given):
    assert parse_train_params(given) == TrainParams()


def test_the_training_defaults():
    cfg = parse_train_params(None)
    # PROVISIONAL (D8): spd-hot's epochs, batch, patience and schedule; lr the middle of the E4 sweep
    assert (cfg.epochs, cfg.batch_size, cfg.learning_rate, cfg.optimizer) == (10, 16, 1e-3, "AdamW")
    assert (cfg.patience, cfg.cos_lr, cfg.freeze_encoder, cfg.freeze_layers) == (3, True, True, None)
    # docs/augmentation.md arm A3: no mosaic, free rotation, both flips, small scale and translation, HSV defaults
    assert (cfg.degrees, cfg.mosaic, cfg.close_mosaic) == (180.0, 0.0, 0)
    assert (cfg.flipud, cfg.fliplr, cfg.scale, cfg.translate) == (0.5, 0.5, 0.1, 0.1)
    assert (cfg.hsv_h, cfg.hsv_s, cfg.hsv_v, cfg.seed, cfg.device) == (0.015, 0.7, 0.4, 0, "auto")


def test_training_aliases_as_spd_hot_and_canonical_names_win():
    assert parse_train_params({"lr": 0.01}).learning_rate == 0.01
    assert parse_train_params({"freeze_backbone": False}).freeze_encoder is False
    both = parse_train_params(
        {"learning_rate": 1e-4, "lr": 0.01, "freeze_encoder": True, "freeze_backbone": False}
    )
    assert (both.learning_rate, both.freeze_encoder) == (1e-4, True)


def test_training_values_are_parsed_from_strings():
    cfg = parse_train_params(
        {
            "epochs": "20",
            "batch_size": 8.0,
            "learning_rate": "1e-4",
            "optimizer": " adamw ",
            "cos_lr": "false",
            "freeze_encoder": "no",
            "freeze_layers": "7",
            "degrees": "90",
            "mosaic": "0.5",
            "close_mosaic": "2",
            "device": " 0 ",
        }
    )
    assert (cfg.epochs, cfg.batch_size, cfg.learning_rate, cfg.optimizer) == (20, 8, 1e-4, "AdamW")
    assert (cfg.cos_lr, cfg.freeze_encoder, cfg.freeze_layers) == (False, False, 7)
    assert (cfg.degrees, cfg.mosaic, cfg.close_mosaic, cfg.device) == (90.0, 0.5, 2, "0")
    assert parse_train_params({"optimizer": "sgd"}).optimizer == "SGD"
    assert parse_train_params({"optimizer": "RMSProp"}).optimizer == "RMSprop"


def test_auto_optimizer_is_refused_because_it_ignores_the_learning_rate():
    with pytest.raises(ValueError, match="'auto' ignores learning_rate"):
        parse_train_params({"optimizer": "auto"})


def test_close_mosaic_must_leave_mosaic_some_epochs():
    # Ultralytics' default close_mosaic = 10 switches mosaic off for a whole 10-epoch run (docs/augmentation.md 2.1)
    with pytest.raises(ValueError, match="turns mosaic off for the whole run"):
        parse_train_params({"mosaic": 1.0, "epochs": 10, "close_mosaic": 10})
    assert parse_train_params({"mosaic": 1.0, "epochs": 10, "close_mosaic": 2}).close_mosaic == 2
    assert (
        parse_train_params({"mosaic": 0.0, "epochs": 5, "close_mosaic": 10}).close_mosaic == 10
    )  # nothing to close


@pytest.mark.parametrize(
    "params",
    [
        {"epochs": 0},
        {"batch_size": 0},
        {"learning_rate": 0},
        {"lr": -1e-3},
        {"learning_rate": math.nan},
        {"optimizer": "Lion"},
        {"patience": -1},
        {"freeze_layers": -1},
        {"freeze_layers": 2.5},
        {"degrees": 181},
        {"degrees": -1},
        {"mosaic": 1.5},
        {"close_mosaic": -1},
        {"flipud": 1.5},
        {"scale": -0.1},
        {"hsv_s": 2},
        {"cos_lr": "sometimes"},
        {"device": " "},
    ],
)
def test_out_of_range_training_values_are_refused(params):
    with pytest.raises(ValueError):
        parse_train_params(params)


def test_a_bool_is_not_a_training_number():
    with pytest.raises(TypeError):
        parse_train_params({"epochs": True})


def test_training_and_other_keys_do_not_mix():
    hyperparameters = {"epochs": 3, "degrees": 0, "model_gsd_m": 0.3, "val_ratio": 0.25}
    assert parse_inference_params({"epochs": 3, "degrees": 0}) == parse_inference_params(None)
    assert parse_dataset_params({"epochs": 3, "degrees": 0}) == DatasetParams()
    assert parse_train_params(hyperparameters) == TrainParams(epochs=3, degrees=0.0)
    assert (
        parse_preprocess_params(hyperparameters).model_gsd_m == 0.3
    )  # one model_gsd_m for training and serving
