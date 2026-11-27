"""Regression test of scripts/score_bridges.py on a tiny committed fixture (synthetic, EPSG:4326, with OSM-style node ids).

Fixture (tests/data/two_bridges_*.geojson, written once from the "two bridges 400 m apart" scene): bridge 1 predicted 2 m
off its axis (confidence 0.9), bridge 2 missed, a false bridge midway (confidence 0.1), and a towpath under bridge 1 with a
vertex at the deck's coordinates but a node id of its own.
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"


def cli():
    spec = importlib.util.spec_from_file_location("score_bridges", ROOT / "scripts" / "score_bridges.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(*extra):
    """The script's result (it also prints the JSON, which the tests discard)."""
    return cli().main(
        [
            "--reference",
            str(DATA / "two_bridges_reference.geojson"),
            "--predictions",
            str(DATA / "two_bridges_predictions.geojson"),
            "--aoi",
            str(DATA / "two_bridges_aoi.geojson"),
            "--rows",
            *extra,
        ]
    )


def test_fixture_scores(capsys):
    out = run("--prior", "--ceiling")
    capsys.readouterr()
    assert out["crs"] == "EPSG:32648"
    main = out["main"]
    # node ids keep the towpath apart from the deck above it: two plain two-ended reference bridges
    assert [r["ends"] for r in main["rows"] if r["side"] == "reference"] == [2, 2]
    assert main["apls_part1"] == pytest.approx(0.488, abs=1e-3)  # (0.97 + 0) / 2
    assert main["apls_part2"] == pytest.approx(0.568, abs=1e-3)  # the false bridge creates a shortcut
    assert main["bridge_macro_apls"] == pytest.approx(0.525, abs=1e-3)
    assert main["crossing_recall"] == 0.5 and main["crossing_precision"] == 0.5
    assert out["prior"]["crossing_precision"] == 1.0  # the prior attach hides the false bridge
    assert out["ceiling"]["bridge_macro_apls"] == pytest.approx(1.0)


def test_confidence_filter(capsys):
    out = run("--confidence", "0.5")
    capsys.readouterr()
    assert out["main"]["predicted_bridges"]["scored"] == 1
    assert out["main"]["crossing_precision"] == 1.0
