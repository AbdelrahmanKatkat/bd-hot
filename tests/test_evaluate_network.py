"""Settings, empty-case policy, pooling over areas, end-to-end mode and limits (offline)."""

import numpy as np
import pytest
import scenes as sc

from bd_hot.evaluate_network import BridgeScoring, BridgeTally
from bd_hot.road_graph import Way


def test_settings_are_checked():
    BridgeScoring()
    for bad in (
        {"join_m": 0},
        {"snap_m": -1},
        {"radius_m": float("nan")},
        {"slack_m": -0.1},
        {"ranking": "all"},
        {"sample_m": 5.0, "tolerance_m": 4.0},
        {"max_candidates": 0},
        {"max_graph_nodes": 1.5},
        {"topo_diagnostics": 1},
    ):
        with pytest.raises((ValueError, TypeError)):
            BridgeScoring(**bad)


def test_empty_cases():
    river, bridge = sc.river(), sc.one_bridge()
    false_bridge = [sc.axis_box((0, -20), (0, 20), 8)]

    def summary(scene, boxes):
        t = BridgeTally()
        t.add(scene.ways, boxes, scene.area)
        return t.summary()

    both_empty = summary(river, [])
    assert both_empty["bridge_macro_apls"] is None and both_empty["crossing_recall"] is None
    assert both_empty["crossing_precision"] is None and both_empty["predicted_bridges"]["scored"] == 0
    only_false = summary(river, false_bridge)
    assert only_false["bridge_macro_apls"] is None and only_false["apls_part2"] == 0
    assert only_false["crossing_precision"] == 0 and only_false["predicted_bridges"]["scored"] == 1
    nothing_found = summary(bridge, [])
    assert nothing_found["bridge_macro_apls"] == 0 and nothing_found["apls_part2"] is None


def test_pooling_per_bridge_keeps_false_bridges_of_empty_areas():
    river, bridge = sc.river(), sc.one_bridge()
    tally = BridgeTally()
    tally.add(bridge.ways, bridge.boxes(), bridge.area, name="found")
    tally.add(river.ways, [sc.axis_box((0, -20), (0, 20), 8)], river.area, name="false bridge")
    r = tally.summary()
    assert r["areas"] == 2
    assert r["apls_part1"] == pytest.approx(1.0) and r["apls_part2"] == pytest.approx(0.5)
    assert r["bridge_macro_apls"] == pytest.approx(2 / 3)
    assert r["crossing_precision"] == pytest.approx(0.5)
    assert {row["area"] for row in tally.rows()} == {"found", "false bridge"}


def test_end_to_end_reports_what_the_bridges_add():
    scene = sc.one_bridge()
    roads = [w for w in scene.ways if not w.bridge]  # a road model that stopped at the banks
    tally = BridgeTally()
    tally.add(scene.ways, scene.boxes(), scene.area, roads=roads)
    r = tally.summary()
    assert r["mode"] == "end_to_end"
    e2e = r["end_to_end"]
    assert e2e["roads_alone"]["apls_part1"] == 0 and e2e["with_bridges"]["apls_part1"] == pytest.approx(1.0)
    assert e2e["change"]["crossing_recall"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        tally.add(scene.ways, scene.boxes(), scene.area)  # an oracle area in an end-to-end tally


def test_end_to_end_reference_keeps_the_overpass():
    scene = sc.overpass(15)
    # a 2-D road map that draws road B across road A with a junction at the crossing
    planar = [
        Way([(-300, 0), (0, 0)]),
        Way([(0, 0), (300, 0)]),
        Way([(0, -300), (0, 0)]),
        Way([(0, 0), (0, 300)]),
        Way([(100, 0), (0, 100)]),
        Way([(-100, 0), (0, -100)]),
    ]
    tally = BridgeTally()
    tally.add(scene.ways, [], scene.area, roads=planar)
    alone = tally.summary()["end_to_end"]["roads_alone"]
    # the crossing over the deck exists in the planar map: the crossing is restored by the drawn road
    assert alone["crossing_recall"] == 1.0


def test_prior_needs_the_oracle_mode():
    scene = sc.one_bridge()
    with pytest.raises(ValueError):
        BridgeTally(prior=True).add(scene.ways, scene.boxes(), scene.area, roads=[])


def test_limits_raise_errors_naming_the_area():
    scene = sc.grid_town()
    with pytest.raises(ValueError, match="town.*max_graph_nodes"):
        BridgeTally(BridgeScoring(max_graph_nodes=1000)).add(
            scene.ways, scene.boxes(), scene.area, name="town"
        )
    with pytest.raises(ValueError, match="town.*max_candidates"):
        BridgeTally(BridgeScoring(max_candidates=10)).add(scene.ways, scene.boxes(), scene.area, name="town")


def test_rows_are_json_ready():
    scene = sc.one_bridge()
    tally = BridgeTally()
    tally.add(scene.ways, [], scene.area)
    (row,) = tally.rows()
    assert row["side"] == "reference" and row["kind"] == "scored"
    assert row["restored"] == [False, None] and np.isfinite(row["length_m"])
