"""Bridge metrics on the synthetic scenes, oracle mode (offline). Expected values were measured once and explained in
docs/apls_topo.md section 7.2."""

from dataclasses import replace

import pytest
import scenes as sc

from bd_hot.attach import attach, box_axes
from bd_hot.evaluate_network import BridgeScoring, BridgeTally
from bd_hot.road_graph import lines_from_ways

HEADLINE = (
    "bridge_macro_apls",
    "apls_part1",
    "apls_part2",
    "bridge_topo",
    "crossing_recall",
    "crossing_precision",
)


def score(scene, boxes, scoring=None, **kw):
    tally = BridgeTally(scoring, prior=kw.pop("prior", False))
    tally.add(scene.ways, boxes, scene.area, **kw)
    return tally.summary()


@pytest.mark.parametrize(
    "make",
    [
        sc.one_bridge,
        sc.twins,
        sc.overpass,
        sc.viaduct,
        sc.grid_town,
        sc.t_head,
        sc.under_abutment,
        sc.dual_carriageway,
        sc.wide_short,
    ],
)
def test_perfect_boxes_score_one(make):
    scene = make()
    r = score(scene, scene.boxes())
    assert all(r[k] == pytest.approx(1.0) for k in HEADLINE), {k: r[k] for k in HEADLINE}


def test_missing_bridge_without_alternative_scores_zero():
    scene = sc.one_bridge()
    r = score(scene, [])
    assert r["bridge_macro_apls"] == 0 and r["apls_part1"] == 0 and r["apls_part2"] is None
    assert r["crossing_recall"] == 0 and r["crossing_precision"] is None


def test_missing_bridge_far_from_the_next_one():
    scene = sc.two_far()
    r = score(scene, scene.boxes(keep={1}))
    assert r["apls_part1"] == pytest.approx(0.5) and r["crossing_recall"] == pytest.approx(0.5)


def test_missing_twin_costs_little_on_apls_and_much_on_topo():
    scene = sc.twins(15)
    r = score(scene, scene.boxes(keep={1}))
    assert 0.8 < r["apls_part1"] < 0.95  # ties credit the twin: transport utility
    assert r["topo_recall"] == pytest.approx(0.51, abs=0.01)
    assert r["crossing_recall"] == pytest.approx(0.5)


def test_overpass_box_never_joins_the_road_below():
    scene = sc.overpass(6)  # a 12 m deck over road A
    for cut in (3, 4):
        r = score(scene, scene.boxes(cut_a=cut, cut_b=cut))
        assert r["bridge_macro_apls"] == pytest.approx(1.0) and r["crossing_precision"] == 1.0


def test_joined_at_one_end_is_loose():
    scene = sc.one_bridge()
    r = score(scene, scene.boxes(cut_b=15))
    assert r["predicted_bridges"]["loose"] == 1 and r["apls_part1"] == 0


def test_false_shortcut_lowers_precision_and_the_prior_hides_it():
    scene = sc.grid_town()
    boxes = scene.boxes() + [sc.axis_box((-60, -35), (-60, 35), 8)]
    r = score(scene, boxes)
    assert r["apls_part2"] < 0.95 and r["crossing_precision"] == pytest.approx(0.75)
    prior = score(scene, boxes, prior=True)
    assert prior["apls_part2"] == pytest.approx(1.0) and prior["crossing_precision"] == 1.0


def test_false_box_on_a_plain_road_changes_nothing():
    # alone on its street: the street crosses the box core, so the ends find nothing to join (loose)
    scene = sc.river()
    r = score(scene, [sc.axis_box((0.3, 100), (0.3, 160), 8)])
    assert r["predicted_bridges"]["loose"] == 1 and r["crossing_precision"] is None
    # between two cross streets: its ends join them, and it only doubles the street (redundant, restored)
    scene = sc.grid_town()
    r = score(scene, scene.boxes() + [sc.axis_box((60.3, 105), (60.3, 155), 8)])
    assert r["predicted_bridges"]["redundant"] == 1
    assert all(r[k] == pytest.approx(1.0) for k in HEADLINE)


def test_collapsed_attachment_is_not_a_crossing():
    # a 1.5 m box lying on a street: its ends cannot join anything but that street, which the filter refuses
    scene = sc.river()
    r = score(scene, [sc.axis_box((0.2, 100), (0.2, 101.5), 1.5)])
    assert r["predicted_bridges"]["scored"] == 0 and r["crossing_precision"] is None
    # a 1 m reference bridge is collapsed: not scored, not a crossing
    tiny = sc.Scene(
        "1 m bridge", [[(0, -300), (0, -0.5)], [(0, 0.5), (0, 300)]], [[[(0, -0.5), (0, 0.5)]]], sc.AREA
    )
    r = score(tiny, tiny.boxes())
    assert r["reference_bridges"]["collapsed"] == 1 and r["bridge_macro_apls"] is None


def test_short_wide_bridge_needs_its_cross_axis():
    scene = sc.wide_short(8, 20)
    (box,) = scene.boxes()
    long_, cross = box_axes(box)
    assert long_.kind == "long" and cross.kind == "cross"
    att = attach([box], lines_from_ways([w for w in scene.ways if not w.bridge]), join_m=8.0)
    assert att.axes[0].kind == "cross" and att.ends_joined == [2]
    assert score(scene, [box])["bridge_macro_apls"] == pytest.approx(1.0)


def test_fragments_join_within_reach_only():
    scene = sc.viaduct()

    def fragments(gap):
        a = [
            (0, -150),
            (0, -50 - gap / 2),
            (0, -50 + gap / 2),
            (0, 50 - gap / 2),
            (0, 50 + gap / 2),
            (0, 150),
        ]
        return [sc.axis_box(a[0], a[1], 8), sc.axis_box(a[2], a[3], 8), sc.axis_box(a[4], a[5], 8)]

    assert score(scene, fragments(6))["bridge_macro_apls"] == pytest.approx(1.0)
    assert score(scene, fragments(10))["bridge_macro_apls"] == 0


def test_lateral_shift_costs_a_little_until_join_m():
    scene = sc.one_bridge()
    small = score(scene, scene.boxes(shift=4))
    assert 0.9 < small["bridge_macro_apls"] < 1 and small["crossing_recall"] == 1
    far = score(scene, scene.boxes(shift=10))
    assert far["bridge_macro_apls"] == 0 and far["crossing_recall"] == 0
    nearest = score(scene, scene.boxes(shift=4), BridgeScoring(ranking="nearest"))
    assert nearest["bridge_macro_apls"] == pytest.approx(small["bridge_macro_apls"])


def test_deck_topo_is_a_diagnostic_with_a_cliff():
    scene = sc.one_bridge()
    s = BridgeScoring(topo_diagnostics=True)
    assert score(scene, scene.boxes(), s)["deck_topo"]["f1"] == pytest.approx(1.0)
    shifted = score(scene, scene.boxes(shift=6), s)  # just past tolerance_m (5 m)
    assert shifted["deck_topo"]["f1"] == 0 and shifted["bridge_topo"] > 0.7


def test_scores_are_deterministic():
    scene = sc.grid_town()
    boxes = scene.boxes(shift=3) + [sc.axis_box((-60, -35), (-60, 35), 8)]
    a, b = score(scene, boxes), score(scene, boxes)
    assert {k: a[k] for k in HEADLINE} == {k: b[k] for k in HEADLINE}


def test_join_m_is_a_setting():
    scene = sc.one_bridge()
    assert score(scene, scene.boxes(shift=6), replace(BridgeScoring(), join_m=4.0))["bridge_macro_apls"] == 0


def test_branched_deck_against_itself_scores_one():
    # a deck with a ramp branching off it (three ends), as OSM draws footbridges with stairs
    from bd_hot.evaluate_network import _rows, build_map, summarise
    from bd_hot.road_graph import lines_from_ways

    scene = sc.Scene(
        "branched deck",
        [
            [(0, -300), (0, -20)],
            [(0, 20), (0, 300)],
            [(-300, -60), (300, -60)],
            [(-300, 60), (300, 60)],
            [(30, -10), (30, -60)],
        ],
        [[[(0, -20), (0, 0), (0, 20)], [(0, 0), (30, -10)]]],
        sc.AREA,
    )
    s = BridgeScoring()
    ref = build_map(lines_from_ways(scene.ways), scene.area, s)
    assert [len(b.ends) for b in ref.bridges] == [3]
    r = summarise(_rows("reference", "a", ref, ref, s), _rows("predicted", "a", ref, ref, s))
    assert all(r[k] == pytest.approx(1.0) for k in HEADLINE)


def test_too_long_box_still_restores_the_crossing():
    scene = sc.one_bridge()
    r = score(scene, scene.boxes(cut_a=-10, cut_b=-10))  # the axis runs 10 m along each approach road
    assert r["crossing_recall"] == 1.0 and r["crossing_precision"] == 1.0
    assert r["bridge_macro_apls"] > 0.95
