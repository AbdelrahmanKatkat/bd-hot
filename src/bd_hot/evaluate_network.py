"""Score predicted bridges as parts of a road network: settings, one area, and the tally over a split.

Modes. The context roads that predicted boxes are attached to decide what is judged:

- oracle (main): the reference roads without their bridge ways; the roads are perfect, so the bridge model alone is judged;
- end-to-end: predicted roads (any road model's output, with its own topology); roads and bridges are judged together, and
  the change the bridges bring is reported (the reference-side metrics with the roads alone, with the bridges added, and
  the difference). The roads alone have no predicted bridge, so only the reference side has a change.

The reference is always layer-aware: an overpass stays an overpass in every mode.

Aggregation. Every metric is a mean over bridges pooled over the whole split, whatever area they are in, so each bridge
counts once and a false bridge stays visible in an area without reference bridges. Empty cases:

- no scored reference bridge in the split: part 1 and the headline values are undefined (None), counts are reported;
- no scored predicted bridge while reference bridges exist: part 2 / precision are undefined and the harmonic means are 0
  (a map that restores no crossing scores 0, as a missing proposal route scores the worst credit in SpaceNet's APLS);
- crossing connectivity: recall over reference crossings, precision over predicted crossings, None when there is none.

Needs the ``eval`` extra (scipy, shapely).
"""

import math
from dataclasses import asdict, dataclass, field
from math import fsum

import numpy as np

from bd_hot.apls import bridge_apls
from bd_hot.attach import RANKINGS, attach
from bd_hot.crossing import crossing_connectivity
from bd_hot.road_graph import Bridge, RoadGraph, build_graph, find_bridges, layer_network, lines_from_ways
from bd_hot.topo import bridge_topo


@dataclass(frozen=True)
class BridgeScoring:
    """Settings of the bridge network metrics (metres). The reason for each default is in docs/apls_topo.md section 4."""

    join_m: float = 8.0  # a box end joins a road within this distance
    ranking: str = "oriented"  # attach ranking: "oriented" or "nearest"
    # placing APLS candidates and crossing ends on the other map (SpaceNet's 4 m; E2: OSM end error p90 5.0 m)
    snap_m: float = 5.0
    control_m: float = 10.0  # control point spacing
    min_path_m: float = 10.0  # shortest route scored by APLS
    radius_m: float = 100.0  # APLS candidates around a bridge's ends
    sample_m: float = 2.0  # TOPO hole and marble spacing
    tolerance_m: float = 5.0  # TOPO placing and matching distance (E2: OSM lateral offset p95 3.3-4.6 m)
    topo_radius_m: float = 50.0  # TOPO reach beyond the far end
    slack_m: float = 20.0  # crossing restored if its route is at most the deck plus this
    min_crossing_m: float = 2.0  # crossing ends closer than this: a collapsed bridge
    loop_m: float = 2.0  # cleaning: loops and bubbles shorter than this are removed
    spur_m: float = 2.0  # cleaning: dead-end spurs shorter than this are removed
    piece_m: float = 5.0  # cleaning: isolated parts shorter than this are removed
    max_graph_nodes: int = 500_000  # per area
    max_candidates: int = 1_000  # per bridge
    topo_diagnostics: bool = False  # also report deck and combined TOPO (slow on long decks in dense streets)

    def __post_init__(self) -> None:
        for name in ("join_m", "snap_m", "control_m", "radius_m", "sample_m", "tolerance_m", "topo_radius_m"):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be a finite number > 0, not {value!r}")
        for name in ("min_path_m", "slack_m", "min_crossing_m", "loop_m", "spur_m", "piece_m"):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be a finite number >= 0, not {value!r}")
        for name in ("max_graph_nodes", "max_candidates"):
            value = getattr(self, name)
            if not (isinstance(value, int) and not isinstance(value, bool) and value >= 1):
                raise ValueError(f"{name} must be an integer >= 1, not {value!r}")
        if self.sample_m > self.tolerance_m:
            raise ValueError(
                "sample_m must not exceed tolerance_m: holes further apart than the matching distance "
                "leave marbles between them unmatched"
            )
        if self.ranking not in RANKINGS:
            raise ValueError(f"ranking must be one of {RANKINGS}, not {self.ranking!r}")
        if not isinstance(self.topo_diagnostics, bool):
            raise TypeError("topo_diagnostics must be a bool")


@dataclass(eq=False)
class Map:
    """A scored map: its graph, bridges and cleaning counts."""

    graph: RoadGraph
    bridges: list[Bridge]
    cleaning: dict


def build_map(lines, area, scoring: BridgeScoring) -> Map:
    """Layer-aware network, graph and bridges of keyed lines inside `area`."""
    pieces, counts = layer_network(
        lines, area, loop_m=scoring.loop_m, spur_m=scoring.spur_m, piece_m=scoring.piece_m
    )
    graph = build_graph(
        pieces, control_m=scoring.control_m, sample_m=scoring.sample_m, max_nodes=scoring.max_graph_nodes
    )
    return Map(graph, find_bridges(graph, scoring.min_crossing_m), counts)


@dataclass
class BridgeRow:
    """One bridge of one map, judged against the other map."""

    side: str  # "reference" or "predicted"
    area: str
    centre: tuple[float, float]
    length_m: float
    ends: int
    kind: str  # "loose", "collapsed", "redundant" or "scored"
    apls: tuple[float, int] | None  # (mean credit, crossing pairs)
    topo: tuple[int, int] | None  # (matched holes, holes)
    restored: tuple[bool, float] | None  # (restored, excess route in metres)
    deck_topo: tuple[int, int] | None = None
    combined_topo: tuple[int, int] | None = None


def _rows(side: str, area: str, source: Map, target: Map, s: BridgeScoring) -> list[BridgeRow]:
    a = bridge_apls(
        source.graph,
        source.bridges,
        target.graph,
        radius_m=s.radius_m,
        min_path_m=s.min_path_m,
        snap_m=s.snap_m,
        max_candidates=s.max_candidates,
    )
    kw = {"topo_radius_m": s.topo_radius_m, "tolerance_m": s.tolerance_m}
    t = bridge_topo(source.graph, source.bridges, target.graph, **kw)
    deck = (
        bridge_topo(source.graph, source.bridges, target.graph, origins="deck", **kw)
        if s.topo_diagnostics
        else None
    )
    both = (
        bridge_topo(source.graph, source.bridges, target.graph, origins="both", **kw)
        if s.topo_diagnostics
        else None
    )
    c = crossing_connectivity(source.graph, source.bridges, target.graph, snap_m=s.snap_m, slack_m=s.slack_m)
    rows = []
    for k, b in enumerate(source.bridges):
        kind = b.kind if b.kind != "crossing" else ("scored" if a[k] is not None else "redundant")
        rows.append(
            BridgeRow(
                side,
                area,
                b.centre,
                b.length,
                len(b.ends),
                kind,
                a[k],
                t[k],
                c[k],
                deck[k] if deck else None,
                both[k] if both else None,
            )
        )
    return rows


@dataclass(eq=False)
class AreaScore:
    """Per-bridge rows of one area, and how the maps were built."""

    name: str
    reference: list[BridgeRow]
    predicted: list[BridgeRow]
    roads_alone: (
        list[BridgeRow] | None
    )  # end-to-end mode: reference bridges against the predicted roads alone
    boxes: int
    ends_joined: list[int]
    cross_axes: int
    nodes: dict = field(default_factory=dict)
    cleaning: dict = field(default_factory=dict)


def oracle_context(reference) -> list:
    """The reference ways without their bridge ways: the roads a perfect road model would give."""
    return [w for w in reference if not w.bridge]


def score_area(
    reference,
    boxes,
    area,
    scoring: BridgeScoring | None = None,
    *,
    roads=None,
    prior: bool = False,
    name: str = "area",
) -> AreaScore:
    """Score the predicted `boxes` of one area against the `reference` ways (with bridge flags, ideally OSM node ids).

    `boxes`: oriented boxes (shapely polygons or (4, 2) corner arrays), already merged over the whole area. `area`: shapely
    polygon or None. `roads`: predicted road ways (end-to-end mode); None for the oracle mode. `prior`: the oracle prior
    attach (ends join only the reference bridge ends), a diagnostic reported beside the main score.
    """
    s = scoring or BridgeScoring()
    if prior and roads is not None:
        raise ValueError("the prior attach exists only in the oracle mode")
    try:
        ref = build_map(lines_from_ways(reference), area, s)
        context = lines_from_ways(oracle_context(reference) if roads is None else roads)
        approaches = None
        if prior:
            approaches = [
                (tuple(ref.graph.xy[e]), ref.graph.keys[e]) for b in ref.bridges for e in b.ends.tolist()
            ]
        att = attach(boxes, context, join_m=s.join_m, ranking=s.ranking, approaches=approaches)
        hyp = build_map(att.lines, area, s)
        alone = build_map(context, area, s) if roads is not None else None
        result = AreaScore(
            name,
            _rows("reference", name, ref, hyp, s),
            _rows("predicted", name, hyp, ref, s),
            _rows("reference", name, ref, alone, s) if alone is not None else None,
            len(boxes),
            att.ends_joined,
            sum(ax.kind == "cross" for ax in att.axes),
            {"reference": len(ref.graph.xy), "predicted": len(hyp.graph.xy)},
            {"reference": ref.cleaning, "predicted": hyp.cleaning},
        )
    except ValueError as e:
        raise ValueError(f"area {name}: {e}") from e
    return result


# ---------------------------------------------------------------------------------------------------------------- tally
def _mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return fsum(values) / len(values) if values else None


def _harmonic(recall: float | None, precision: float | None) -> float | None:
    if recall is None:
        return None
    if not recall or not precision:
        return 0.0
    return 2 * recall * precision / (recall + precision)


def summarise(reference: list[BridgeRow], predicted: list[BridgeRow]) -> dict:
    """Pooled metrics of reference and predicted bridge rows (any number of areas)."""
    part1 = _mean(r.apls[0] if r.apls else None for r in reference)
    part2 = _mean(r.apls[0] if r.apls else None for r in predicted)
    t_rec = _mean(r.topo[0] / r.topo[1] if r.topo else None for r in reference)
    t_prec = _mean(r.topo[0] / r.topo[1] if r.topo else None for r in predicted)
    x_rec = [r.restored[0] for r in reference if r.restored is not None]
    x_prec = [r.restored[0] for r in predicted if r.restored is not None]
    kinds = ("scored", "redundant", "loose", "collapsed")
    out = {
        "bridge_macro_apls": _harmonic(part1, part2),
        "apls_part1": part1,
        "apls_part2": part2,
        "bridge_topo": _harmonic(t_rec, t_prec),
        "topo_recall": t_rec,
        "topo_precision": t_prec,
        "crossing_recall": sum(x_rec) / len(x_rec) if x_rec else None,
        "crossing_precision": sum(x_prec) / len(x_prec) if x_prec else None,
        "reference_bridges": {k: sum(r.kind == k for r in reference) for k in kinds},
        "predicted_bridges": {k: sum(r.kind == k for r in predicted) for k in kinds},
    }
    for name in ("deck_topo", "combined_topo"):
        rec = _mean(
            getattr(r, name)[0] / getattr(r, name)[1] if getattr(r, name) else None for r in reference
        )
        prec = _mean(
            getattr(r, name)[0] / getattr(r, name)[1] if getattr(r, name) else None for r in predicted
        )
        if rec is not None or prec is not None:
            out[name] = {"f1": _harmonic(rec, prec), "recall": rec, "precision": prec}
    return out


class BridgeTally:
    """Pools per-bridge rows over the areas of a split. One mode per tally (oracle or end-to-end), one attach (main or
    prior); run a second tally for the prior variant or the box ceiling."""

    def __init__(self, scoring: BridgeScoring | None = None, *, prior: bool = False) -> None:
        self.scoring = scoring or BridgeScoring()
        self.prior = prior
        self.areas: list[AreaScore] = []

    def add(self, reference, boxes, area, *, roads=None, name: str | None = None) -> AreaScore:
        mode = "oracle" if roads is None else "end_to_end"
        if self.areas and self.mode != mode:
            raise ValueError(f"this tally is in {self.mode} mode; an area in {mode} mode needs its own tally")
        result = score_area(
            reference,
            boxes,
            area,
            self.scoring,
            roads=roads,
            prior=self.prior,
            name=name or f"area {len(self.areas)}",
        )
        self.areas.append(result)
        return result

    @property
    def mode(self) -> str:
        return "oracle" if not self.areas or self.areas[0].roads_alone is None else "end_to_end"

    def summary(self) -> dict:
        reference = [r for a in self.areas for r in a.reference]
        predicted = [r for a in self.areas for r in a.predicted]
        out = {
            "mode": self.mode,
            "prior": self.prior,
            "areas": len(self.areas),
            **summarise(reference, predicted),
        }
        out["boxes"] = sum(a.boxes for a in self.areas)
        out["box_ends_joined"] = {
            k: sum(n == k for a in self.areas for n in a.ends_joined) for k in (0, 1, 2)
        }
        out["cross_axes_kept"] = sum(a.cross_axes for a in self.areas)
        if self.mode == "end_to_end":
            alone = summarise([r for a in self.areas for r in a.roads_alone], [])
            keys = ("apls_part1", "topo_recall", "crossing_recall")
            before = {k: alone[k] for k in keys}
            after = {k: out[k] for k in keys}
            delta = {k: None if before[k] is None or after[k] is None else after[k] - before[k] for k in keys}
            out["end_to_end"] = {"roads_alone": before, "with_bridges": after, "change": delta}
        out["settings"] = asdict(self.scoring)
        return out

    def rows(self) -> list[dict]:
        """Every per-bridge row as a dict (for JSON output)."""
        out = []
        for a in self.areas:
            for r in a.reference + a.predicted:
                d = asdict(r)
                d["centre"] = [round(c, 3) for c in r.centre]
                if r.restored is not None and not np.isfinite(r.restored[1]):
                    d["restored"] = [r.restored[0], None]
                out.append(d)
        return out
