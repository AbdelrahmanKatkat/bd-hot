"""Map-space merging of bridge boxes from overlapping windows (docs/postprocessing.md section 3), numpy only.

Boxes are canonical ``xywhr`` in a local metric frame (metres, y north; ``bd_hot.georef.LocalFrame``), so every
threshold is in metres or degrees. Two steps, in this order:

1. ``join_fragments``: agglomerative join of the pieces of a bridge cut by a window edge or a missing tile. Two groups
   join when a single axis, fitted to their centres and angles, holds both (lateral offset, angle, gap along the axis,
   width ratio, near-square waiver, optional edge rule), and every original member still fits the refitted axis. The
   joined box is built from that axis fit, never from an oriented envelope of the union (which made a 10 m deck
   13-17 m wide when the pieces disagreed by a few degrees, docs/postprocessing.md 3.5). Collinear duplicates from
   overlapping windows join too (their union is the bridge).
2. ``suppress_duplicates``: greedy ProbIoU NMS at 0.3 on the joined boxes (Ultralytics' DOTA merge value) removes the
   overlaps the join leaves (whole duplicates seen away from any cut, a narrow box inside a wide one). Greedy, not
   Fast-NMS: Fast-NMS lets a suppressed middle box suppress the next one.

The join comes first because two pieces of one bridge cut by both of two overlapping windows overlap by about half
their length (ProbIoU about 0.45): NMS first deletes one and its extent with it. Measured on simulated window cuts
(1024 px windows, 256 px overlap, 0.45 m/px): NMS first returned a 400 m bridge as one box 82 % of the time at a
median 0.83 of its length (5th percentile 0.36-0.60 of the length for 60-400 m bridges); join first, 98 % and 1.00
(5th percentile 0.98-1.00). Twins, crossings and footbridges never reach ProbIoU 0.17 (docs/postprocessing.md 3.2), so
the order does not touch them.

No shapely: the duplicate search uses a uniform grid, and the join tests a dense necessary condition on at most
``MAX_JOIN_BOXES`` boxes before its exact pair test (docs/research.md 0.4 point 13: decided for numpy). The join
thresholds and the constants below were measured on synthetic scenes only (docs/postprocessing.md 3.5); E6 sets them
on real predictions.
"""

import heapq
import logging
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from bd_hot.obb import canonical, probiou_one
from bd_hot.params import MergeParams

log = logging.getLogger(__name__)

# Greedy ProbIoU NMS across windows: Ultralytics' DOTA merge value [V]; no negative case of 3.2 reaches 0.17 [M].
CROSS_WINDOW_IOU = 0.3
# Pieces join only when the wider is at most this times the narrower [M] synthetic, 3.5.
WIDTH_RATIO = 2.0
# A box with length / width below this has no reliable angle: no angle test, no angle weight [M] synthetic, 3.5.
SQUARE_RATIO = 1.5
# The join runs on the best-scored boxes only; the rest pass unjoined [P]: matters at confidence 0 only.
MAX_JOIN_BOXES = 1000
_TINY = 1e-9  # floor for a zero tolerance (merge_offset_m or merge_gap_m = 0)


# ---------------------------------------------------------------------------------------------- duplicates


def _reach_factor(iou_threshold: float) -> float:
    """``k`` such that two boxes with centres ``>= k (L1 + L2) / 2`` apart have ProbIoU ``<= iou_threshold``.

    ProbIoU is ``1 - sqrt(1 - exp(-B))`` with ``B >= (1/8) dᵀ Σ̄⁻¹ d`` (the log-determinant term is ``>= 0``), and a box's
    variance along any direction is at most ``L² / 12``, so ``B >= 3 d² / (L1² + L2²) >= 3 k² / 4``. ProbIoU above
    ``t`` needs ``B < -ln(1 - (1 - t)²)``. 1 % margin for the ``eps`` terms. 0.947 at ``t = 0.3``.
    """
    return 1.01 * math.sqrt(-4.0 / 3.0 * math.log(1.0 - (1.0 - iou_threshold) ** 2))


def _grid(centres: np.ndarray, reach: np.ndarray) -> tuple[float, dict[tuple[int, int], np.ndarray]]:
    """Cell size and ``{cell: box indices}``; a box is registered in every cell its square ``centre ± reach`` touches.

    Two boxes whose squares overlap share at least one cell, so a query of the cells under one box's square finds
    every box within ``reach_i + reach_j`` (and more).
    """
    cell = max(2.0 * float(reach.mean()), _TINY)
    lo = np.floor((centres - reach[:, None]) / cell).astype(np.int64)
    hi = np.floor((centres + reach[:, None]) / cell).astype(np.int64)
    nx, ny = hi[:, 0] - lo[:, 0] + 1, hi[:, 1] - lo[:, 1] + 1
    count = nx * ny
    box = np.repeat(np.arange(len(centres)), count)
    local = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    gx = lo[box, 0] + local % nx[box]
    gy = lo[box, 1] + local // nx[box]
    order = np.lexsort((box, gy, gx))
    gx, gy, box = gx[order], gy[order], box[order]
    starts = np.flatnonzero(np.r_[True, (np.diff(gx) != 0) | (np.diff(gy) != 0)])
    cells = {
        (int(gx[s]), int(gy[s])): part for s, part in zip(starts, np.split(box, starts[1:]), strict=True)
    }
    return cell, cells


def suppress_duplicates(
    boxes: ArrayLike, scores: ArrayLike, iou_threshold: float = CROSS_WINDOW_IOU
) -> np.ndarray:
    """Greedy ProbIoU NMS: indices of the kept boxes, best score first (ties keep the input order).

    The same result as ``bd_hot.obb.greedy_nms``, but each kept box is compared only with the boxes near it (a grid
    index and the distance bound of ``_reach_factor``), so the cost grows with the number of boxes, not its square:
    at confidence 0 a request has up to 300 boxes per window. Units must be the same on both axes (metres here). Run
    it after ``join_fragments`` (module docstring).
    """
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold must be in (0, 1], got {iou_threshold}")
    b = canonical(boxes)
    if b.ndim != 2:
        raise ValueError(f"expected boxes (N, 5), got shape {b.shape}")
    s = np.asarray(scores, dtype=np.float64)
    if s.shape != (len(b),):
        raise ValueError(f"expected one score per box, shape ({len(b)},); got {s.shape}")
    if len(b) == 0:
        return np.zeros(0, dtype=np.int64)

    order = np.argsort(-s, kind="stable")
    b = b[order]
    reach = _reach_factor(iou_threshold) * b[:, 2] / 2
    cell, cells = _grid(b[:, :2], reach)
    lo = np.floor((b[:, :2] - reach[:, None]) / cell).astype(np.int64)
    hi = np.floor((b[:, :2] + reach[:, None]) / cell).astype(np.int64)
    alive = np.ones(len(b), dtype=bool)
    keep = []
    for i in range(len(b)):
        if not alive[i]:
            continue
        keep.append(i)
        parts = [
            cells[gx, gy]
            for gx in range(lo[i, 0], hi[i, 0] + 1)
            for gy in range(lo[i, 1], hi[i, 1] + 1)
            if (gx, gy) in cells
        ]
        near = np.unique(np.concatenate(parts))
        near = near[(near > i) & alive[near]]
        if near.size == 0:
            continue
        near = near[np.hypot(*(b[near, :2] - b[i, :2]).T) < reach[i] + reach[near]]
        if near.size:
            alive[near[probiou_one(b[i], b[near]) > iou_threshold]] = False
    return order[np.asarray(keep, dtype=np.int64)]


# ---------------------------------------------------------------------------------------------- fragment join


def _square(boxes: np.ndarray) -> np.ndarray:
    """Near-square canonical boxes (``L / W < SQUARE_RATIO``): their angle is not used."""
    return boxes[..., 2] < SQUARE_RATIO * boxes[..., 3]


def _axial_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Difference of axial angles (mod π), in ``[0, π/2]``."""
    d = np.mod(a - b, np.pi)
    return np.minimum(d, np.pi - d)


def _joint_direction(members: np.ndarray, offset_m: float, angle_deg: float) -> np.ndarray:
    """Axis angle in ``[0, π)`` fitted to member centres and angles; ``members`` is ``(..., k, 5)``.

    The axis normal ``n`` minimises ``nᵀ M n`` with ``M = Σ L_k (c_k - c̄)(c_k - c̄)ᵀ / offset² + Σ L_k u_k u_kᵀ /
    sin²(angle)`` (c̄ the length-weighted mean centre, u_k the member directions, near-square members without the
    angle term), so the axis is the principal direction of ``M``: closed form for a 2 x 2 matrix. Far-apart centres
    fix the line; overlapping duplicates fall back on their angles (docs/postprocessing.md 3.4).
    """
    length = members[..., 2]
    centres = members[..., :2]
    mean = (centres * length[..., None]).sum(-2) / length.sum(-1)[..., None]
    d = centres - mean[..., None, :]
    spread = np.einsum("...k,...ki,...kj->...ij", length, d, d) / max(offset_m, _TINY) ** 2
    weight = np.where(_square(members), 0.0, length)
    u = np.stack([np.cos(members[..., 4]), np.sin(members[..., 4])], axis=-1)
    angles = np.einsum("...k,...ki,...kj->...ij", weight, u, u) / math.sin(math.radians(angle_deg)) ** 2
    m = spread + angles
    return np.mod(0.5 * np.arctan2(2 * m[..., 0, 1], m[..., 0, 0] - m[..., 1, 1]), np.pi)


def fit_axis(members: ArrayLike, offset_m: float, angle_deg: float) -> np.ndarray:
    """One canonical box ``(5,)`` for member boxes ``(k, 5)`` (metres): the joined bridge.

    Direction from ``_joint_direction``; length = extent of the members' axis end points along it; width and lateral
    position = length-weighted means of the members' widths and centres. Always rebuilt from the original members.
    """
    m = canonical(members)
    theta = float(_joint_direction(m, offset_m, angle_deg))
    u = np.array([math.cos(theta), math.sin(theta)])
    n = np.array([-u[1], u[0]])
    length = m[:, 2]
    own = np.stack([np.cos(m[:, 4]), np.sin(m[:, 4])], axis=1) * (length / 2)[:, None]
    along = np.concatenate([(m[:, :2] + own) @ u, (m[:, :2] - own) @ u])
    lateral = (m[:, :2] @ n * length).sum() / length.sum()
    centre = u * (along.min() + along.max()) / 2 + n * lateral
    width = (m[:, 3] * length).sum() / length.sum()
    return canonical(np.array([centre[0], centre[1], along.max() - along.min(), width, theta]))


def _members_fit(box: np.ndarray, members: np.ndarray, cfg: MergeParams) -> bool:
    """Every member's centre within ``merge_offset_m`` of the axis, and its angle within ``merge_angle_deg``."""
    u = np.array([math.cos(box[4]), math.sin(box[4])])
    lateral = np.abs((members[:, :2] - box[:2]) @ np.array([-u[1], u[0]]))
    angle_ok = _square(members) | (_axial_diff(members[:, 4], box[4]) <= math.radians(cfg.merge_angle_deg))
    return bool(np.all(lateral <= cfg.merge_offset_m) and np.all(angle_ok))


def _gap_direction(pair: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Axis along which the gap of a pair is measured: the jointly fitted axis (docs/postprocessing.md 3.4)."""
    return theta


def _pair_tests(
    a: np.ndarray, b: np.ndarray, edge_a: np.ndarray, edge_b: np.ndarray, cfg: MergeParams
) -> tuple[np.ndarray, np.ndarray]:
    """``(ok, cost)`` for pairs of group boxes ``a``, ``b`` ``(P, 5)``: the joint test of docs/postprocessing.md 3.4.

    One axis fitted to both: each centre within ``merge_offset_m`` of it, each angle (near-square boxes excepted)
    within ``merge_angle_deg``, their intervals along it at most ``merge_gap_m`` apart (overlap is a negative gap),
    widths within ``WIDTH_RATIO``, and with ``merge_requires_edge`` at least one touching a window cut or no-data.
    ``cost = lateral / offset + angle / angle_deg + max(gap, 0) / gap``.
    """
    pair = np.stack([a, b], axis=1)  # (P, 2, 5)
    theta = _joint_direction(pair, cfg.merge_offset_m, cfg.merge_angle_deg)
    normal = np.stack([-np.sin(theta), np.cos(theta)], axis=-1)
    length = pair[..., 2]
    side = np.einsum("pki,pi->pk", pair[..., :2], normal)
    mid = (side * length).sum(-1) / length.sum(-1)
    lateral = np.abs(side - mid[:, None]).max(-1) / max(cfg.merge_offset_m, _TINY)

    square = _square(pair)
    angle = np.where(square, 0.0, _axial_diff(pair[..., 4], theta[:, None])).max(-1)
    angle /= math.radians(cfg.merge_angle_deg)

    axis = _gap_direction(pair, theta)
    along = np.einsum("pki,pi->pk", pair[..., :2], np.stack([np.cos(axis), np.sin(axis)], axis=-1))
    half = np.where(square, length / 2, length / 2 * np.abs(np.cos(_axial_diff(pair[..., 4], axis[:, None]))))
    gap = np.abs(along[:, 0] - along[:, 1]) - half.sum(-1)

    widths = pair[..., 3]
    ok = (
        (lateral <= 1.0)
        & (angle <= 1.0)
        & (gap <= cfg.merge_gap_m)
        & (widths.max(-1) <= WIDTH_RATIO * widths.min(-1))
    )
    if cfg.merge_requires_edge:
        ok &= edge_a | edge_b
    return ok, lateral + angle + np.maximum(gap, 0.0) / max(cfg.merge_gap_m, _TINY)


def _candidate_pairs(boxes: np.ndarray, cfg: MergeParams) -> np.ndarray:
    """``(E, 2)`` index pairs ``i < j`` that could ever pass the pair test: centres at most ``(L_i + L_j) / 2 +
    merge_gap_m + 4 merge_offset_m`` apart (a necessary condition with margin; dense, so at most MAX_JOIN_BOXES²)."""
    reach = boxes[:, 2] / 2 + (cfg.merge_gap_m + 4 * cfg.merge_offset_m) / 2
    d = np.hypot(*(boxes[:, None, :2] - boxes[None, :, :2]).transpose(2, 0, 1))
    i, j = np.nonzero(np.triu(d <= reach[:, None] + reach[None, :], k=1))
    return np.stack([i, j], axis=1)


@dataclass(frozen=True)
class JoinResult:
    """Output of ``join_fragments``: one entry per output box, best score first."""

    boxes: np.ndarray  # (G, 5) canonical xywhr, metres
    scores: np.ndarray  # (G,) best member score
    members: tuple[np.ndarray, ...]  # indices into the input boxes, one array per output box
    # (G,) bool: a join with a member near no-data (a missing tile); internal, logged, not a feature property
    across_missing: np.ndarray


def join_fragments(
    boxes: ArrayLike,
    scores: ArrayLike,
    cfg: MergeParams | None = None,
    *,
    edge: ArrayLike | None = None,
    nodata: ArrayLike | None = None,
    max_boxes: int = MAX_JOIN_BOXES,
) -> JoinResult:
    """Join the pieces of bridges cut by window edges or missing tiles (docs/postprocessing.md 3.4); metres.

    Args:
        boxes: ``(N, 5)`` ``xywhr`` in a local metric frame: every window's boxes (``suppress_duplicates`` comes
            after the join).
        scores: ``(N,)``; a joined box takes the best member score.
        cfg: ``merge_angle_deg``, ``merge_offset_m``, ``merge_gap_m``, ``merge_requires_edge`` (defaults: ``MergeParams``).
        edge: ``(N,)`` bool, the box comes close to an inner window side or to no-data (``bd_hot.georef.cut_flags``).
            ``None`` means every box touches one (the edge rule then never blocks a join).
        nodata: ``(N,)`` bool, the box comes close to a missing tile; only feeds ``across_missing``.
        max_boxes: the join runs on the ``max_boxes`` best boxes; the others are returned alone (a warning is logged).

    Agglomerative: the cheapest passing pair is joined first, the axis is refitted from all original members, and the
    join is refused (for good) when a member no longer fits it. A heap keeps the candidate pairs, so the cost grows
    with the pairs of neighbouring boxes, not with ``N²`` per step. The result does not depend on the input order:
    boxes are ranked by score, then ``cx``, then ``cy`` first.
    """
    cfg = cfg or MergeParams()
    b = canonical(boxes)
    if b.ndim != 2:
        raise ValueError(f"expected boxes (N, 5), got shape {b.shape}")
    n = len(b)
    s = np.asarray(scores, dtype=np.float64)
    e = np.ones(n, dtype=bool) if edge is None else np.asarray(edge, dtype=bool)
    nd = np.zeros(n, dtype=bool) if nodata is None else np.asarray(nodata, dtype=bool)
    if s.shape != (n,) or e.shape != (n,) or nd.shape != (n,):
        raise ValueError(
            f"scores, edge and nodata must have shape ({n},); got {s.shape}, {e.shape}, {nd.shape}"
        )
    if n == 0:
        return JoinResult(np.zeros((0, 5)), np.zeros(0), (), np.zeros(0, dtype=bool))

    rank = np.lexsort((b[:, 1], b[:, 0], -s))
    if n > max_boxes:
        log.warning(
            "fragment join limited to the %d best of %d boxes (MAX_JOIN_BOXES); the others are kept unjoined",
            max_boxes,
            n,
        )
    head = rank[:max_boxes]
    hb, he = b[head], e[head]

    fitted = list(hb)
    members: list[list[int]] = [[i] for i in range(len(head))]
    group_edge = list(he)
    alive = [True] * len(head)
    neighbours: list[set[int]] = [set() for _ in range(len(head))]
    pairs = _candidate_pairs(hb, cfg)
    for i, j in pairs:
        neighbours[i].add(int(j))
        neighbours[j].add(int(i))
    heap: list[tuple[float, int, int]] = []
    if len(pairs):
        ok, cost = _pair_tests(hb[pairs[:, 0]], hb[pairs[:, 1]], he[pairs[:, 0]], he[pairs[:, 1]], cfg)
        heap = [(float(c), int(i), int(j)) for c, (i, j) in zip(cost[ok], pairs[ok], strict=True)]
        heapq.heapify(heap)

    refused = 0
    while heap:
        _, ga, gb = heapq.heappop(heap)
        if not (alive[ga] and alive[gb]):
            continue
        joined = members[ga] + members[gb]
        box = fit_axis(hb[joined], cfg.merge_offset_m, cfg.merge_angle_deg)
        if not _members_fit(box, hb[joined], cfg):
            refused += 1
            continue
        g = len(fitted)
        fitted.append(box)
        members.append(sorted(joined))
        group_edge.append(group_edge[ga] or group_edge[gb])
        alive[ga] = alive[gb] = False
        alive.append(True)
        near = {h for h in neighbours[ga] | neighbours[gb] if alive[h]}
        neighbours.append(near)
        for h in near:
            neighbours[h] -= {ga, gb}
            neighbours[h].add(g)
        if near:
            others = np.fromiter(near, dtype=np.int64)
            ok, cost = _pair_tests(
                np.repeat(box[None], len(others), axis=0),
                np.stack([fitted[h] for h in others]),
                np.full(len(others), group_edge[g]),
                np.array([group_edge[h] for h in others]),
                cfg,
            )
            for c, h in zip(cost[ok], others[ok], strict=True):
                heapq.heappush(heap, (float(c), min(g, int(h)), max(g, int(h))))

    out = [(fitted[g], [int(head[k]) for k in members[g]]) for g in range(len(fitted)) if alive[g]]
    out += [(b[k], [int(k)]) for k in rank[max_boxes:]]
    best = [max(s[m] for m in mem) for _, mem in out]
    order = sorted(range(len(out)), key=lambda k: -best[k])  # stable: ties keep the rank order
    joins = sum(len(out[k][1]) > 1 for k in order)
    result = JoinResult(
        boxes=np.array([out[k][0] for k in order]).reshape(-1, 5),
        scores=np.array([best[k] for k in order], dtype=np.float64),
        members=tuple(np.array(out[k][1], dtype=np.int64) for k in order),
        across_missing=np.array(
            [len(out[k][1]) > 1 and bool(nd[out[k][1]].any()) for k in order], dtype=bool
        ),
    )
    log.debug(
        "join: %d box(es) -> %d (%d join(s), %d refused by the refit, %d candidate pair(s))",
        n,
        len(order),
        joins,
        refused,
        len(pairs),
    )
    return result
