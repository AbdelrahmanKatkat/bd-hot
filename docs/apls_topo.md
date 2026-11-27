> **Implementation status (2026-11-26).** Done: `src/bd_hot/{road_graph,attach,apls,topo,crossing,evaluate_network}.py`,
> `scripts/score_bridges.py`, `tests/` (43 passed; ruff check and format clean), this page rewritten as a standalone
> document with every table of section 7 re-run on the new code. Next: E1/E2 (OSM bridge geometry and the OSM-imagery
> offset at bridges, which settle `min_crossing_m` and `join_m` for real boxes), then real detector output (E3/E4).

# Network metrics for bridges: crossing connectivity, Bridge-macro APLS and Bridge-TOPO

This page specifies how predicted bridges (oriented boxes from `bd-hot`) are judged as parts of a road network, gives the
evidence for every setting, and records the validation of the implementation in `src/bd_hot/{road_graph,attach,apls,topo,crossing,evaluate_network}.py`. It is
self-contained: the definitions start from first principles and from the published metrics (SpaceNet APLS, TOPO, Sat2Graph,
CRESI; section 11). Written 2026-11-26; it deepens and corrects section 11 of `docs/research.md`.

Tags: **[V]** verified (source or file named), **[M]** measured (script named), **[P]** proposal, **[?]** open (with the
experiment that settles it).

| Section | Content |
|---|---|
| 1 | Summary, corrections to research.md, review requirements |
| 2 | Why bridges need their own metrics |
| 3 | Definitions |
| 4 | Settings and their evidence |
| 5 | Corner cases |
| 6 | Differences from SpaceNet APLS and TOPO |
| 7 | Validation results (all re-run on `bd_hot.evaluate_network` and its modules) |
| 8 | Implementation |
| 9 | Known limitations |
| 10 | Open questions |
| 11 | Sources |

---

## 1. Summary

**What is measured.** Whether predicted bridges restore the crossings the real ones provide, and only those. Position is left
to the axis metrics of research.md 10.2; here a bridge is worth the detour it saves. Every map is layer-aware (lines join only
at shared OSM nodes), predicted boxes join the roads only at their two ends, and each bridge counts once.

| Metric | In one line |
|---|---|
| **Crossing connectivity recall / precision** (headline) | share of reference (predicted) crossings whose two ends are joined in the other map, on distinct nodes, by a route at most 20 m longer than the deck |
| **Bridge-macro APLS** | SpaceNet's APLS credit `max(0, 1 - abs(L - L')/L)` over the pairs of points within 100 m of a bridge's ends whose shortest route crosses it; mean per bridge, pooled per bridge over the split, both directions, harmonic mean |
| **Bridge-TOPO** (endpoint) | holes and marbles (Biagioni and Eriksson) from origins within 50 m of a bridge's ends; holes are the places reached over the deck up to 50 m beyond its far end; per bridge, F1 of the two directions. Deck and combined TOPO are diagnostics |
| **End-to-end change** | the reference-side metrics (APLS part 1, TOPO recall, crossing recall) with predicted roads alone and with the predicted bridges attached to them; the difference is what the bridge model adds |

**Findings** [M], all from the new code (section 7):

- A plain APLS cannot judge a bridge model. On 64 m tiles a missing bridge costs about 1%, whether the next crossing is 15 m
  or 400 m away; over the whole area, all pairs dilute it (0.970 for a 15 m detour, 0.965 for 180 m). Planar noding makes
  every overpass a junction (16 in the 4 km² of Hue).
- The reference against itself scores 1 on every metric, in 11 synthetic scenes (overpasses, viaducts, twins, T heads, a
  branched deck) and on Hue (21 scored crossings, 63,029 graph nodes, about 5 s per run).
- Under controlled errors the metrics fall nearly monotonically: in 19 series on Hue, 5 small rises with the oriented
  attach (largest +0.014, all at 1-4 m shifts or 4-6 m cuts), 1 with the nearest attach (+0.003). No cliff inside the
  plausible offset range: Bridge-macro APLS 0.93 at a 3 m shift against 0.95 unshifted.
- **The box representation has a ceiling.** Perfect per-way boxes score 0.95 on Hue (branched footway decks, curved ways),
  0.89 when one box covers a structure of parallel ways (one box restores one way).
- Bridge-macro APLS and Bridge-TOPO move together (r = 0.984 over 279 runs). TOPO is the local, harsher view; deck TOPO falls
  to 0 at a 5 m shift (it judges position again) and is only a diagnostic.

**Defaults** (section 4): `join_m` 8 m, oriented attach, under-deck filter, both box axes; `radius_m` 100 m; `topo_radius_m`
50 m beyond the far end; `snap_m` and `tolerance_m` 4 m; `control_m` and `min_path_m` 10 m; `sample_m` 2 m; `slack_m` 20 m;
`min_crossing_m` 2 m; cleaning 2 / 2 / 5 m with decks protected; the whole AOI as one graph.

### 1.1 Corrections to research.md section 11

| research.md | Said | Now | Evidence |
|---|---|---|---|
| 11.2 | shared OSM nodes give equal coordinates, so coordinate equality is exact | key by node id, coordinates only for lines without ids; only vertices are shared in the graph (interpolated points never join); decks protected from the cleaning | 3.2, 7.1 |
| 11.3 attach | nearest road within `join_m` | plus an under-deck filter (a short box on a 12 m overpass would join the road below), the other boxes' axes as candidates (viaduct joints), oriented ranking | 3.5, 7.2, 7.5 |
| 10.2 | near-square boxes (ratio < 1.5) have an ambiguous axis | both axes for every box: an 8 x 20 m short wide bridge (ratio 2.5) needs its cross axis | 7.2 |
| 11.3 table | a false "bridge" over a plain road gets credit 1 | it is loose (the road crosses its core) or redundant (it doubles a street); it changes no route; counted, charged by the object metric | 7.2, 7.7 |
| 11.3 | part 1 / part 2 per area, area left out without reference bridges | pooled per bridge over the split, so false bridges in empty areas stay visible | 3.12, 7.7 |
| 11.4 | TOPO origins on the deck and near the ends, fixed radius | deck origins add a cliff at `tolerance_m` (0.96 at a 4 m shift, 0 at 5 m); a fixed radius leaves bridges longer than it without holes. Endpoint origins, holes over the deck, radius beyond the far end | 7.4 |
| 11.5 | restored if the route is at most `(1 + 0.25) L_b` | at most `L_b + 20 m`, on two distinct placed ends; the connector excess is about twice the lateral offset whatever the length, so a ratio fails short bridges | 3.9, 7.5 |
| 11.6 | AOI or 1 km windows; `join_m` 5-10; radius 50-100; TOPO 30-50; 512 control points per bridge | whole AOI as one graph; 8; 100; 50 (beyond the far end); limits per area and per bridge | section 4 |
| 11.7 | end-to-end with a generic road scorer and planar noding | the reference is layer-aware in every mode; predicted roads keep their own topology; the end-to-end change is the change of the reference-side bridge metrics when the bridges are added | 3.10, 7.6 |
| 11.3 table | a missed twin 15 m away costs little | confirmed (part 1 0.88); kept on purpose as transport utility; instance completeness is the object metric's | 3.6, 7.2 |
| 11.8 (D7) | where the code lives | in this repository, `bd_hot.evaluate_network` and its modules (`eval` extra), with no dependency on any other road code | section 8 |

### 1.2 Review requirements

The external review of research.md (2026-11-26, research.md 0.4 item 17) asked for ten properties. Where each is met:

| # | Requirement | Where | Checked by |
|---|---|---|---|
| 1 | Node identity: lines join at shared node ids, not at equal coordinates | 3.2, `graph.lines_from_ways`, `graph.build_graph` | `test_node_ids_decide_over_coordinates`, fixture `two_bridges_*` (towpath under a deck) |
| 2 | Decks protected from the cleaning | 3.2, `graph.layer_network` | `test_cleaning_removes_noise_but_never_a_deck`, 7.7 |
| 3 | Oriented attachment, under-deck filter, both axes | 3.4, 3.5, `attach.attach` | `test_overpass_box_never_joins_the_road_below`, `test_short_wide_bridge_needs_its_cross_axis`, 7.5 |
| 4 | Distinct ends for crossing connectivity | 3.9, `crossing.crossing_connectivity` | `test_collapsed_attachment_is_not_a_crossing` |
| 5 | Layer-aware reference in both modes | 3.10, `evaluate.score_area` | `test_end_to_end_reference_keeps_the_overpass` |
| 6 | Documented ties (twin bridges) | 3.6 | `test_missing_twin_costs_little_on_apls_and_much_on_topo` |
| 7 | Endpoint TOPO; deck TOPO as a diagnostic only | 3.8, `topo.bridge_topo` | `test_deck_topo_is_a_diagnostic_with_a_cliff`, 7.4 |
| 8 | Explicit empty-case policy that keeps false positives visible | 3.12, `evaluate.summarise` | `test_empty_cases`, 7.7 |
| 9 | Per-bridge pooling over the split | 3.7, `evaluate.BridgeTally` | `test_pooling_per_bridge_keeps_false_bridges_of_empty_areas` |
| 10 | Controlled monotonicity tests | 7.5 | `analyse_hue.py`, `mono.py` (scratch) |

---

## 2. Why bridges need their own metrics

**What a bridge is worth.** To a road network, a bridge is one edge. Its value is the detour it saves: without it, people on one
bank reach the other by the next crossing, which may be 15 m or 15 km away. Where the bridge lies on the image (position,
angle, length) is judged by the axis metrics (research.md section 10). A network metric for bridges should therefore ask one
question: **do the predicted bridges restore the crossings that the real ones provide, and only those?**

APLS (Van Etten et al. 2018) answers a different question: how well the shortest routes of a whole road map are reproduced,
over all pairs of control points. Applied to bridges it fails in three ways [M] `val_why.py` (a SpaceNet-style APLS built on
`bd_hot.road_graph`: all pairs of control points, `min_path_m` 10 m, `snap_m` 4 m, both directions, harmonic mean; the
reference ways as the prediction, with one bridge removed):

| Scene | Missing bridge, next crossing | APLS on 64 m tiles (tiles changed) | APLS, whole area, all pairs | Bridge-macro APLS / part 1 |
|---|---|---|---|---|
| two bridges | 400 m away | 0.988 (4 of 56) | 0.871 (51,040 pairs) | 0.67 / 0.50 |
| twin bridges | 15 m away | 0.985 (4 of 36) | 0.970 (29,099 pairs) | 0.90 / 0.88 |
| grid town, 3 bridges | 180 m away | 0.991 (4 of 100) | 0.965 (572,985 pairs) | 0.82 / 0.69 |

1. **Tiles are too small to see a detour.** A crossing and its alternative never fit in one tile of tens of metres; inside a
   tile a gap is a gap. A missing bridge costs about 1%, the same whether the next crossing is 15 m or 400 m away.
2. **All pairs dilute the bridges.** Over the whole area most routes never cross the river, so a missing bridge is a small
   share of the pairs, and the 180 m detour of the grid town scores almost like the 15 m detour of the twins. The pair count
   also grows with the square of the road length: 573,000 pairs for 1,071 control points in a 640 x 600 m town.
3. **Planar noding joins what a bridge separates.** A scorer that unites all lines turns every crossing into a junction; for a
   bridge over a road that junction is exactly what does not exist (16 such false junctions in Hue, 7.5). Even without the
   union, keying interpolated points by their coordinates joins two crossing lines wherever two such points coincide (7.1).

**What follows.** The bridge metrics below keep APLS's credit, SpaceNet's snapping and TOPO's holes and marbles, and change
three things: the graph is layer-aware, only routes that cross a bridge are scored, and each bridge counts once.

---

## 3. Definitions

The values of the settings are in section 4, each with its evidence in section 7.

### 3.1 Inputs

Everything is in metres, in the local UTM zone of the area. The predictions are **one merged, georeferenced set of boxes for
the whole area** (after cross-window suppression and fragment joining, research.md section 8), never the raw boxes of
overlapping windows: a bridge seen in two windows would otherwise count twice.

| Symbol | Content |
|---|---|
| `A` | the scored area (AOI) polygon |
| `R` | reference roads: OSM `highway=*` ways as lines, each with its **OSM node ids** and a bridge flag |
| `B` | predicted bridges: oriented boxes (four corners) above the serving confidence, merged over the area |
| `Q` | predicted roads (optional; end-to-end mode only), as lines with their own topology |

### 3.2 Layer-aware network [P]

`net(lines, A)`, used for every map:

1. **Clip** each line to `A` on its own (no union). A point where a line leaves `A` gets an identity of its own: a dead end.
2. **Split** each line at every vertex it shares with another line (or with itself). For the reference, "shared" means the
   **same OSM node id**: two distinct nodes at the same coordinates stay apart. Coordinate equality is the fallback for lines
   without ids (predicted roads, predicted axes). Lines now meet only at their ends, and only where OSM has a shared node: a
   line that crosses another without a shared node stays unconnected, so an overpass stays an overpass. Two consecutive
   vertices of one line at the same coordinates are one place (their ids are united).
3. **Clean**, until nothing changes: loops, and bubbles (two pieces between the same two nodes) shorter than `loop_m` in all
   lose their longer side; dead-end spurs shorter than `spur_m` hanging from a junction are removed; connected parts shorter
   than `piece_m` in all are removed; pieces meeting two at a node (and of the same kind, deck or road) are merged, so the
   rules measure roads between junctions, not OSM ways. The rules look only at line ends, so they never join crossing lines.
   Why: a vectorised or hand-digitised network carries noise far below the size of a road (a loop or a spur shorter than a
   lane, a fragment left by clipping); both maps get the same cleaning, so it is fair.
4. **Decks are protected.** No rule removes a deck piece (reference bridge way, predicted axis or connector), so a short bridge
   is never removed, and its ends stay nodes.

The **graph** shares only vertices between pieces (by node id, or by coordinates as the fallback). Control points (every
`control_m` at most, ends included) and TOPO samples (centres of equal steps of at most `sample_m`) are interpolated inside a
piece and belong to that piece alone, even where another piece passes through the same coordinates. An edge is a **deck edge**
when it comes from a deck piece.

### 3.3 Bridges in a graph

- A **bridge** is a connected component of deck edges. Several bridge ways of one viaduct form one bridge; twin carriageway
  bridges that do not touch are two bridges.
- Its **ends** `E_b` are the deck nodes that also touch a road (non-deck) edge: where the bridge meets the rest of the network.
- `δ_b(e_i, e_j)` is the route length between two ends along the deck only. For a two-ended bridge, `L_b = δ_b(e_1, e_2)`.
- Its **crossing** is the pair of ends farthest apart along the deck (the only pair for a two-ended bridge).
- **Classes** (every bridge of either map is in exactly one, and the counts are always reported):

| Class | Rule | Scored by |
|---|---|---|
| loose | fewer than two ends (cut by the edge of `A`, a dead end, a box whose end reaches no road) | nothing; counted |
| collapsed | the two ends of its crossing are less than `min_crossing_m` apart (straight line) | nothing; counted |
| redundant | a crossing, but no shortest route between candidates uses it (it doubles an existing road) | crossing connectivity only |
| scored | a crossing used by at least one crossing pair (3.6) | every metric |

- The **context graph** of a map is its graph with every deck edge removed.

### 3.4 Predicted axes [P]

For each box (centre `c`, long side `ℓ` along the unit vector `t`, short side `w` along `n`), two axes are tried: the long
axis `c ± (ℓ/2) t` and the cross axis `c ± (w/2) n`. The kept axis is the one whose two ends both find a road (3.5) within
`join_m`; if both do, the one with the shorter connectors; if neither does, the long axis. Short bridges are often wider than
long (a wide road over a narrow stream), and the long axis of their box then lies across the road (7.2).

### 3.5 Attach [P]

The **context roads** `C` depend on the mode:

| Mode | `C` | Judges |
|---|---|---|
| **Oracle** (main) | `R` without its bridge ways | the bridge model alone: the roads are perfect |
| **End-to-end** | `Q`, predicted roads from any road model | roads plus bridges, the whole mapping chain |

Each end `p` of each axis joins **one** point `q`: the best-ranked point of the lines of `C` and of the other boxes' axes
within `join_m` (for each line, its nearest point to `p`), through a straight **connector** `pq` (an end closer than 1e-6 m
moves onto `q` instead). `q` becomes a vertex of its line, so the layer-aware network joins them. Two filters:

- **Under-deck filter.** A line that crosses the box shrunk to half its size (same centre and direction) passes under or over
  the deck and is never joined.
- **Loose ends.** An end with nothing within `join_m` stays loose.

The deck of a predicted bridge is its axis plus its connectors. The graphs are

    G_ref = graph(net(R, A))
    G_hyp = graph(net(C ∪ axes ∪ connectors, A))

**Variants** (7.2, 7.5, 7.7):

| Variant | Candidates for `q`, ranked by | Use |
|---|---|---|
| nearest | all lines of `C` and the other axes; distance | the plain reference ranking |
| **oriented** (default) | the same; distance x (2 - abs(cos θ)), θ the angle between the axis and the road at `q` | main score: a bridge continues its approach road, so a road along the axis keeps its distance and a road at a right angle (a riverside road passing the bridge head) counts double. Equal to nearest on every synthetic case, equal or slightly better on Hue (7.5) |
| **prior** (oracle only) | only the road ends left by removing the reference decks (the reference bridge ends), and the other axes; distance | isolates the box geometry from the attach. It cannot create a false shortcut away from a real bridge, so it hides false bridges: never the headline |

Rejected after measurement with the earlier prototype [M]: joining **every** line within `join_m` (it joined the road passing
under the deck end: part 2 0.35 for a perfect box) and "covered" (nearest plus the lines within the box width: it added a
15 m U-turn between twin carriageways, part 2 0.93). Neither is implemented.

### 3.6 Crossing pairs

For a scored bridge `b` of a source graph `G` (reference or hypothesis), with ends `E_b`:

- **Candidates** `K_b`: control points of `G` that are not inside a deck and are at most `radius_m` from an end along the
  **context** graph (no deck crossed, this one's or another's). Each bridge is thus judged on its own banks.
- A pair `(u, v)` of candidates **crosses** `b` when its shortest route in the full graph `G` goes over the deck:

      d(u, v) = min over ends i != j of  d(u, e_i) + δ_b(e_i, e_j) + d(e_j, v)      (within a relative 1e-6)

  and `d(u, v) >= min_path_m`.
- **Ties count as crossing.** When two bridges give equally short routes (twin bridges), the pair is a crossing pair of both.
  A missed twin then costs little: the route over the other twin is about as long. This is **transport utility** (how much
  longer trips become), and it is intended; whether every bridge instance was found is the object metric's question
  (research.md 10.2).

### 3.7 Bridge-macro APLS [P]

One direction, source map `G_s` against target map `G_t`, scored bridge `b` of `G_s`:

    credit(u, v) = max(0, 1 - |L - L'| / L)     L = d_s(u, v), L' = d_t(u', v')
    credit(u, v) = 0                            if u or v has no edge of G_t within snap_m, or u', v' are not joined

where `u'`, `v'` are `u`, `v` placed on the nearest edge of `G_t` within `snap_m` (the edge is split there, as SpaceNet inserts
control points into the proposal graph). When a road edge and a deck edge are equally near, a candidate (a road point) goes
on the road. The bridge's score is the mean credit over its crossing pairs.

- **Part 1** (missing bridges): the scored reference bridges against `G_hyp`.
- **Part 2** (false bridges): the scored predicted bridges against `G_ref`.
- **Bridge-macro APLS** = `2 · part1 · part2 / (part1 + part2)`, 0 if either part is 0 or undefined (3.12).

**Aggregation: per bridge, over the whole split.** Part 1 is the mean over every scored reference bridge of the split, part 2
the mean over every scored predicted bridge, whatever area they are in. Each bridge counts once, whatever its number of
pairs ("macro"): the pair count grows with the square of the road length around a bridge, so a mean over pairs would let a
long viaduct in dense streets outweigh ten village bridges. Pooling bridges rather than averaging areas keeps a false bridge
visible when its area has no reference bridge (3.12).

In oracle mode every candidate lies on a context road present in both maps, so the placing is exact and only the route over
the river changes: **the credit measures the detour**, nothing else.

### 3.8 Bridge-TOPO [P]

Holes and marbles (Biagioni and Eriksson 2012): samples every `sample_m`, an exact maximum one-to-one matching within
`tolerance_m` (Hopcroft-Karp, `scipy.sparse.csgraph.maximum_bipartite_matching`). Three choices of origins:

| Variant | Origins of bridge `b` | Holes of origin `u` | Marbles |
|---|---|---|---|
| **endpoint TOPO** (headline Bridge-TOPO) | context control points within `topo_radius_m` of an end | source samples at most `topo_radius_m` beyond the far end `e_j` (context graph) whose shortest route from `u` crosses `b` (3.6 with a sample for `v`); never a deck sample | target samples within `R_u = min_i d(u, e_i) + max δ_b + topo_radius_m` of `u'` |
| deck TOPO (diagnostic) | control points inside the deck | every source sample within `R_u = max_i d(u, e_i) + topo_radius_m` | target samples within `R_u` of `u'` |
| combined (diagnostic) | both | as above | as above |

The radius is **adapted to the bridge**: it runs `topo_radius_m` beyond the far end (endpoint) or beyond the farther end
(deck); `R_u` is the farthest a hole can be from `u`. A fixed radius from the origin leaves bridges longer than the radius
without holes (7.4). Per bridge, score = matched holes / holes, pooled over its origins. **Recall** = mean over the scored
reference bridges (against `G_hyp`), **precision** = mean over the scored predicted bridges (against `G_ref`), Bridge-TOPO =
their F1. Deck TOPO places deck origins on the target within `tolerance_m`, so it judges the box's position again, with a
cliff at `tolerance_m` (7.4): a diagnostic of placement on the deck, not a connectivity score.

### 3.9 Crossing connectivity recall and precision [P]

A crossing bridge `b` of `G_s` (class scored or redundant) is **restored** in `G_t` when

1. both ends of its crossing are placed on `G_t` within `snap_m`, on **two distinct nodes** (when a deck edge and a road edge
   are equally near, a bridge end goes on the deck: an end under the overlapping end of a too-long predicted deck goes on
   that deck, 7.3), and
2. their route in `G_t` is at most `δ_b + slack_m`.

A route between two distinct placed points cannot be shorter than the straight line between them, so (1) also bounds the
route from below: a "crossing" whose ends collapse onto one point is never restored. Collapsed bridges (ends closer than
`min_crossing_m`) are not crossings at all (3.3).

- **Crossing connectivity recall** = restored reference crossings / reference crossings.
- **Crossing connectivity precision** = restored predicted crossings / predicted crossings.

These are the numbers a mapper reads ("bridges restored", "false crossings"); Bridge-macro APLS and Bridge-TOPO grade them.
The slack is additive, not a ratio: a correct box offset sideways by `x` lengthens the route by about `2x` through its
connectors whatever the deck length, while a missing bridge leaves a detour of tens of metres or more (7.5).

### 3.10 End-to-end mode and the end-to-end change [P]

In end-to-end mode the boxes are attached to the predicted roads `Q` (3.5), and the same metrics are computed:

- the **reference is always layer-aware**: an overpass stays an overpass, in every mode;
- the **predicted roads keep their own topology**: their lines connect where they share vertices, and no extra noding is
  added (a road model that draws an overpass as a crossing has made a junction, and is charged for it wherever that junction
  shortens a scored route).

Two hypothesis maps with the same reference `R`:

    roads alone:        G_q   = graph(net(Q, A))                    (no predicted bridge)
    roads with bridges: G_hyp = graph(net(Q ∪ axes ∪ connectors, A))

The **end-to-end change** is the difference of the reference-side metrics (APLS part 1, TOPO recall, crossing recall)
between `G_hyp` and `G_q`: what the bridge model adds to the road map. The roads alone have no predicted bridge, so the
precision side has no "before"; it is reported for `G_hyp` only. A general road metric (all pairs of the whole map) is out of
scope: it judges the road model, and section 2 shows it cannot see a bridge.

### 3.11 What each level judges

| Question | Metric | Where position enters |
|---|---|---|
| Is the bridge in the right place, direction and length? | axis matching, axis line F1 (research.md 10.2) | everything |
| Does a predicted bridge exist for each real one, and vice versa (instance completeness)? | object precision / recall by axis matching | match thresholds |
| Does the predicted bridge restore the crossing, and how much detour is left? | crossing connectivity recall / precision, Bridge-macro APLS, endpoint Bridge-TOPO | only through `join_m` (an end that reaches no road) and, mildly, the connector lengths |

In oracle mode the network metrics see position only when it breaks the connection (and through the connector lengths, about
0.01 Bridge-macro APLS per metre of lateral offset on a 40 m bridge), so a bridge is not charged twice for an offset the axis
metrics already charge. Deck TOPO is the exception, which is why it is a diagnostic.

### 3.12 Empty cases and aggregation

| Case (one area) | Bridge-macro APLS | Bridge-TOPO | Crossing connectivity | Reported |
|---|---|---|---|---|
| reference empty, prediction empty | nothing added | nothing added | nothing added | counts 0 |
| reference empty, predicted bridges | part 2 gets every scored predicted bridge (a false crossing there scores 0); part 1 nothing | precision side only | precision side only | classes of the predicted bridges |
| reference bridges, prediction empty | part 1 gets every scored reference bridge (credit from the detours left); part 2 nothing | recall side only | recall side only | |
| both present | both parts | both | both | |

Over a split the parts are pooled per bridge (3.7), so an area without reference bridges still charges its false crossings.

- No scored reference bridge in the split: part 1, Bridge-macro APLS and Bridge-TOPO are **undefined** (None, reported with
  the counts), as SpaceNet leaves out a tile without a reference route.
- Reference bridges but no scored predicted bridge: part 2 and TOPO precision are undefined, and **Bridge-macro APLS and
  Bridge-TOPO are 0** (a map that restores no crossing scores the worst, as a missing proposal route scores credit 0 in
  SpaceNet's APLS).
- Crossing connectivity recall is undefined without reference crossings, precision without predicted crossings.

Predicted bridges that are loose, collapsed or redundant change no route: they are counted, and judged by the object metric.

---

## 4. Settings

| Setting | Value | Used by | Evidence |
|---|---|---|---|
| attach ranking | oriented: distance x (2 - abs(cos θ)) | attach | [M] equal to nearest on every synthetic case; on Hue equal or better under shift, cut and 5° rotation (7.5); 4 more small non-monotone steps than nearest (7.5) |
| `join_m` | 8 m | attach; also the largest fragment gap bridged | [M] the smallest value that holds through 6 m errors on Hue; a wrong road lies within 8 / 10 m of 16 / 25% of the bridge ends (7.5). [?] E2: the OSM-to-imagery offset at bridges (decks are displaced in off-nadir imagery) is not measured |
| under-deck filter | box shrunk to half its size | attach | [M] 7.2, 7.7: a 3 m short box on a 12 m overpass, a riverside road under the deck end |
| axes tried | long and cross, always | attach | [M] 7.2: the 8 x 20 m bridge |
| `snap_m` | 4 m | APLS placing, crossing ends | [V] SpaceNet inserts control points into the proposal graph within a 4 m buffer (Van Etten et al. 2018, §4.2.2); exact in oracle mode |
| `control_m` | 10 m | candidates, TOPO origins | [P] SpaceNet uses nodes plus midpoints every 50 m over city-scale graphs (§4.2.1); around one bridge, 50 m would leave 2-4 candidates per approach within `radius_m`. [M] 10 m gives a median 72 candidates per bridge on Hue (max 170) |
| `min_path_m` | 10 m | APLS | [V] the function default `min_path_length` of the CosmiQ `apls` code (section 11) |
| `radius_m` | 100 m | APLS candidates | [M] 7.4: 50 m charges a 15 m twin detour 0.19; 200 m forgives a false bridge 60 m from a real one (0.98) and triples the run time on the grid town |
| `topo_radius_m` | 50 m beyond the far end (adapted) | TOPO | [M] the adapted radius has no cliff before `join_m` (7.4); [P] 50 m keeps TOPO local (a missed twin 0.67, against 0.92 at 100 m) at a cost of about 0.05 per metre of lateral offset on a 40 m bridge |
| `sample_m` | 2 m | TOPO | [P] half the matching distance, the ratio of Sat2Graph's TOPO (5 m intervals, 10 m matching) [V]; `sample_m <= tolerance_m` is enforced, or a marble between two holes could match neither |
| `tolerance_m` | 4 m | TOPO placing and matching | [P] equal to `snap_m`, so APLS and TOPO place points alike; exact in oracle mode |
| `slack_m` | 20 m | crossing connectivity | [M] the valley between the connector excess of correct boxes (0-10 m for 384 of 462 imperfect crossings) and the detours of missing bridges (70 m or more, except one redundant footbridge), 7.5 |
| `min_crossing_m` | 2 m | bridge classes | [P] the same scale as the cleaning's noise threshold; [?] Q6 |
| cleaning `loop_m`, `spur_m`, `piece_m` | 2 m, 2 m, 5 m, decks protected | `net` | [P] a loop or spur shorter than a lane is digitising noise, a fragment shorter than a car is clipping debris; [M] on Hue they removed 1 loop, 7 spurs and 4 fragments and kept 1 deck stub (7.1) |
| area | the whole AOI as one graph | all | [M] Hue, 2 x 2 km and 100 km of road: 63,029 nodes, about 5 s per run |
| `max_graph_nodes` | 500,000 per area | graph | [P] 8 times Hue; with Dijkstra sources in batches of 32, one batch holds 32 x 500,000 distances (128 MB) |
| `max_candidates` | 1,000 per bridge | APLS | [P] 6 times Hue's largest (170 at 100 m); at most 500,000 pairs per bridge |
| combined score | none | | [P] the metrics are reported apart; crossing connectivity first |

Beyond a limit the scoring stops with an error naming the area (and the bridge, for candidates). The settings are evaluation
settings: frozen before the final test and never exposed as inference parameters (research.md 0.4 item 18).

---

## 5. Corner cases

Oracle mode, settings of section 4. "Charged by axis" means the case is left to the axis metrics (research.md 10.2).

| Case | Bridge-macro APLS | Bridge-TOPO (endpoint) | Crossing connectivity | Notes |
|---|---|---|---|---|
| Perfect prediction (any scene) | 1 | 1 | restored | 11 synthetic scenes and Hue's reference against itself (7.1, 7.2, 7.5) |
| Bridge missing, next crossing far | 0 for that bridge | 0 | not restored (recall) | |
| Bridge missing, twin 15 m away | small loss (part 1 0.88) | large loss (that bridge about 0.01) | not restored | ties credit redundancy: transport utility (3.6); instance completeness is the object metric's |
| Lateral offset up to `join_m` | about -0.01 per metre (40 m bridge) | about -0.05 per metre | restored | position is the axis metrics' job |
| Lateral offset beyond `join_m` | 0 | 0 | not restored | the box no longer reaches the road |
| Box short by up to `join_m` at one or both ends | no effect | no effect | restored | the connector replaces the missing deck |
| Box too long | -0.02 at 10 m too long along its road; T-junction heads -0.09 at 3 m | -0.03; -0.09 | restored | the axis overlaps its approach road; points under the overlap route out to the axis end and back |
| Rotation | no effect until an end moves `ℓ/2 · sin θ` > `join_m` | graded | restored until then | long bridges are sensitive: 3.1° for 300 m at 8 m |
| Joined at one end only | 0 for the reference bridge | 0 | not restored | the predicted bridge is loose, counted |
| False bridge over water | part 2 graded by the false shortcut it creates (0 if the real crossing is far) | precision drops | false crossing (precision) | |
| False box on a plain road | nothing | nothing | nothing | loose (the road crosses its core) or redundant (its ends join two cross streets, and it doubles the street); counted; charged by axis |
| Duplicate detections of one bridge | no effect | no effect | both restored | charged by axis (one-to-one matching) |
| Fragments of one bridge, gaps up to `join_m` | as one bridge | as one bridge | restored | ends join the next fragment's axis |
| Fragments with gaps beyond `join_m` | 0 | 0 | not restored | the merging of research.md section 8 must join them first |
| Overpass (bridge over a road) | no junction in either map | the same | the same | layer-aware graph; the road below is never joined (under-deck filter) |
| Short overpass, box 3-4 m short | 1 | 1 | restored | without the filter the end would join the road below |
| Riverside road under the deck end | not joined | not joined | restored | "all within `join_m`" would join it (rejected) |
| Bridge ending in T junctions | joined | joined | restored | |
| Short bridge wider than long | 1 (cross axis kept) | 1 | restored | both axes are always tried |
| Structure box over a dual carriageway or sidewalk ways | one way restored (0.83 on the synthetic dual carriageway) | 0.46 | one of two restored | measured limitation (7.5); "lanes" attach is open (Q1) |
| Long viaduct in several ways | one bridge | one bridge | one crossing | deck components |
| Branched deck (ramp or stairs on the bridge) | the crossing is the farthest pair of ends | | | a box cannot draw a branch: perfect boxes score below 1 (Hue ceiling, 7.5) |
| Bridge cut by the edge of `A` | not scored | not scored | not scored | loose; counted |
| Bridge under 2 m between ends | not scored | not scored | not scored | collapsed; decks are still protected from cleaning |
| Reference empty, false crossing predicted | part 2 = 0 for it, pooled over the split | precision side | false crossing | 3.12 |
| Reference bridge, nothing predicted | 0 | 0 | not restored | |
| Both empty | nothing added | nothing added | nothing added | |

---

## 6. Differences from SpaceNet APLS and TOPO

| | SpaceNet APLS / TOPO as published | Bridge metrics | Why |
|---|---|---|---|
| Object | a whole road map | each bridge, judged in its own neighbourhood | a bridge is worth the detour it saves (section 2) |
| Area | image tiles or a city graph | the whole AOI as one graph | a crossing and its alternative do not fit in a tile (section 2) |
| Noding | SpaceNet's graph builder joins lines only at shared vertices (`graphTools.py:143-195`), and SpaceNet 3 labels require that overpasses "should not share a point of connection" [V] | the same, keyed by OSM node ids (coordinates as the fallback) | an overpass is not a junction |
| Graph points | nodes plus midpoints every 50 m | vertices shared, control points every 10 m and samples every 2 m interpolated per piece and never shared | coinciding interpolated points would join an overpass (7.1); denser points grade short detours |
| Cleaning | none specified for the metric | loops and bubbles under 2 m, spurs under 2 m, fragments under 5 m; decks protected | noise far below a road's size; a short bridge must never be removed (7.7) |
| Pairs scored | all pairs of control points (APLS); every node as a TOPO origin | crossing pairs: candidates within `radius_m` of the bridge's ends (context graph), shortest route over the deck | all pairs dilute the bridges (section 2) |
| Credit, snapping | `max(0, 1 - abs(L - L')/L)`, missing route 0; 4 m insertion buffer | the same; ties at the placing go to the same kind of edge (road or deck) as the point | 3.7, 3.9 |
| Combination | harmonic mean of the two directions | the same, of the per-bridge means | |
| Averaging | per image or per city | mean over bridges, pooled over the split ("bridge-macro") | each bridge counts once; false bridges in areas without reference bridges stay visible |
| Undefined | no reference route: left out | split without a scored reference bridge: undefined (counts reported) | |
| TOPO holes | samples within a fixed radius of each origin | samples whose route crosses the bridge, up to `topo_radius_m` beyond the far end (adapted radius) | a fixed radius leaves long bridges without holes (7.4) |
| TOPO matching | marbles matched to holes within a distance | exact maximum one-to-one matching (Hopcroft-Karp) | a greedy match can leave a hole unmatched that another assignment would fill (`test_matching_is_one_to_one_and_maximum`) |
| TOPO pooling | counts pooled over origins | per bridge, then the mean over bridges | as APLS |
| New | - | attach of predicted axes, under-deck filter, both axes, bridge classes, crossing connectivity recall / precision | boxes are not lines |
| Limits | - | per area (graph nodes) and per bridge (candidates) | Hue alone has 63,029 nodes and 10,530 control points |

Relation to the published metrics [V, sources in section 11]: SpaceNet's APLS scores a missing path 0 credit (the worst) and
combines the two directions by harmonic mean, as here; Sat2Graph's APLS code uses the arithmetic mean, 50 m control spacing,
a 100 m shortest path and a 10 m snap; its TOPO uses 300 m (150 m on small tiles), 5 m intervals and a 10 m matching
distance. CRESI (SpaceNet 5) adds a travel-time APLS, still over all pairs, and notes that "overpasses and onramps remain
difficult". None of the APLS or TOPO codes found uses the bridge or layer flags. The only overpass-specific evaluations found
are Sat2Graph's crossing-point precision / recall (83.11% / 49.81%) and LineGraph2Road's crossing boxes matched at IoU 0.25:
both judge whether a crossing is predicted as unconnected, not the detour a bridge saves.

---

## 7. Validation results

Every number in this section was produced by `bd_hot.evaluate_network` and its modules as committed in this repository, from scripts in the scratch
folder `apls_topo_standalone/` (not in the repository; named per table). Interpreter: the workspace `.venv` (Python 3.12.9,
numpy 2.5.4, scipy 1.18.1, shapely 2.2.0, pyproj 3.8.0). The synthetic scenes are `tests/scenes.py`. An earlier prototype
produced the first version of these tables; where the new code differs, the difference is stated and explained.

### 7.1 Building blocks [M] `tests/test_graph.py`, `hue_check.py`, `hue_stats.py`

| Check | Result |
|---|---|
| overpass: road B on a 30 m deck over road A, no shared node, ramps 100 m out | two nodes at (0, 0) (A's control point and the deck's sample, never shared); route A(30, 0) → B(0, 100) = **211.4 m** by the ramp, not 130 m through a false junction |
| two ways crossing at (0, 0), each with a vertex there | distinct node ids: not joined (route infinite); one shared id: joined (100 m); no ids: joined by coordinates |
| tiny bridge: a 0.97 m bent deck and a 0.95 m ford between the same two nodes (a 1.92 m bubble) | the deck is kept (`decks_kept` 1, one bridge found); the same bubble without the bridge flag loses its longer side |
| Hue reference graph | 63,029 nodes, 63,523 edges, 10,530 control points, 50,988 samples, built in 0.2 s; 99.9 km of road in the area |
| Hue cleaning | 1 loop, 7 spurs and 4 fragments removed; 1 deck kept (the 0.6 m stub of a 12 m footbridge cut by the area's edge, which is loose either way) |
| Hue OSM node ids against coordinates | 3,988 node ids, 3,988 distinct coordinates: no two ids share a position, no id has two (earlier check of the same extract). Here coordinate keys would equal node identity; the implementation still keys by id, and the committed fixture `tests/data/two_bridges_*` holds a towpath under a deck at the deck vertex's coordinates with an id of its own |
| identity, Hue reference against itself | 1.00 on every metric, 21 scored bridges, 5.5 s |

Two defects were found by this re-run and fixed before the tables below were produced:

- **TOPO reach on branched decks.** The first version took the marbles' reach as the smallest `d(u, e_i) + δ_b(e_i, e_j)`
  over end pairs, which cuts off holes reached through a longer branch of a deck with three or more ends: Hue's reference
  against itself scored Bridge-TOPO 0.89. The reach is now `min_i d(u, e_i) + max δ_b + topo_radius_m`, the farthest a hole
  can be (identity 1.00); `test_branched_deck_against_itself_scores_one` covers it.
- **Placing ties for bridge ends.** A box 10 m too long lies along its approach roads; the reference bridge ends then sit both
  on the road stub and under the overlapping axis. Placed on the road (the rule for road points), the crossing needed a 40 m
  out-and-back and was not restored. Bridge ends now go on the deck when the two are equally near (3.9); candidates and TOPO
  origins stay on the road. `test_too_long_box_still_restores_the_crossing` covers it.

### 7.2 Synthetic cases [M] `val_cases.py`

Oracle mode, settings of section 4 (oriented attach). Boxes are 8 m wide unless stated. APLS / part 1 / part 2 are
Bridge-macro APLS; T- are Bridge-TOPO recall and precision; X- are crossing connectivity recall and precision; "-" is
undefined.

| Scene | Case | APLS | part 1 | part 2 | TOPO | T-rec | T-prec | X-rec | X-prec |
|---|---|---|---|---|---|---|---|---|---|
| one bridge (40 m) | perfect | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| one bridge | missing | 0.00 | 0.00 | - | 0.00 | 0.00 | - | 0.00 | - |
| one bridge | joined at one end only (box 15 m short) | 0.00 | 0.00 | - | 0.00 | 0.00 | - | 0.00 | - |
| one bridge | plus a false bridge 150 m away | 0.76 | 1.00 | 0.61 | 0.67 | 1.00 | 0.50 | 1.00 | 0.50 |
| two bridges 400 m apart | one missing | 0.67 | 0.50 | 1.00 | 0.67 | 0.50 | 1.00 | 0.50 | 1.00 |
| twin bridges 15 m apart | one missing | 0.90 | 0.88 | 0.91 | 0.67 | 0.51 | 1.00 | 0.50 | 1.00 |
| twin bridges 15 m apart | one 23 m wide box over both | 0.81 | 0.79 | 0.83 | 0.45 | 0.29 | 1.00 | 0.50 | 1.00 |
| dual carriageway, ways 12 m apart | perfect, one box per way | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| dual carriageway | one 20 m structure box | 0.83 | 0.82 | 0.85 | 0.46 | 0.30 | 1.00 | 0.50 | 1.00 |
| overpass, deck 30 m, ramps 100 m away | perfect | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| overpass, deck 30 m | missing | 0.00 | 0.00 | - | 0.00 | 0.00 | - | 0.00 | - |
| overpass, deck 30 m | box 5 m short at both ends | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| overpass, deck 12 m | perfect; box 3 or 4 m short at both ends | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| viaduct 300 m in 3 ways, 2 roads under it | perfect (one box) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| viaduct | 3 fragment boxes, gaps 2 or 6 m | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| viaduct | 3 fragment boxes, gaps 10 m; missing | 0.00 | 0.00 | - | 0.00 | 0.00 | - | 0.00 | - |
| grid town, 3 bridges of 60 m, 180 m apart | perfect | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| grid town | middle bridge missing | 0.82 | 0.69 | 1.00 | 0.80 | 0.67 | 1.00 | 0.67 | 1.00 |
| grid town | plus a false bridge over the river, 60 m from a real one | 0.95 | 0.99 | 0.92 | 0.87 | 1.00 | 0.77 | 1.00 | 0.75 |
| grid town | plus a false "bridge" box on a street (redundant) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| grid town | every bridge detected twice | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| riverside road under the deck, 5 m inside its end | perfect | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| bridge ending in T junctions on riverside roads | perfect | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| T junctions | box 3 m too long at both ends | 0.91 | 0.91 | 0.92 | 0.91 | 0.84 | 1.00 | 1.00 | 1.00 |
| short wide bridge, 8 m along the road x 20 m across | perfect box, long axis only | 0.00 | 0.00 | - | 0.00 | 0.00 | - | 0.00 | - |
| short wide bridge | perfect box, both axes tried | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| grid town | perfect, nearest ranking | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Against the earlier prototype, every cell is equal except two TOPO cells: the 23 m box over the twins (TOPO 0.45 / T-rec
0.29, was 0.43 / 0.27) and the T heads with a 3 m too long box (0.91 / 0.84, was 0.92 / 0.85). TOPO counts samples every
2 m matched within 4 m; the new network keeps deck pieces apart from road pieces when it merges pieces, so samples near a
bridge end sit at slightly different stations, and a few holes match differently. [?] This is the likely cause; it was not
traced hole by hole. The "long axis only" row was produced by replacing `box_axes` in the script (the library always tries
both axes).

What the table settles:

- **Identity.** Every perfect prediction scores 1 on every metric, in every scene (overpass, viaduct and branched deck
  included), because the network is layer-aware and the attach joins the right roads.
- **Under-deck filter.** A short box on a 12 m overpass does not join the road below; the riverside road under the deck end
  is never joined. It also stops a viaduct fragment from taking its cross axis along the road under it.
- **Both axes, always.** The short wide bridge (aspect 2.5) needs its cross axis; no other row changed when both axes were
  tried on every box.
- **Graded, not binary.** A missed bridge with a twin 15 m away keeps Bridge-macro APLS 0.90; a missed bridge with the next
  crossing 400 m away gives 0 for that bridge. A false bridge 60 m from a real one costs part 2 less (0.92 over four
  predicted bridges) than one 150 m from the only real one (0.61 over two). Crossing recall and precision count both as plain
  errors.
- **Not seen by the network metrics** (by design, charged by the axis metrics): duplicates, a false box lying on an existing
  street, a box a few metres short of the banks when `join_m` still reaches them.
- **TOPO is the local, harsher view.** The missed twin keeps APLS credit for long routes, but from origins near its ends the
  detour (190 m here, through the riverside roads) takes all far-bank holes out of reach: per-bridge TOPO recall about 0.01.

### 7.3 Box errors against `join_m` [M] `val_review.py sweeps`

Every bridge of a scene gets the same error; 105 runs, 13 s. Bridge-macro APLS at `join_m` = 4 / 6 / 8 / 10 / 12 m, then
Bridge-TOPO and crossing connectivity recall at 8 m.

| Scene | Error | APLS j4 | j6 | j8 | j10 | j12 | TOPO j8 | X-rec j8 |
|---|---|---|---|---|---|---|---|---|
| one bridge, 40 m | lateral shift 2 m | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 | 0.94 | 1 |
| | lateral shift 4 m | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 0.83 | 1 |
| | lateral shift 6 m | 0 | 0.93 | 0.93 | 0.93 | 0.93 | 0.75 | 1 |
| | lateral shift 8 m | 0 | 0 | 0.90 | 0.90 | 0.90 | 0.70 | 1 |
| | lateral shift 10 m | 0 | 0 | 0 | 0.88 | 0.88 | 0 | 0 |
| | rotation 10° | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.89 | 1 |
| | rotation 15° | 0 | 0.93 | 0.93 | 0.93 | 0.93 | 0.77 | 1 |
| | shortened 4 m at one or both ends | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| | shortened 6 m | 0 | 1 | 1 | 1 | 1 | 1 | 1 |
| | shortened 10 m | 0 | 0 | 0 | 1 | 1 | 0 | 0 |
| | 10 m too long at both ends | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.97 | 1 |
| grid town, 60 m bridges | lateral shift 4 m | 0.96 | 0.96 | 0.96 | 0.96 | 0.96 | 0.92 | 1 |
| | lateral shift 8 m | 0 | 0 | 0.92 | 0.92 | 0.92 | 0.80 | 1 |
| | rotation 10° | 0 | 0.94 | 0.94 | 0.94 | 0.94 | 0.89 | 1 |
| | rotation 15° | 0 | 0 | 0.92 | 0.92 | 0.92 | 0.80 | 1 |
| viaduct, 300 m | lateral shift 4 m | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.96 | 1 |
| | rotation 2° (ends 5.2 m off) | 0 | 0.97 | 0.97 | 0.97 | 0.97 | 0.94 | 1 |
| | rotation 5° (ends 13 m off) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Against the earlier prototype, two rows differ: "10 m too long" (APLS 0.98 and TOPO 0.97, were 1 and 0.98: candidates on
the road under the overlapping axis stay on the road and route out to the axis end and back; that overlap is a real cost of
a too-long box, if a small one), and the viaduct at 2° (TOPO 0.94, was 0.91). Every other cell is equal.

Reading:

- **Length errors cost nothing until an end no longer reaches a road.** The connector replaces the missing deck (shortened)
  or points back to the road (too long), so the route keeps its length. Past `join_m` the end is loose and the bridge scores
  0: that is the definition of "not connected", not a cliff inside the tolerance.
- **Lateral shift and rotation cost a little, smoothly**, through the connectors: route + 2 x offset. Bridge-macro APLS loses
  0.01 per metre on a 40 m bridge, less on longer routes. TOPO loses about three times as much (7.4).
- **Every bridge with the same error moves the score in one step**; on real data the errors differ per bridge, so the area
  score falls gradually (7.5).
- **Long bridges are rotation-sensitive at the ends**: an end moves `ℓ/2 · sin θ`, so a 300 m box tolerates about
  `asin(2 · join_m / ℓ)` = 3.1° at `join_m` = 8 m. The axis metrics charge such a box anyway; whether the network metric
  should forgive it is open (Q2).
- **Choice of `join_m`**: 4 m breaks at a 5 m shift or a 6 m short end, inside the plausible error of a correct box (OSM
  offsets of a few metres plus the uncertain deck ends of OSM bridge ways). 12 m starts to reach roads that pass near the
  bridge head without joining it. 8 m is chosen on the real area (7.5).

### 7.4 Radius, and the TOPO variants [M] `val_review.py radius`, `val_review.py topo`

**APLS candidate radius** (`radius_m`), Bridge-macro APLS, oracle mode:

| Scene | Case | r 50 m | r 100 m | r 200 m |
|---|---|---|---|---|
| twin bridges 15 m apart | one missing | 0.81 | 0.90 | 0.95 |
| two bridges 400 m apart | one missing | 0.67 | 0.67 | 0.67 |
| grid town | middle bridge missing (next 180 m away) | 0.80 | 0.82 | 0.90 |
| grid town | false bridge 60 m from a real one | 0.91 | 0.95 | 0.98 |
| grid town | every box shifted 3 m | 0.95 | 0.97 | 0.98 |
| one bridge | shifted 3 m | 0.94 | 0.96 | 0.98 |
| viaduct | shifted 3 m | 0.98 | 0.98 | 0.99 |
| grid town | time per run (both graphs, every metric, both directions) | 0.26 s | 0.43 s | 1.30 s |

All values equal the earlier prototype's. The radius sets the scale of the detours that matter: a detour of `D` costs about
`2D / L`, and the routes are up to `2 radius + L_b` long. At 200 m a false bridge 60 m from a real one costs only 0.02, and a
missed bridge with the next crossing 180 m away keeps 0.90: 200 m forgives the errors the metric exists to see. At 50 m a 15 m
twin detour already costs 0.19. **100 m** keeps the twin mild (0.90) and the 180 m detour severe. On Hue, 100 m gives a median
of 72 candidates per bridge (max 170); 200 m a median of 189 (max 509) and about twice the run time (7.5).

**TOPO variants** (`topo_radius_m` 50 m, adapted radius), F1 of recall and precision, oracle mode:

| Scene | Case | endpoint | deck | combined |
|---|---|---|---|---|
| one bridge, 40 m | shift 0 m | 1.00 | 1.00 | 1.00 |
| | shift 2 m | 0.94 | 0.98 | 0.96 |
| | shift 3 m | 0.89 | 0.99 | 0.93 |
| | shift 4 m | 0.83 | 0.96 | 0.88 |
| | shift 5 m | **0.77** | **0.00** | 0.45 |
| | shift 8 m | 0.70 | 0.00 | 0.39 |
| grid town, 60 m bridges | shift 4 m | 0.92 | 0.97 | 0.94 |
| | shift 5 m | 0.89 | 0.00 | 0.53 |
| | middle bridge missing | 0.80 | 0.80 | 0.80 |
| | false bridge 60 m from a real one | 0.87 | 0.85 | 0.86 |
| viaduct, 300 m | shift 4 m | 0.96 | 0.96 | 0.96 |
| | shift 5 m | 0.94 | 0.00 | 0.03 |
| twin bridges | one missing | 0.67 | 0.67 | 0.67 |

All values equal the earlier prototype's adapted-radius columns.

- **Deck TOPO falls off a cliff at `tolerance_m`** (4 m): from 0.96-0.97 at a 4 m shift to 0 at 5 m, because its origins on
  the deck no longer find the predicted axis. It measures placement on the deck a second time, and is kept as a diagnostic
  (`BridgeScoring(topo_diagnostics=True)`). Combined TOPO inherits the cliff.
- **A fixed radius** (measured with the earlier prototype, not implemented) fails twice: bridges longer than the radius get no
  holes at all (the grid town's 60 m bridges and the viaduct, with 50 m), and on a short bridge the connector length pushes
  the far bank out of reach (one bridge: 0 at a 5 m shift).
- **Endpoint TOPO with the adapted radius** has no cliff before `join_m`. It loses about 0.05 per metre of lateral shift on a
  40 m bridge (the connectors lengthen the route by twice the shift, against 50 m of reach beyond the far end), less on longer
  bridges. It is the headline Bridge-TOPO.

**On Hue** (`TOPO_VARIANTS=1 val_hue.py`, per-way boxes shifted 2 m): see the last paragraph of 7.5.

### 7.5 Real area: Hue [M] `hue_check.py`, `hue_stats.py`, `val_hue.py`, `analyse_hue.py`, `mono.py`

**Data.** One Overpass extract of `highway=*` ways, 2.0 x 2.0 km over the Perfume River in Hue, Vietnam (bbox 16.452,
107.572, 16.470, 107.591; 628,476 bytes; OSM base 2026-11-26T06:52:51Z), read with node ids by `scripts/score_bridges.py`'s
reader and projected to UTM 48N. 1,003 ways, 99.9 km of road in the area, 35 bridge ways (`bridge=yes`: 22 footways,
8 secondary, 3 residential, 1 primary, 1 tertiary). The extract stays in the scratch folder; it is not in the repository.

| Statistic | Value |
|---|---|
| bridge components (decks) | 28: 18 with two ends, 3 with three, 1 with six, 3 with one, 3 with none (unconnected footbridges or cut by the edge) |
| crossings | 22 with two ends or more: 21 scored, 1 redundant |
| deck span of the crossings | 6 to 422 m, median 58 m |
| bridge ways crossing another highway way without a shared node | 16 (16 false junctions under planar noding) |
| graph | 63,029 nodes, 10,530 control points, 50,988 samples |
| candidates per bridge, radius 50 / 100 / 200 m | median 29 / 72 / 189, max 74 / 170 / 509 |
| detour if a bridge is removed (its crossing's route without the deck, minus the deck) | median 380 m; 2 of 22 under 100 m (-5 m, a redundant footbridge; 70 m); 1 with no other route in the area |
| nearest wrong road to a crossing end (joining it would shorten a route by more than 20 m; roads under that deck excluded) | within 4 / 6 / 8 / 10 / 12 m of 8 / 14 / 16 / 25 / 35% of the 51 ends |
| reference against itself | 1.00 on every metric |
| one run (attach, both graphs, every metric, both directions) | about 5 s alone; 12 s median with 16 runs in parallel (radius 200 m: 25 s) |

Against the earlier prototype: one more deck component with no end (28 against 27; loose either way; [?] probably a deck
fragment that the earlier cleaning merged into a road piece, since the new merge never joins a deck piece to a road piece),
slightly more candidates per bridge (median 29 / 72 / 189 against 27 / 70 / 188), and a different detour summary (the
earlier one took the largest detour over all end pairs of a deck, this one the crossing's: median 380 against 637 m). The
scored and redundant crossings are the same (21 and 1).

**The box ceiling** (perfect boxes made from the reference ways, `join_m` 8 m):

| Boxes | Attach | APLS | part 1 | part 2 | TOPO | X-rec | X-prec | Predicted bridges |
|---|---|---|---|---|---|---|---|---|
| one per bridge way | nearest, oriented or prior | 0.95 | 0.91 | 0.99 | 0.96 | 0.95 | 1.00 | 21 scored, 7 loose |
| one per structure (parallel ways merged, as research.md 3.3 labels them) | nearest or oriented | 0.89 | 0.81 | 0.98 | 0.83 | 0.68 | 0.94 | 16 scored, 4 loose |
| one per structure | prior | 0.89 | 0.81 | 0.99 | 0.87 | 0.77 | 1.00 | 16 scored, 3 loose |
| one per structure, shifted 2 m | oriented | 0.89 | 0.80 | 0.99 | 0.87 | 0.68 | 1.00 | 15 scored, 1 redundant, 4 loose |

Equal to the earlier prototype within 0.01 (TOPO for per-way boxes 0.96, was 0.95; part 1 of the prior and of the
shifted structure boxes 0.01 lower), except the class split of per-way boxes (21 scored, was 20 scored and 1 redundant). Even per-way boxes cannot draw the branched footway decks (sidewalks with ramps, up to six
ends) or the chord of a curved way: **0.95 is the ceiling here**, and it falls to 0.89 when boxes cover whole structures,
because the attach restores one of the parallel ways. Scores of a detector should be read against this ceiling
(`score_bridges.py --ceiling`).

**Controlled perturbations** of the per-way boxes (3 seeds where random; mean, with the range for Bridge-macro APLS):

| Dropped bridges | APLS | part 1 | part 2 | TOPO | X-rec | X-prec |
|---|---|---|---|---|---|---|
| 0% | 0.95 | 0.91 | 0.99 | 0.96 | 0.95 | 1.00 |
| 10% | 0.92 (0.89-0.95) | 0.85 | 0.99 | 0.92 | 0.88 | 1.00 |
| 25% | 0.84 (0.79-0.88) | 0.74 | 0.99 | 0.82 | 0.68 | 0.96 |
| 50% | 0.74 (0.64-0.80) | 0.60 | 0.99 | 0.70 | 0.52 | 1.00 |
| 75% | 0.59 (0.56-0.61) | 0.42 | 0.98 | 0.52 | 0.32 | 1.00 |
| 100% | 0.00 | 0.10 | - | 0.00 | 0.05 | - |

| Area shift d (m), random direction | APLS j4 | j6 | j8 | j10 | j12 | TOPO j8 | X-rec j8 | X-prec j8 | nearest j8 | prior j8 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 0.96 | 0.95 | 1.00 | 0.95 | 0.95 |
| 1 | 0.93 | 0.93 | 0.93 | 0.93 | 0.93 | 0.93 | 0.89 | 0.94 | 0.93 | 0.94 |
| 2 | 0.93 | 0.93 | 0.93 | 0.93 | 0.93 | 0.93 | 0.92 | 0.97 | 0.93 | 0.93 |
| 3 | 0.93 | 0.93 | 0.93 | 0.93 | 0.93 | 0.92 | 0.89 | 0.94 | 0.93 | 0.92 |
| 4 | 0.75 | 0.92 | 0.92 | 0.92 | 0.92 | 0.88 | 0.85 | 0.92 | 0.91 | 0.91 |
| 6 | 0.33 | 0.66 | 0.85 | 0.85 | 0.85 | 0.78 | 0.68 | 0.79 | 0.84 | 0.82 |
| 8 | 0.34 | 0.38 | 0.63 | 0.78 | 0.78 | 0.51 | 0.32 | 0.68 | 0.60 | 0.54 |

| Boxes shortened at both ends (m) | APLS j4 | j6 | j8 | j10 | j12 | X-rec j8 | nearest j8 | prior j8 |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.94 | 0.94 | 0.94 | 0.94 | 0.94 | 0.95 | 0.94 | 0.95 |
| 4 | 0.66 | 0.95 | 0.95 | 0.95 | 0.95 | 0.86 | 0.94 | 0.95 |
| 6 | 0 | 0.67 | 0.94 | 0.92 | 0.92 | 0.77 | 0.93 | 0.94 |
| 8 | 0 | 0 | 0.55 | 0.87 | 0.87 | 0.18 | 0.44 | 0.50 |
| 10 | 0 | 0 | 0 | 0.34 | 0.76 | 0.05 | 0 | 0 |

| Rotation ±a° per box | APLS | TOPO | X-rec | nearest | prior |
|---|---|---|---|---|---|
| 2 | 0.93 | 0.93 | 0.82 | 0.93 | 0.93 |
| 5 | 0.90 | 0.84 | 0.68 | 0.88 | 0.91 |
| 10 | 0.79 | 0.69 | 0.50 | 0.80 | 0.77 |

| False shortcuts added (20-80 m long, saving at least 100 m, away from real bridges) | APLS | part 2 | X-prec | TOPO precision | APLS prior | X-prec prior |
|---|---|---|---|---|---|---|
| 1 | 0.94 | 0.96 | 0.95 | 0.95 | 0.95 | 1.00 |
| 3 | 0.92 | 0.93 | 0.90 | 0.90 | 0.95 | 1.00 |
| 5 | 0.90 | 0.88 | 0.84 | 0.84 | 0.95 | 1.00 |
| 10 | 0.84 | 0.78 | 0.71 | 0.72 | 0.95 | 1.00 |

Radius 200 m instead of 100 m (seed 0): perfect 0.96, half the bridges dropped 0.82 (0.74 at 100 m), three false shortcuts
0.93 (0.92).

**Crossing connectivity precision by `join_m` under area shift:**

| d (m) | j4 | j6 | j8 | j10 | j12 |
|---|---|---|---|---|---|
| 2 | 0.97 | 0.97 | 0.97 | 0.97 | 0.97 |
| 4 | 0.86 | 0.92 | 0.92 | 0.92 | 0.92 |
| 6 | 0.47 | 0.65 | 0.79 | 0.79 | 0.79 |
| 8 | 0.28 | 0.56 | 0.68 | 0.75 | 0.75 |

**Excess route of the reference crossings** (route in `G_hyp` minus the deck), `join_m` 8 m:

| Boxes | <= 5 m | 5-10 | 10-20 | 20-50 | 50-100 | > 100 m or none |
|---|---|---|---|---|---|---|
| correct but imperfect (shift 1-4 m, rotation 2-5°, short 2-6 m), 462 crossings | 281 | 103 | 7 | 12 | 36 | 23 |
| all bridges dropped (the detours), 66 | 3 | 0 | 0 | 0 | 3 | 60 |

**Against the earlier prototype.** Its main columns used the nearest ranking; here they use the oriented default, and both
rankings are re-run. Like for like (same ranking, `join_m` 8 m), every Bridge-macro APLS value is within 0.01 of the earlier
one (prior within 0.02) under drop, shift, cut and rotation. Columns that changed ranking differ more, as expected: shortened
8 m at `join_m` 10-12 m 0.87 (oriented) against 0.79 (nearest); crossing precision at a 4 m shift 0.92 against 0.85;
correct-but-imperfect crossings with an excess of at most 10 m 384 of 462 against 367. The false-shortcut rows are 0.01-0.03
higher; they are not the same boxes (drawn by the same seeds from control points that moved slightly) and use the oriented
ranking. Every conclusion below holds on these numbers.

What the real area settles:

- **Monotone under controlled errors, nearly.** Every family above was checked per seed for a rise under a stronger error
  (more dropped bridges for part 1 and recall, more false shortcuts for part 2 and precision, larger shift, cut or rotation
  for Bridge-macro APLS): with the oriented ranking 5 rises in 19 series, all small (+0.002 to +0.014) and all at 1-4 m shifts
  or a 4-6 m cut, where a shifted end joins a better aligned road; with the nearest ranking 1 rise (+0.003). Removing a false
  shortcut may legitimately raise the score, so only the expected direction of each controlled error was tested.
- **No cliff inside the plausible offset range.** Up to a 3 m area shift Bridge-macro APLS stays at 0.93 for every
  `join_m` >= 4 m, against 0.95 unshifted; endpoint TOPO at 0.92-0.93. At 4 m, `join_m` 4 m breaks (0.75).
- **`join_m` = 8 m**: the smallest value that holds through 6 m errors (shift: 0.85; shortened 6 m at both ends: 0.94). 10
  and 12 m forgive larger errors (shift 8 m: 0.78 against 0.63) without a measurable loss of precision here, but a box whose
  end is more than 8 m from its road is far off, and wrong roads become frequent beyond 8 m (16% of ends within 8 m, 25%
  within 10 m). [?] E2 measures the real OSM-to-imagery offset at bridges.
- **`slack_m` = 20 m** lies in the valley of the excess distribution: correct but imperfect boxes leave 0-10 m (384 of 462),
  and the detours of missing bridges are 70 m or more except one redundant footbridge. A ratio (research.md's
  `(1 + 0.25) · L_b`) cannot do this: the connector excess is about twice the lateral offset whatever the deck length, so a
  10 m bridge offset by 2 m already has a ratio of 1.4.
- **Oriented attach** matches nearest or beats it slightly (shift 4-8 m: +0.01 to +0.03; shortened 8 m: 0.55 against 0.44;
  rotation 5°: 0.90 against 0.88; rotation 10°: 0.79 against 0.80), so it is the default. **Prior** equals nearest on real
  boxes and **hides every false shortcut** (X-prec 1.00 with ten of them): it is reported beside, never instead of, the main
  score.
- **Bridge-macro APLS and endpoint Bridge-TOPO move together**: Pearson r = 0.984 over the 279 runs (largest difference
  0.17); TOPO is the harsher of the two under rotation and shift. Crossing connectivity recall is the most sensitive
  (r = 0.91 with APLS): it is binary per bridge.

**Deck and combined TOPO on Hue** (`TOPO_VARIANTS=1 val_hue.py`: per-way boxes shifted 2 m, seed 0,
`topo_diagnostics=True`): Bridge-macro APLS 0.94, endpoint TOPO 0.95, deck TOPO 0.85 (recall 0.83, precision 0.87),
combined 0.85 (the earlier prototype: 0.93, 0.93, 0.85, 0.85). The run took 580 s, against about 5 s without the
diagnostics: a deck origin on a 400 m deck in dense streets has thousands of holes and marbles to match. Deck TOPO is
therefore also impractical at area scale: a diagnostic to run on request, on short bridges.

### 7.6 End-to-end [M] `val_e2e.py`

Hue, the whole area, perfect per-way boxes attached to simulated predicted roads (no road model output of Hue exists):

| Predicted roads | roads alone: part 1 | TOPO recall | X-rec | with bridges: part 1 | TOPO recall | X-rec | change: part 1 | TOPO recall | X-rec | Bridge-macro APLS | X-prec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reference roads cut 5 m beyond every bridge end, no decks | 0.09 | 0.07 | 0.00 | 0.72 | 0.66 | 0.86 | +0.63 | +0.59 | +0.86 | 0.83 | 0.94 |
| every road drawn in 2-D and noded at every crossing, decks included (what a segmentation model produces) | 0.98 | 1.00 | 1.00 | 0.98 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00 | 0.98 | 1.00 |

Box ends joined at both ends: 29 of 35 on the cut roads, 32 of 35 on the 2-D roads. One run takes 8-10 s.

- **What the bridges add.** On roads broken at every bridge, perfect boxes restore 86% of the crossings and raise part 1 by
  +0.63: that is the end-to-end change as specified. It stays below the oracle (part 1 0.91) because 6 boxes join at one end
  only; [?] probably where the 5 m cuts around the ends of neighbouring bridge ways (branched decks, sidewalks) leave a road
  end beyond `join_m`, not traced box by box.
- **A 2-D road map already draws the decks**: its crossings are restored without any bridge model (recall 1.00), and the
  false junctions at the 16 overpasses cost only 0.02 of part 1, because few crossing pairs route through an overpass
  junction. Adding bridges then changes nothing. The end-to-end change answers "what does the bridge model add to this road
  map", not "is this road map layer-correct"; the latter needs a layer-aware road scorer, which is outside this module.
- The earlier draft of this page reported whole-window road scores (line F1, all-pairs APLS and TOPO on 40 m corridors) for
  the same simulated roads; that general road scoring is out of scope here (3.10) and was not re-run.

### 7.7 Empty cases and aggregation [M] `val_review.py empty`, `val_review.py attach`

| Area | Case | APLS | part 1 | part 2 | TOPO | X-rec | X-prec | Predicted bridges |
|---|---|---|---|---|---|---|---|---|
| river, no bridge | reference empty, prediction empty | - | - | - | - | - | - | none |
| river, no bridge | reference empty, false bridge over the river | - | - | 0.00 | - | - | 0.00 | 1 scored |
| river, no bridge | reference empty, false box on a street | - | - | - | - | - | - | 1 loose |
| river, no bridge | reference empty, 1.5 m box on a street | - | - | - | - | - | - | 1 loose |
| one bridge | reference bridge, prediction empty | 0.00 | 0.00 | - | 0.00 | 0.00 | - | none |

**Pooled per bridge over a split** made of the "one bridge, found" area and the "river, false bridge" area: part 1 1.00,
part 2 0.50, Bridge-macro APLS 0.67, crossing connectivity precision 0.50. The false bridge of the empty area counts;
averaging areas instead would have dropped it (that area's APLS is undefined).

A box lying alone on a street is loose: the street crosses the box's core, so the under-deck filter refuses it, and the ends
find nothing else. It changes no route and is counted; the object metric charges it.

**Deck protection**: a 0.97 m bridge forming a 1.92 m bubble with a 0.95 m ford is kept (`decks_kept` 1, one bridge). A 1 m
bridge is "collapsed" (its ends are less than `min_crossing_m` = 2 m apart) in both maps and not scored (APLS undefined); a
3 m bridge is a normal crossing and scores 1.00 with a perfect box.

**Attach variants on the synthetic cases** (Bridge-macro APLS / crossing recall / crossing precision):

| Scene | Case | nearest | oriented | prior (reference bridge ends) |
|---|---|---|---|---|
| grid town | perfect | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| grid town | shift 5 m | 0.95 / 1.00 / 1.00 | 0.95 / 1.00 / 1.00 | 0.95 / 1.00 / 1.00 |
| grid town | false bridge 60 m from a real one | 0.95 / 1.00 / 0.75 | 0.95 / 1.00 / 0.75 | **1.00 / 1.00 / 1.00** |
| riverside road under the deck | perfect; shift 4 m | 1.00; 0.95 | 1.00; 0.95 | 1.00; 0.95 |
| T junctions | box 3 m too long | 0.91 / 1.00 / 1.00 | 0.91 / 1.00 / 1.00 | 0.91 / 1.00 / 1.00 |
| dual carriageway | one structure box | 0.83 / 0.50 / 1.00 | 0.83 / 0.50 / 1.00 | 0.83 / 0.50 / 1.00 |
| overpass, deck 12 m | box 3 m short | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |
| viaduct | 3 fragments, gaps 6 m | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 |

All equal to the earlier prototype. "Oriented" never differs from "nearest" here. The prior hides the false bridge (it can
only join the real bridge ends), which is why it is reported beside, never instead of, the main score.

---

## 8. Implementation

The network modules need the `eval` extra (scipy, shapely; pyproj for the script) and are not imported by `bd_hot` itself, so
the inference path stays free of them: import them explicitly. Public names: `Way` (`bd_hot.road_graph`), `BridgeScoring`,
`BridgeTally`, `score_area`, `summarise` (`bd_hot.evaluate_network`), `box_axes` (`bd_hot.attach`).

### 8.1 Modules

| Module | Functions | Content |
|---|---|---|
| `road_graph.py` | `Way`, `lines_from_ways`, `layer_network`, `build_graph`, `RoadGraph`, `path_lengths`, `place`, `find_bridges`, `Bridge`, `near_ends`, `via_deck` | layer-aware network (3.2: clipping per line, splitting at shared keys, cleaning with protected decks), the graph with control points and samples, Dijkstra rows in batches of 32 sources (`scipy.sparse.csgraph.dijkstra` with a distance limit), placing points on the nearest edge with edge splitting, bridges and their classes (3.3) |
| `attach.py` | `box_axes`, `attach`, `Axis`, `Attachment` | both axes, under-deck filter, nearest / oriented ranking, prior targets, connectors (3.4, 3.5) |
| `apls.py` | `crossing_pairs`, `bridge_apls` | candidates, crossing pairs with ties, credit (3.6, 3.7) |
| `topo.py` | `matched`, `bridge_topo` | holes and marbles, endpoint / deck / combined origins, maximum one-to-one matching (3.8) |
| `crossing.py` | `crossing_connectivity` | restored crossings with distinct ends and slack (3.9) |
| `evaluate_network.py` | `BridgeScoring`, `build_map`, `score_area`, `BridgeTally`, `summarise`, `BridgeRow`, `AreaScore` | settings with validation (section 4), oracle / prior / end-to-end modes, per-bridge rows, pooling over areas, the empty-case policy (3.12) |

```python
from bd_hot.evaluate_network import BridgeScoring, BridgeTally
from bd_hot.road_graph import Way

tally = BridgeTally(BridgeScoring())            # BridgeTally(prior=True) for the prior variant
tally.add(reference_ways, boxes, area, name="aoi 1")             # oracle mode
# tally.add(reference_ways, boxes, area, roads=predicted_ways)   # end-to-end mode (one mode per tally)
summary = tally.summary()                        # pooled metrics, class counts, settings; end_to_end block if roads
rows = tally.rows()                              # one dict per bridge of either map
```

A reference `Way` carries `coords` (metres), `nodes` (OSM node ids, one per vertex, or None) and `bridge`. Boxes are shapely
polygons or 4 x 2 corner arrays.

### 8.2 `scripts/score_bridges.py`

```sh
python scripts/score_bridges.py --reference roads.json --predictions bridges.geojson --aoi aoi.geojson \
    [--roads predicted_roads.geojson] [--confidence 0.25] [--prior] [--ceiling] [--rows] [--out scores.json]
```

| Input | Format |
|---|---|
| `--reference` | Overpass JSON (`way["highway"](bbox); out geom;`, which carries node ids and geometry), or GeoJSON LineStrings (EPSG:4326) with properties `nodes` (one node id per vertex, optional), `highway`, `bridge` (the OSM value; a bridge when it is one of yes, viaduct, cantilever, covered, movable, trestle, boardwalk, aqueduct, low_water_crossing, suspension). `highway` values proposed, construction, abandoned, razed, platform, elevator, bus_stop and corridor are skipped |
| `--predictions` | the pack's output for the whole AOI: GeoJSON Polygons (box corners) with `confidence`, **already merged across windows** (research.md section 8) |
| `--aoi` | GeoJSON Polygon(s) (EPSG:4326); each polygon is one area, bridges are pooled over all; everything is projected to the UTM zone of the first polygon's centre |
| `--roads` | optional predicted roads (GeoJSON LineStrings, their own topology): end-to-end mode |
| `--prior` | also the oracle prior variant (3.5) |
| `--ceiling` | also perfect boxes made from the reference bridge ways (chord, 4 m wide for footway-like classes, 10 m otherwise; the width only feeds the under-deck filter) |

Output: JSON with the CRS and one summary per run (`main`, `prior`, `ceiling`), with the per-bridge rows on `--rows`.

### 8.3 Tests (offline, tiny generated fixtures)

43 tests in `tests/test_graph.py`, `tests/test_metrics.py`, `tests/test_evaluate.py`, `tests/test_cli.py`: identity on nine
scenes and on a branched deck; overpass routing by the ramps; node ids against coordinates; clipping; cleaning and deck
protection; bridge classes; placing with edge splitting and ties; maximum matching; missing bridge (no alternative, far,
twin); overpass box not joining the road below; joined at one end; false shortcut and the prior hiding it; false box on a
street; collapsed attachment; both axes; fragments; lateral shift and `join_m`; deck TOPO cliff; too-long box; determinism;
settings checks; empty cases; pooling per bridge; end-to-end change; prior only in oracle mode; limits raising errors
naming the area; JSON rows; and a regression test of the script on the committed fixture `tests/data/two_bridges_*`
(3 KB, synthetic, EPSG:4326, with node ids).

```sh
PYTHONPATH=src python -m pytest -q        # 43 passed
python -m ruff check src tests scripts    # clean
python -m ruff format src tests scripts   # clean
```

---

## 9. Known limitations

- **The box ceiling.** An oriented box is a straight segment with two ends. Curved bridges, branched decks (ramps, stairs)
  and sidewalks drawn as separate bridge ways cannot be drawn exactly: in Hue, perfect boxes made from the reference ways score
  below 1 (7.5). `--ceiling` reports that ceiling next to every score.
- **Structure boxes over parallel ways** restore one way (7.2, 7.5). A "lanes" attach is open (Q1).
- **Undirected graph.** One-way streets and turn restrictions are ignored (Biagioni and Eriksson's TOPO followed them [V]);
  a U-turn at a bridge head is free.
- **OSM as reference.** Footbridges mapped without connections, culverts mapped as bridges, and bridges cut by the edge of
  the area are not scored (loose); they are counted. The OSM-to-imagery offset at bridges (elevated decks are displaced in
  off-nadir imagery) is not measured (E2).
- **Long bridges and rotation.** The ends of a long box move `ℓ/2 · sin θ`; a 300 m box tolerates about 3° at `join_m` 8 m.
- **Detours outside the area** are not seen. A detour longer than the route already gives credit 0, so this matters only for
  bridges within about one route length of the edge.
- **2-D placing.** A point is placed on the nearest edge whatever its layer; ties go to the same kind of edge, but a point
  0.1 m from a deck and 0.2 m from its own road still goes on the deck. Exact in oracle mode; in end-to-end mode an inherent
  limit of 2-D maps, as in SpaceNet's APLS.
- **End-to-end mode** was tested only with simulated predicted roads (7.6), and its change is measured on the reference side
  only.
- **One real area.** Hue, Vietnam, 4 km², one date of OSM. The numbers of 7.5 describe a dense river town, not rural
  crossings.
- **APLS and TOPO overlap** in oracle mode (both measure the detour across the bridge); TOPO is the harsher, local view.

---

## 10. Open questions

| # | Question | Settled by |
|---|---|---|
| Q1 | "Lanes" attach for a box over several parallel ways (one deck line per pair of approaches at matching lateral offsets), against "nearest" | E7 on Hue-like areas with structure boxes; depends on D5 (per-way or per-structure labels) |
| Q2 | `join_m` growing with box length for long bridges (`join_m + ℓ/2 · sin θ_tol`) | E2 (angle errors of real boxes), E3/E4 predictions |
| Q3 | OSM-to-imagery offset at bridges (deck displacement), which bounds `join_m` and `snap_m` for real boxes | E2 |
| Q4 | End-to-end: whether to replace a predicted road inside each attached box by its axis and drop junctions inside the box core | E7 with real road model output on bridge windows |
| Q5 | Real road-model gaps at bridges (how far predicted road lines stop from a deck) | road model output on Hue-like tiles |
| Q6 | `min_crossing_m` (2 m) against the share of very short bridges; research.md 0.3 reports that a third of Dar es Salaam bridge ways are under 10 m [not verified here; Hue has no crossing under 6 m] | E1 |
| Q7 | Separate scores for foot and road bridges (22 of Hue's 35 bridge ways are footways) | D6 |
| Q8 | The likely cause of the two TOPO cells that differ from the earlier prototype (7.2) | a hole-by-hole comparison, only if the cells matter |

---

## 11. Sources

Local documents read: `docs/research.md` (sections 0, 3, 10, 11, 13).

Primary literature (read in the earlier review of this page, 2026-11-26, through a fetch with the locations below; facts
tagged [V] come from these):

- Van Etten et al., SpaceNet: A Remote Sensing Dataset and Challenge Series, https://arxiv.org/abs/1807.01232 (APLS §4.2,
  eq. 3; 4 m buffer §4.2.2; 50 m midpoints §4.2.1; labelling rules, appendix B).
- CosmiQ `apls`, https://github.com/CosmiQ/apls: `apls/apls.py` (`single_path_metric` 1887-1917, `make_graphs` 1312-1320,
  `min_path_length` 1921 and CLI 3603, harmonic mean 2218-2224), `topo_metric.py:268`, `road_speed.py` (bridge flags read,
  multiplier 1, lines 208-252, 313-317), `graphTools.py:143-195` (nodes only at shared vertices).
- Van Etten, City-scale Road Extraction from Satellite Imagery v2 (CRESI, SpaceNet 5), https://arxiv.org/abs/1908.09715
  (§5.1 APLS_length and APLS_time; "overpasses and onramps remain difficult").
- Biagioni and Eriksson, Inferring road maps from GPS traces: survey and comparative evaluation, TRR 2291 (2012),
  https://www.cs.uic.edu/~jakob/papers/biagioni-trb12.pdf (holes and marbles, pp. 10-12).
- He et al., Sat2Graph, https://arxiv.org/abs/2007.09547 and https://github.com/songtaohe/Sat2Graph (`metrics/topo/README.md`,
  `metrics/apls/main.go`): stacked roads, crossing-point precision / recall.
- Xu et al., RNGDet, https://arxiv.org/abs/2202.07824 (§IV.D); RNGDet++, https://arxiv.org/abs/2209.10150.
- Wei et al., LineGraph2Road, https://arxiv.org/abs/2602.23290 (overpass head §3.2, §3.6; crossing boxes at IoU 0.25, §4.7).
- Hetang et al., SAM-Road, https://arxiv.org/abs/2403.16051 (§5: overpasses not handled specifically).
- OSM wiki, Key:bridge, https://wiki.openstreetmap.org/wiki/Key:bridge (via research.md 3.1).
- Hopcroft and Karp (1973), the maximum bipartite matching behind `scipy.sparse.csgraph.maximum_bipartite_matching`.

Not verified: how the SpaceNet 5 leaderboard combined APLS_length and APLS_time; numeric radius and hole spacing in Biagioni
2012; RoadRunner's TOPO definition, which Sat2Graph follows.

Data: one Overpass extract, `way["highway"](16.452,107.572,16.470,107.591); out geom;` (Hue, Vietnam), 628,476 bytes, OSM
base 2026-11-26T06:52:51Z, kept in the scratch folder `apls_topo/osm_download/`, not in this repository.
© OpenStreetMap contributors, ODbL.
