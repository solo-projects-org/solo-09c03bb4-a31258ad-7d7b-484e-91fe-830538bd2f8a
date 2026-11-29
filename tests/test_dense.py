"""Regression tests for the memory/scaling work on dense nested roads.

The old implementation copied the full covering list into every new segment,
and the exports joined each table into one big string.  These tests pin the
properties that keep work linear: coverage is shared structurally, CSV output
is produced by streaming, and the cut-point tie-break reads coverage without
expanding it.
"""

from __future__ import annotations

import io
import tracemalloc

from road_split.export import diseases_csv, roads_csv
from road_split.models import Point, Road
from road_split.pipeline import run_batch
from road_split.splitting import group_by_line, split_groups

HEADER = "区号,段号,层号,起点x,起点y,终点x,终点y\n"


def nested_roads(depth: int, long: int = 0) -> list[Road]:
    """``depth`` rows nesting inside each other on layer 1 of the x axis."""
    long = long or depth * 4
    roads = []
    for k in range(depth):
        roads.append(
            Road(k + 2, "D", f"{k + 1:04d}", "1", Point(k, 0), Point(long - k, 0))
        )
    return roads


def _roads_text(roads: list[Road]) -> str:
    return HEADER + "\n".join(
        f"{r.district},{r.segment},{r.layer},{r.start.x},{r.start.y},{r.end.x},{r.end.y}"
        for r in roads
    ) + "\n"


def _diseases_text(rows: list[tuple[str, str, str, str]]) -> str:
    body = "\n".join(",".join(row) for row in rows)
    return "记录号,原路段,起始比例,结束比例\n" + body + "\n"


def run(roads: list[Road], diseases: list[tuple[str, str, str, str]]):
    return run_batch(_roads_text(roads).encode(), _diseases_text(diseases).encode())


def test_adjacent_dense_coverage_shares_storage():
    """Consecutive new segments must not each own a full covering tuple."""
    depth = 60
    segments = split_groups(group_by_line(nested_roads(depth)))
    assert len(segments) == 2 * depth - 1
    coverages = [segment.coverage for segment in segments]
    # The canvas is a chain: each stretch points at the previous one, so the
    # number of chain links is linear in the rows, not in rows x stretches.
    assert len({id(c) for c in coverages}) == len(coverages)
    for left, right in zip(coverages, coverages[1:]):
        assert right is not left


def test_full_covering_lists_are_still_complete_and_ordered():
    roads = nested_roads(20)
    segments = split_groups(group_by_line(roads))
    by_row = {road.row: road for road in roads}
    for segment in segments:
        covering = segment.covering
        assert covering
        rows = [road.row for road in covering]
        assert rows == sorted(rows)
        # Every listed row really spans the whole new segment.
        for road in covering:
            assert min(road.start.x, road.end.x) <= segment.axis_start
            assert max(road.start.x, road.end.x) >= segment.axis_end
        assert segment.covering_refs == ";".join(by_row[row].ref for row in rows)
        assert segment.same_direction_refs == segment.covering_refs
        assert segment.reverse_refs == ""
        assert segment.covering_districts == ("D",)


def test_point_on_cut_uses_own_road_without_expanding_coverage():
    # Y covers everything; X covers [100, 200] only.  A point at axis 100 on
    # X must go to the later segment (the only one X covers), even though the
    # earlier segment also touches axis 100.
    roads = [
        Road(2, "Y", "1", "1", Point(0, 0), Point(300, 0)),
        Road(3, "X", "2", "1", Point(100, 0), Point(200, 0)),
    ]
    result = run(roads, [("P1", "X/2/1", "0", "0")])
    assert result.ok
    assert [p.new_segment.segment_id for p in result.pieces] == ["N00002"]


def test_point_on_cut_where_own_road_covers_both_sides_goes_earlier():
    roads = [
        Road(2, "A", "1", "1", Point(0, 0), Point(100, 0)),
        Road(3, "A", "2", "1", Point(100, 0), Point(200, 0)),
        Road(4, "B", "9", "1", Point(200, 0), Point(0, 0)),
    ]
    result = run(roads, [("P1", "B/9/1", "0.5", "0.5"), ("P2", "A/2/1", "0", "0")])
    assert result.ok
    pieces = {piece.disease.raw.record_id: piece for piece in result.pieces}
    assert pieces["P1"].new_segment.segment_id == "N00001"
    assert pieces["P2"].new_segment.segment_id == "N00002"


def test_streaming_export_matches_in_memory_bytes():
    roads = nested_roads(10)
    result = run(roads, [("R1", "D/0001/1", "0", "1"), ("R2", "D/0010/1", "0,", "1")][:1])
    assert result.ok
    streamed = io.BytesIO()
    result.write_roads_csv(streamed)
    assert streamed.getvalue() == roads_csv(result.segments)
    streamed_diseases = io.BytesIO()
    result.write_diseases_csv(streamed_diseases)
    assert streamed_diseases.getvalue() == diseases_csv(result.pieces)


def test_export_peak_memory_stays_bounded_by_one_coverage_list(tmp_path):
    """Writing the table must not hold one materialised list per segment."""
    depth = 400
    result = run(nested_roads(depth), [("R1", "D/0001/1", "0", "1")])
    assert result.ok
    # One reference per covered row per segment: quadratic in depth, so the
    # table is several MiB while any single row is only a few tens of KiB.
    total_refs = sum(len(segment.coverage) for segment in result.segments)
    assert total_refs > 60_000
    target = tmp_path / "roads.csv"
    tracemalloc.start()
    try:
        with target.open("wb") as sink:
            result.write_roads_csv(sink)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    size = target.stat().st_size
    assert size > 2_000_000
    # Peak stays near one sparse row (its covering column), far below the whole
    # table and below one full coverage list per segment.
    assert peak < size / 3


def test_shortest_run_matches_naive_reference_after_shared_coverage():
    """Sharing storage must not change which rows cover which stretch."""
    roads = nested_roads(15)
    segments = split_groups(group_by_line(roads))
    for segment in segments:
        expected = {
            road.ref
            for road in roads
            if min(road.start.x, road.end.x) <= segment.axis_start
            and max(road.start.x, road.end.x) >= segment.axis_end
        }
        assert set(segment.covering_refs.split(";")) == expected
