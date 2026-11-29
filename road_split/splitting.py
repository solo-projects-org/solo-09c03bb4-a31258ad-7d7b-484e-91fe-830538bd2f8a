"""Split old road rows into non-overlapping new segments, exactly, in 1-D.

An old road row is a straight directed stretch of a layer.  Rows belong to the
same physical line when they share the layer and lie on the same infinite line,
whether they run the same way or opposite ways.  The physical road is the union
of all their extents.  Project every endpoint onto that line's canonical axis;
between consecutive break-points the set of covering old rows is constant, and
each such stretch becomes one new segment.  Opposite-direction rows cover the
same physical stretch, so they share one new segment rather than duplicating it.

Every new segment points along the line's canonical direction.  That keeps the
new table independent of upload order, and mapping ratios only needs an exact
linear transform.  Computation is integer-only: no metre-by-metre expansion,
so kilometre-long segments with many overlaps are cheap and exact.

The sweep updates the covering set by the rows that actually start or end at
each break, so it never re-scans a group's old rows per stretch.  What it
stores per stretch is a shared coverage chain (see ``models.Coverage``) rather
than a fresh copy of the list, so a dense stack of nested rows costs storage
proportional to its break-points plus the rows added or removed there, not to
the number of stretches times the number of covering rows.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .geometry import Direction, Point
from .models import EMPTY_COVERAGE, Coverage, NewSegment


@dataclass(frozen=True)
class ProjectedRow:
    """One old row projected onto its line's canonical axis."""

    road: Road
    first: int  # axis step of the row's start
    last: int  # axis step of the row's end

    @property
    def forward(self) -> bool:
        return self.first < self.last

    @property
    def low(self) -> int:
        return min(self.first, self.last)

    @property
    def high(self) -> int:
        return max(self.first, self.last)


@dataclass
class LineGroup:
    """Old rows of one layer on one infinite line."""

    group_id: int
    layer: str
    direction: Direction  # primitive canonical direction
    origin: Point
    rows: list[ProjectedRow]

    @property
    def norm(self) -> int:
        return self.direction.squared_norm()

    def axis_step(self, point: Point) -> int:
        """Integer k with point == origin + k * direction."""
        dx = point.x - self.origin.x
        dy = point.y - self.origin.y
        numerator = dx * self.direction.x + dy * self.direction.y
        if numerator % self.norm:
            raise ValueError("point is not on this integer line")
        return numerator // self.norm

    def point_at(self, step: int) -> Point:
        return Point(
            self.origin.x + step * self.direction.x,
            self.origin.y + step * self.direction.y,
        )


def _line_key(road: Road) -> tuple[str, tuple[int, int], int]:
    direction = Direction.from_points(road.start, road.end)
    assert direction is not None
    canonical = direction.canonical()
    # Offset in doubled-area units: cross(direction, point) is constant along
    # the line, and the canonical direction makes the key undirected.
    offset = canonical.x * road.start.y - canonical.y * road.start.x
    return (road.layer, canonical.key(), offset)


def group_by_line(roads: list[Road]) -> list[LineGroup]:
    buckets: dict[tuple, list[Road]] = defaultdict(list)
    for road in roads:
        buckets[_line_key(road)].append(road)
    groups: list[LineGroup] = []
    ordered = sorted(buckets.items(), key=lambda item: min(r.row for r in item[1]))
    for group_id, ((layer, direction_key, _offset), members) in enumerate(ordered, start=1):
        members.sort(key=lambda r: r.row)
        direction = Direction(*direction_key)
        origin = members[0].start
        group = LineGroup(group_id=group_id, layer=layer, direction=direction, origin=origin, rows=[])
        for road in members:
            group.rows.append(
                ProjectedRow(
                    road=road,
                    first=group.axis_step(road.start),
                    last=group.axis_step(road.end),
                )
            )
        groups.append(group)
    return groups


@dataclass(frozen=True)
class Stretch:
    """One maximal stretch of constant coverage within a line group."""

    low: int
    high: int
    coverage: Coverage


def _sweep(group: LineGroup) -> list[Stretch]:
    """Cut the group into constant-coverage stretches with a sweep.

    Every old-row endpoint is a break-point, so between two consecutive
    break-points no row begins or ends.  Sweeping and maintaining the set of
    rows that have started but not ended yields the exact covering set for each
    stretch in ``O(n log n)`` time for the whole group, rather than scanning all
    rows per stretch.  The covering set is updated only by the rows added or
    removed at that break, and is shared structurally between stretches.
    """
    starts: dict[int, list[ProjectedRow]] = defaultdict(list)
    ends: dict[int, list[ProjectedRow]] = defaultdict(list)
    breaks: set[int] = set()
    for row in group.rows:
        starts[row.low].append(row)
        ends[row.high].append(row)
        breaks.add(row.low)
        breaks.add(row.high)

    coverage = EMPTY_COVERAGE
    ordered = sorted(breaks)
    stretches: list[Stretch] = []
    for left, right in zip(ordered, ordered[1:]):
        if left == right:
            continue
        starting = starts.get(left, ())
        ending = ends.get(left, ())
        if starting or ending:
            coverage = coverage.changed(
                removed=tuple((row.road.row, row.forward) for row in ending),
                added=tuple((row.road, row.forward) for row in starting),
            )
        if coverage:
            stretches.append(Stretch(left, right, coverage))
    return stretches


def _direction_between(start: Point, end: Point) -> Direction:
    direction = Direction.from_points(start, end)
    assert direction is not None
    return direction


def split_groups(groups: list[LineGroup]) -> list[NewSegment]:
    """Cut every line group at all its old-row endpoints."""
    segments: list[NewSegment] = []
    number = 1
    for group in groups:
        for stretch in _sweep(group):
            start = group.point_at(stretch.low)
            end = group.point_at(stretch.high)
            segments.append(
                NewSegment(
                    segment_id=f"N{number:05d}",
                    layer=group.layer,
                    start=start,
                    end=end,
                    direction=_direction_between(start, end),
                    axis_start=stretch.low,
                    axis_end=stretch.high,
                    group_id=group.group_id,
                    coverage=stretch.coverage,
                )
            )
            number += 1
    return segments


def split_roads(roads: list[Road]) -> list[NewSegment]:
    """Split all old rows into the new-segment table (convenience wrapper)."""
    return split_groups(group_by_line(roads))


__all__ = [
    "LineGroup",
    "ProjectedRow",
    "Stretch",
    "group_by_line",
    "split_groups",
    "split_roads",
]
