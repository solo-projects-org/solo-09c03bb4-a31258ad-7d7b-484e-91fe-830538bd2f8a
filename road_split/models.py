"""Domain objects shared by parsing, splitting, mapping and export."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property

from .geometry import Direction, Point, format_ref


@dataclass(frozen=True)
class Road:
    """One row of the uploaded old road table.

    ``start`` -> ``end`` is the recorded direction; disease ratios are measured
    from ``start`` (0) to ``end`` (1).
    """

    row: int
    district: str
    segment: str
    layer: str
    start: Point
    end: Point

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.district, self.segment, self.layer)

    @cached_property
    def ref(self) -> str:
        # Cached: one long nested line can spell the same reference out in
        # many thousands of exported coverage lists.
        return format_ref(self.key)


class Coverage:
    """The old rows covering one stretch of a line, kept as a shared delta chain.

    A line with many nested old rows can change its covering set only slightly
    from one stretch to the next while every stretch still prints the *full*
    list.  Copying that list into each stretch costs quadratically; this object
    instead stores only what that stretch added and removed relative to the
    previous stretch.  A chain therefore has one node per break-point with a
    handful of entries, so building all stretches stays linear in the old-row
    count.

    Entries are ``(road, forward)`` where ``forward`` says whether the old row
    runs along the line's canonical direction.  Lists are materialised only
    when a preview row, a CSV line or a membership test needs them, and are
    returned in upload row order (the order of the old table).  Nothing is
    cached, so peak memory is one materialised list at a time rather than one
    per new segment.
    """

    __slots__ = ("_fixed", "_base", "_removed", "_size", "_same", "_opposite")

    def __init__(
        self,
        fixed: tuple[tuple[Road, bool], ...] = (),
        base: Coverage | None = None,
        removed: frozenset[int] = frozenset(),
        size: int = 0,
        same: int = 0,
        opposite: int = 0,
    ) -> None:
        self._fixed = fixed
        self._base = base
        self._removed = removed
        self._size = size
        self._same = same
        self._opposite = opposite

    def changed(
        self,
        removed: tuple[tuple[int, bool], ...] = (),
        added: tuple[tuple[Road, bool], ...] = (),
    ) -> Coverage:
        """Coverage of the next stretch: ``self`` minus ``removed`` plus ``added``.

        ``removed`` carries the old-row numbers and their direction flags, so
        the forward/reverse counts update without touching the row list.
        """
        added_same = sum(1 for _road, forward in added if forward)
        removed_same = sum(1 for _row, forward in removed if forward)
        return Coverage(
            fixed=added,
            base=self,
            removed=frozenset(row for row, _forward in removed),
            size=self._size + len(added) - len(removed),
            same=self._same + added_same - removed_same,
            opposite=self._opposite + (len(added) - added_same) - (len(removed) - removed_same),
        )

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size > 0

    @property
    def has_reverse_overlap(self) -> bool:
        """Both a same-direction and a reverse-direction old row cover it."""
        return self._same > 0 and self._opposite > 0

    def contains(self, row_number: int) -> bool:
        """Whether the old row with this table row number covers the stretch.

        Walks only the delta chain's small added/removed sets: neither the
        covering list nor the line's other old rows are scanned.
        """
        node: Coverage | None = self
        while node is not None:
            for road, _forward in node._fixed:
                if road.row == row_number:
                    return True
            if row_number in node._removed:
                return False
            node = node._base
        return False

    def rows_in_order(self) -> list[tuple[Road, bool]]:
        """Covering rows as a mutable list, sorted by their row in the old table.

        Because the chain is walked newest node first, the result is already in
        descending row order whenever rows were added in upload order; in that
        common case one ``reverse()`` is all the ordering work needed.
        """
        items = list(self._live_entries())
        for earlier, later in zip(items, items[1:]):
            if earlier[0].row < later[0].row:
                items.sort(key=lambda item: item[0].row)
                return items
        items.reverse()
        return items

    def entries(self) -> tuple[tuple[Road, bool], ...]:
        """Materialise the covering rows, sorted by their row in the old table."""
        return tuple(self.rows_in_order())

    def entries_after(
        self,
        previous: Coverage | None,
        previous_items: list[tuple[Road, bool]] | None,
    ) -> list[tuple[Road, bool]]:
        """Materialise this coverage, reusing a neighbouring stretch's list.

        Exports walk stretches in order, so the previous stretch usually sits
        on this coverage's delta chain.  Applying just the deltas between the
        two costs ``O(previous rows + changes)`` instead of walking the whole
        chain per stretch, and still keeps only one list alive at a time.
        """
        if previous is self and previous_items is not None:
            return previous_items
        removed: set[int] = set()
        added: list[tuple[Road, bool]] = []
        node: Coverage | None = self
        while node is not None and node is not previous:
            added.extend(node._fixed)
            removed.update(node._removed)
            node = node._base
        if node is not previous or previous_items is None or not (added or removed):
            return self.rows_in_order()
        items = [item for item in previous_items if item[0].row not in removed]
        items.extend(added)
        items.sort(key=lambda item: item[0].row)
        return items

    def _live_entries(self):
        removed: set[int] = set()
        node: Coverage | None = self
        while node is not None:
            removed.update(node._removed)
            node = node._base
        node = self
        while node is not None:
            for item in node._fixed:
                if item[0].row not in removed:
                    yield item
            node = node._base


EMPTY_COVERAGE = Coverage()


@dataclass(frozen=True)
class NewSegment:
    """A maximal stretch of one line whose set of covering old roads is constant.

    New segments all run in their line's canonical direction (x > 0, or
    straight up when x == 0).  That makes the new baseline independent of upload
    order and of whether the old rows happened to be recorded in reverse.

    ``coverage`` is a shared delta chain (see ``Coverage``), so neighbouring
    segments with nearly identical covering lists do not each store a copy.
    """

    segment_id: str
    layer: str
    start: Point
    end: Point
    direction: Direction
    axis_start: int  # low end, in canonical-axis step units
    axis_end: int  # high end, in canonical-axis step units
    group_id: int
    coverage: Coverage

    @property
    def covering(self) -> tuple[Road, ...]:
        return tuple(road for road, _forward in self.coverage.entries())

    @property
    def same_direction_covering(self) -> tuple[Road, ...]:
        return tuple(road for road, forward in self.coverage.entries() if forward)

    @property
    def reverse_covering(self) -> tuple[Road, ...]:
        return tuple(road for road, forward in self.coverage.entries() if not forward)

    @property
    def covering_refs(self) -> str:
        return ";".join(road.ref for road, _forward in self.coverage.entries())

    @property
    def same_direction_refs(self) -> str:
        return ";".join(road.ref for road, forward in self.coverage.entries() if forward)

    @property
    def reverse_refs(self) -> str:
        return ";".join(road.ref for road, forward in self.coverage.entries() if not forward)

    @property
    def covering_districts(self) -> tuple[str, ...]:
        return tuple(sorted({road.district for road, _forward in self.coverage.entries()}))

    @property
    def has_reverse_overlap(self) -> bool:
        return self.coverage.has_reverse_overlap

    def covers(self, row_number: int) -> bool:
        """Whether the old row ``row_number`` covers this new segment."""
        return self.coverage.contains(row_number)

    @property
    def axis_length(self) -> int:
        return self.axis_end - self.axis_start

    @property
    def length_metres(self) -> float:
        return self.axis_length * self.direction.length()

    def ratio_from_axis(self, position: Fraction) -> Fraction:
        """Ratio of an axis position in this segment's own 0..1 direction."""
        return (position - self.axis_start) / self.axis_length


@dataclass(frozen=True)
class RawDisease:
    """One parsed disease row, before its original road reference is resolved."""

    row: int
    record_id: str
    original_ref: str
    start_ratio: Fraction
    end_ratio: Fraction


@dataclass(frozen=True)
class ResolvedDisease:
    """A disease row matched to its original road."""

    raw: RawDisease
    road: Road


@dataclass(frozen=True)
class DiseasePiece:
    """One disease interval clipped to one new segment.

    ``start_ratio`` and ``end_ratio`` are the traversal entry/exit of the
    disease, expressed in the new segment's own 0..1 direction.  When the new
    segment runs against the disease's original direction, the entry ratio is
    greater than the exit ratio; ``same_direction`` makes that explicit.
    """

    disease: ResolvedDisease
    sequence: int
    new_segment: NewSegment
    start_ratio: Fraction
    end_ratio: Fraction
    same_direction: bool

    @property
    def relation(self) -> str:
        if self.start_ratio == self.end_ratio:
            return "点状"
        return "同向" if self.same_direction else "反向"

    @property
    def length_metres(self) -> float:
        return abs(float(self.end_ratio - self.start_ratio)) * self.new_segment.length_metres


@dataclass(frozen=True)
class Issue:
    """A validation or processing problem; any issue blocks the whole batch."""

    source: str  # "roads" | "diseases" | "batch"
    row: int | None
    record_id: str | None
    message: str

    @property
    def source_label(self) -> str:
        return {"roads": "道路表", "diseases": "病害表", "batch": "批次"}[self.source]

    @property
    def location(self) -> str:
        parts: list[str] = []
        if self.record_id:
            parts.append(f"记录号 {self.record_id}")
        if self.row is not None:
            parts.append(f"第 {self.row} 行")
        return "，".join(parts)


def parse_ref(text: str) -> tuple[str, str, str] | None:
    """Parse ``区号/段号/层号`` (full-width slash accepted)."""
    normalised = text.strip().replace("／", "/")
    parts = [part.strip() for part in normalised.split("/")]
    if len(parts) != 3 or not all(parts):
        return None
    return (parts[0], parts[1], parts[2])
