"""Streaming CSV export for the generated new-segment and disease tables.

Both downloads come from the same in-memory batch that was shown on the page,
so the road table and the disease table always agree.  Rows are written one at
a time to a caller-supplied binary stream instead of being joined into one
large string, and the new-segment table walks coverage lists in order, reusing
the previous row's list plus its small delta.  That keeps export memory at one
CSV row plus one coverage list, however many old rows a new segment covers.

Files start with a UTF-8 BOM so spreadsheet tools open the Chinese headers
correctly.  The content and row order are byte-for-byte the same as building
the whole table in memory.
"""

from __future__ import annotations

import csv
import io
from contextlib import contextmanager
from typing import BinaryIO, Iterator

from .geometry import format_metres, format_ratio
from .models import Coverage, DiseasePiece, NewSegment

ROAD_COLUMNS = [
    "新段编号",
    "层号",
    "共线组号",
    "起点x",
    "起点y",
    "终点x",
    "终点y",
    "方向dx",
    "方向dy",
    "段长(米)",
    "覆盖区号",
    "覆盖原路段",
    "同向原路段",
    "反向原路段",
    "反向重合",
]

DISEASE_COLUMNS = [
    "记录号",
    "原路段",
    "原方向起比例",
    "原方向止比例",
    "新段编号",
    "新段层号",
    "新段起点x",
    "新段起点y",
    "新段终点x",
    "新段终点y",
    "在新段方向的起始比例",
    "在新段方向的结束比例",
    "新段内比例下限",
    "新段内比例上限",
    "方向关系",
    "段内长度(米)",
    "经过序号",
]

BOM = "﻿"


class _Utf8Sink:
    """Minimal text layer over a binary stream; one row is encoded at a time."""

    def __init__(self, binary: BinaryIO) -> None:
        self._binary = binary

    def write(self, text: str) -> int:
        self._binary.write(text.encode("utf-8"))
        return len(text)


@contextmanager
def _csv_writer(binary: BinaryIO) -> Iterator[csv.writer]:
    binary.write(BOM.encode("utf-8"))
    sink = _Utf8Sink(binary)
    writer = csv.writer(sink, lineterminator="\r\n")
    yield writer


def write_roads_csv(segments: list[NewSegment], binary: BinaryIO) -> None:
    previous_coverage: Coverage | None = None
    previous_items: list[tuple] | None = None
    with _csv_writer(binary) as writer:
        writer.writerow(ROAD_COLUMNS)
        for segment in segments:
            items = segment.coverage.entries_after(previous_coverage, previous_items)
            previous_coverage, previous_items = segment.coverage, items
            writer.writerow(_road_row(segment, items))


def _road_row(segment: NewSegment, items: list[tuple]) -> list:
    """Build one road-table row straight from an already ordered coverage list.

    ``items`` is in old-table row order, so the covering, same-direction and
    reverse lists all keep that order.  The joined strings are produced in
    place; the only whole-row allocations are the three coverage columns plus
    the row itself.
    """
    covering: list[str] = []
    same: list[str] = []
    opposite: list[str] = []
    districts: set[str] = set()
    for road, forward in items:
        ref = road.ref
        covering.append(ref)
        (same if forward else opposite).append(ref)
        districts.add(road.district)
    # Joining straight into the row would still build three strings; build the
    # wide coverage string once and slice-equal lists separately only when a
    # mixed-direction segment actually needs them.
    covering_text = ";".join(covering)
    if same and opposite:
        same_text = ";".join(same)
        opposite_text = ";".join(opposite)
    else:
        same_text = covering_text if same else ""
        opposite_text = covering_text if opposite else ""
    return [
        segment.segment_id,
        segment.layer,
        segment.group_id,
        segment.start.x,
        segment.start.y,
        segment.end.x,
        segment.end.y,
        segment.direction.x,
        segment.direction.y,
        format_metres(segment.length_metres),
        ";".join(sorted(districts)),
        covering_text,
        same_text,
        opposite_text,
        "是" if segment.has_reverse_overlap else "否",
    ]


def write_diseases_csv(pieces: list[DiseasePiece], binary: BinaryIO) -> None:
    with _csv_writer(binary) as writer:
        writer.writerow(DISEASE_COLUMNS)
        for piece in pieces:
            disease = piece.disease
            segment = piece.new_segment
            writer.writerow(
                [
                    disease.raw.record_id,
                    disease.raw.original_ref,
                    format_ratio(disease.raw.start_ratio),
                    format_ratio(disease.raw.end_ratio),
                    segment.segment_id,
                    segment.layer,
                    segment.start.x,
                    segment.start.y,
                    segment.end.x,
                    segment.end.y,
                    format_ratio(piece.start_ratio),
                    format_ratio(piece.end_ratio),
                    format_ratio(min(piece.start_ratio, piece.end_ratio)),
                    format_ratio(max(piece.start_ratio, piece.end_ratio)),
                    piece.relation,
                    format_metres(piece.length_metres),
                    piece.sequence,
                ]
            )


def roads_csv(segments: list[NewSegment]) -> bytes:
    """Whole new-segment table as bytes (convenience for callers and tests)."""
    buffer = io.BytesIO()
    write_roads_csv(segments, buffer)
    return buffer.getvalue()


def diseases_csv(pieces: list[DiseasePiece]) -> bytes:
    """Whole disease table as bytes (convenience for callers and tests)."""
    buffer = io.BytesIO()
    write_diseases_csv(pieces, buffer)
    return buffer.getvalue()
