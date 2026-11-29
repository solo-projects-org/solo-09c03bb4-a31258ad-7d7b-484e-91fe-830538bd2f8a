"""Dense, deeply nested road sample — upload both files together.

Every road in the long group lies on layer 1 of the line ``y = 0`` and nests
inside the next: row *k* starts at ``k - 1`` m and ends at ``LONG - (k - 1)`` m.
Walking the new segments in table order, the covering list therefore grows or
shrinks by a single row at each cut, while every row still prints the *complete*
list.  ``D/9001`` is a long reverse-direction row covering the whole line and
``D/9002`` nests inside it, so most new segments carry both same-direction and
reverse coverage.

The disease rows include intervals crossing many cut-points, a point disease
exactly on a cut-point in the middle of the line (covered by both neighbours),
and point diseases on the first and last cut-point of the innermost road (only
one neighbour is covered by that road).

Run from the repository root::

    python3 tools/make_dense_sample.py
"""

from __future__ import annotations

from pathlib import Path

DEPTH = 100  # nested same-direction rows on the long line
LONG = 250  # axis length of the outermost row
SAMPLE = Path(__file__).resolve().parent.parent / "samples"


def _ref(number: int) -> str:
    return f"D/{number:04d}/1"


def build() -> tuple[list[str], list[str]]:
    roads = ["区号,段号,层号,起点x,起点y,终点x,终点y"]
    for k in range(1, DEPTH + 1):
        roads.append(f"D,{k:04d},1,{k - 1},0,{LONG - (k - 1)},0")
    roads.append(f"D,9001,1,{LONG},0,0,0")  # reverse, whole line
    roads.append(f"D,9002,1,{LONG - 10},0,10,0")  # reverse, nested
    for k in range(3):  # a second, separate line
        roads.append(f"E,{100 + k:04d},1,{2000 + k * 10},50,{2100 + k * 10},50")

    diseases = ["记录号,原路段,起始比例,结束比例"]
    diseases.append("L-001,D/0001/1,0,1")  # crosses every cut-point
    diseases.append("L-002,D/0050/1,0.1,0.9")  # crosses the middle band
    diseases.append("L-003,D/0100/1,0,1")  # innermost band only
    diseases.append("L-004,D/9001/1,0,1")  # reverse direction, whole line
    diseases.append("L-005,D/9002/1,0.3,0.7")  # reverse, nested
    # Axis 50 is a cut-point in the middle of the line: both neighbours are
    # covered by D/0001, so the point goes to the earlier segment.
    diseases.append("P-001,D/0001/1,0.2,0.2")
    # Axis 99 is the innermost row's low cut-point: only the later segment is
    # covered by D/0100, so the cut-point goes to that side.
    diseases.append("P-002,D/0100/1,0,0")
    # Axis 151 is the innermost row's high cut-point: the earlier side wins.
    diseases.append("P-003,D/0100/1,1,1")
    # Axis 50 on the reverse row, again a cut-point.
    diseases.append("P-004,D/9001/1,0.8,0.8")
    diseases.append("E-001,E/0100/1,0.2,0.8")
    return roads, diseases


def main() -> None:
    roads, diseases = build()
    (SAMPLE / "roads_dense.csv").write_text("\n".join(roads) + "\n", encoding="utf-8")
    (SAMPLE / "diseases_dense.csv").write_text(
        "\n".join(diseases) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(roads) - 1} roads and {len(diseases) - 1} diseases")


if __name__ == "__main__":
    main()
