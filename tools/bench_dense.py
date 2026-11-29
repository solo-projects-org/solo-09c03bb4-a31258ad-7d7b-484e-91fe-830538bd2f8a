"""Peak-memory benchmark: split -> preview -> both CSV writes, dense nesting.

Run from the repository root::

    python3 tools/bench_dense.py 3200
    python3 tools/bench_dense.py 3200 --without-preview

Builds ``N`` nested same-direction rows plus one reverse row on a single line,
one spanning disease in each direction and a point disease every ``N // 8``
rows.  Prints wall time, the peak traced by ``tracemalloc`` and the size of the
new-segment CSV.  The CSV is written to a temporary directory, not kept.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from road_split.pipeline import run_batch  # noqa: E402


def build(depth: int) -> tuple[bytes, bytes]:
    long = 4 * depth + 100
    roads = ["区号,段号,层号,起点x,起点y,终点x,终点y"]
    for k in range(1, depth + 1):
        roads.append(f"D,{k:05d},1,{k - 1},0,{long - (k - 1)},0")
    roads.append(f"D,90001,1,{long},0,0,0")
    diseases = ["记录号,原路段,起始比例,结束比例", "L-1,D/00001/1,0,1", "L-2,D/90001/1,0,1"]
    for k in range(1, depth + 1, max(1, depth // 8)):
        diseases.append(f"P-{k},D/{k:05d}/1,0,0")
    return ("\n".join(roads) + "\n").encode(), ("\n".join(diseases) + "\n").encode()


def preview(result) -> None:
    """Touch what the result page reads for its first 300 rows of each table."""
    for segment in result.segments[:300]:
        segment.covering_refs
        segment.same_direction_refs
        segment.reverse_refs
        segment.covering_districts
        segment.has_reverse_overlap
        segment.length_metres
    for piece in result.pieces[:300]:
        piece.relation
        piece.length_metres
        piece.start_ratio
        piece.end_ratio


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("depth", type=int)
    parser.add_argument("--without-preview", action="store_true")
    args = parser.parse_args()

    roads_data, diseases_data = build(args.depth)
    with tempfile.TemporaryDirectory() as scratch:
        target = Path(scratch)
        tracemalloc.start()
        started = time.perf_counter()
        result = run_batch(roads_data, diseases_data)
        if not result.ok:
            print("batch failed:", result.issues[:2])
            return
        if not args.without_preview:
            preview(result)
        with (target / "roads.csv").open("wb") as roads_file:
            result.write_roads_csv(roads_file)
        with (target / "diseases.csv").open("wb") as diseases_file:
            result.write_diseases_csv(diseases_file)
        elapsed = time.perf_counter() - started
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        roads_size = (target / "roads.csv").stat().st_size
    print(
        f"depth={args.depth} segments={len(result.segments)} pieces={len(result.pieces)} "
        f"roads.csv={roads_size / 1024 / 1024:.1f}MiB "
        f"peak={peak / 1024 / 1024:.1f}MiB time={elapsed:.2f}s"
    )


if __name__ == "__main__":
    main()
