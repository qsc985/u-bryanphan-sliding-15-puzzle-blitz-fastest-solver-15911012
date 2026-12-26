#!/usr/bin/env python3
"""Build additive pattern-database tables for the 15-puzzle solver.

For a group of five tiles, the abstract state is the cells of those tiles
plus the blank.  A 0-1 BFS from the goal (group tiles home, blank in cell
15) gives, for every abstract state, the minimum number of moves *of tiles
in the group* needed to bring them home; slides of other tiles cost 0.
Summing that value over a partition of the 15 tiles into three disjoint
groups never overestimates the true solution length (each real slide moves
a tile of exactly one group), so the sum is an admissible heuristic.

Two compressions make the tables fit in a text file under 1 MiB:

* Only the excess over the group's Manhattan distance is stored, and only
  the minimum over blank cells in each 2x2 quadrant of the board (the
  actual blank lies in one quadrant, so the minimum is still a lower
  bound).  That is 4 tables of 16**5 bytes per group.
* main.py takes the maximum over four different partitions of the tiles,
  but the twelve groups fall into five congruence classes under board
  symmetries, so only five groups' tables are stored; the others are read
  through the symmetry that maps them onto a stored group.

The five stored table sets are LZMA-compressed and base64-encoded into
pdb.txt (plain text).  main.py reverses this at start-up.

Usage: python3 build_pdb.py   (writes pdb.txt next to this script)
"""

import base64
import lzma
import os
from collections import deque
from multiprocessing import Pool

# The five stored groups (one per congruence class).  Order matters:
# main.py expects the table sets in this order.
STORED_GROUPS = (
    (1, 2, 5, 6, 9),
    (10, 11, 13, 14, 15),
    (1, 2, 3, 4, 5),
    (6, 7, 8, 9, 10),
    (11, 12, 13, 14, 15),
)

NEIGHBORS = []
for _cell in range(16):
    _r, _c = divmod(_cell, 4)
    _ns = []
    if _r > 0:
        _ns.append(_cell - 4)
    if _r < 3:
        _ns.append(_cell + 4)
    if _c > 0:
        _ns.append(_cell - 1)
    if _c < 3:
        _ns.append(_cell + 1)
    NEIGHBORS.append(tuple(_ns))
NEIGHBORS = tuple(NEIGHBORS)

# Quadrant (2x2 block) of each cell.
QUADRANT = tuple((c // 8) * 2 + (c % 4) // 2 for c in range(16))


def build_group_tables(group):
    """Return 4 quadrant-minimum delta tables (bytes) for one tile group."""
    # 0-1 BFS over abstract states: five tile cells + blank, 4 bits each.
    dist = bytearray(b"\xff" * (16 ** 6))
    base = 15 << 20
    for slot, tile in enumerate(group):
        base |= (tile - 1) << (4 * slot)
    dist[base] = 0
    queue = deque([base])
    neighbors = NEIGHBORS
    while queue:
        state = queue.popleft()
        d = dist[state]
        blank = state >> 20
        p0 = state & 15
        p1 = (state >> 4) & 15
        p2 = (state >> 8) & 15
        p3 = (state >> 12) & 15
        p4 = (state >> 16) & 15
        for nb in neighbors[blank]:
            if nb == p0:
                slot = 0
            elif nb == p1:
                slot = 1
            elif nb == p2:
                slot = 2
            elif nb == p3:
                slot = 3
            elif nb == p4:
                slot = 4
            else:
                slot = -1
            if slot >= 0:
                nxt = state + ((blank - nb) << (4 * slot)) + ((nb - blank) << 20)
                nd = d + 1
                if nd < dist[nxt]:
                    dist[nxt] = nd
                    queue.append(nxt)
            else:
                nxt = state + ((nb - blank) << 20)
                if d < dist[nxt]:
                    dist[nxt] = d
                    queue.appendleft(nxt)

    # Manhattan distance of each group tile from each cell.
    md = [
        [abs(c // 4 - (t - 1) // 4) + abs(c % 4 - (t - 1) % 4) for c in range(16)]
        for t in group
    ]
    # tables[quadrant][tile_index] = min over blanks in quadrant of
    # (abstract distance - group Manhattan distance); 255 = unset/invalid.
    tables = [bytearray(b"\xff" * (16 ** 5)) for _ in range(4)]
    for state, value in enumerate(dist):
        if value == 255:
            continue
        ti = state & 0xFFFFF
        man = (
            md[0][ti & 15]
            + md[1][(ti >> 4) & 15]
            + md[2][(ti >> 8) & 15]
            + md[3][(ti >> 12) & 15]
            + md[4][(ti >> 16) & 15]
        )
        delta = value - man
        tab = tables[QUADRANT[state >> 20]]
        if delta < tab[ti]:
            tab[ti] = delta
    out = []
    for tab in tables:
        # Invalid tile indices (two tiles on one cell) are never looked up;
        # zero them so the file compresses better.
        out.append(bytes(0 if v == 255 else v for v in tab))
    return b"".join(out)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    with Pool(len(STORED_GROUPS)) as pool:
        sets = pool.map(build_group_tables, STORED_GROUPS)
    for group, table_set in zip(STORED_GROUPS, sets):
        print("group", group, "bytes", len(table_set), "max delta", max(table_set))
    # Preset 6: slightly smaller here than 9 and faster to decompress,
    # which matters because main.py unpacks the tables on every run.
    blob = lzma.compress(b"".join(sets), preset=6)
    text = base64.b64encode(blob).decode("ascii")
    out_path = os.path.join(here, "pdb.txt")
    # One single base64 line: main.py base64-decodes the whole file, so
    # wrapping is unnecessary and only bloats the file with newlines.
    with open(out_path, "w", encoding="ascii", newline="\n") as fh:
        fh.write(text + "\n")
    print("wrote", out_path, os.path.getsize(out_path), "bytes")


if __name__ == "__main__":
    main()
