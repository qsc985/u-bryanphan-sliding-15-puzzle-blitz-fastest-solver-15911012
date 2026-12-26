#!/usr/bin/env python3
"""Exact 15-puzzle solver: minimum number of single-tile slides.

Input (stdin): one or more 4x4 boards back to back, each 16 integers
0..15 (0 = blank), read to end of file.  Output: one integer per board,
the minimum number of slides to reach 1 2 3 ... 15 0.

Method: A* search (bucket priority queue ordered by f = g + h, deepest
node first on ties, transposition table, no immediate reversal) guided by
an admissible heuristic built from additive pattern databases.  The tiles
are split into three disjoint groups of five in four different ways; for
each group a precomputed table (pdb.txt, built by build_pdb.py) gives a
lower bound on the moves of that group's tiles beyond their Manhattan
distance, minimised over blank cells in the blank's 2x2 quadrant.  The
heuristic is the Manhattan distance plus the largest of the four
partitions' table sums, so it never overestimates and the first time A*
removes the goal from the queue its g is the optimum: every answer is
proven minimal by the search itself.

The twelve groups fall into five congruence classes under board
symmetries, so pdb.txt stores five groups' tables (LZMA + base64 text);
the other groups are read through the symmetry mapping them onto a
stored group.  If pdb.txt is missing the tables default to zero and the
search falls back to plain Manhattan A* (still exact, just slower).
"""

import base64
import lzma
import os
import sys

# Four partitions of tiles 1..15 into three groups of five.
PARTITIONS = (
    ((1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)),
    ((1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15)),
    ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15)),
    ((1, 5, 9, 13, 2), (6, 10, 14, 3, 7), (11, 15, 4, 8, 12)),
)

# Stored table sets, in pdb.txt order (see build_pdb.py).
STORED_GROUPS = (
    (1, 2, 5, 6, 9),
    (10, 11, 13, 14, 15),
    (1, 2, 3, 4, 5),
    (6, 7, 8, 9, 10),
    (11, 12, 13, 14, 15),
)

# For each partition group: (stored set index, board symmetry) where the
# symmetry maps the group's home cells onto the stored group's home cells.
GROUP_SOURCE = (
    ((0, "id"), (0, "flipcol"), (1, "id")),
    ((0, "transpose"), (1, "transpose"), (0, "rot90")),
    ((2, "id"), (3, "id"), (4, "id")),
    ((2, "transpose"), (3, "transpose"), (4, "transpose")),
)


def _symmetry(name):
    """Cell permutation for a symmetry of the 4x4 board."""
    perm = []
    for cell in range(16):
        r, c = divmod(cell, 4)
        if name == "id":
            r2, c2 = r, c
        elif name == "flipcol":
            r2, c2 = r, 3 - c
        elif name == "transpose":
            r2, c2 = c, r
        elif name == "rot90":
            r2, c2 = c, 3 - r
        else:
            raise ValueError(name)
        perm.append(r2 * 4 + c2)
    return tuple(perm)


def _quadrant(cell):
    return (cell // 8) * 2 + (cell % 4) // 2


# Neighbours of each cell: (neighbour cell, its nibble shift, move key base).
NEIGHBORS = []
for _cell in range(16):
    _r, _c = divmod(_cell, 4)
    _ns = []
    if _r > 0:
        _ns.append((_cell - 4, (_cell - 4) * 4, _cell * 16 + _cell - 4))
    if _r < 3:
        _ns.append((_cell + 4, (_cell + 4) * 4, _cell * 16 + _cell + 4))
    if _c > 0:
        _ns.append((_cell - 1, (_cell - 1) * 4, _cell * 16 + _cell - 1))
    if _c < 3:
        _ns.append((_cell + 1, (_cell + 1) * 4, _cell * 16 + _cell + 1))
    NEIGHBORS.append(tuple(_ns))
NEIGHBORS = tuple(NEIGHBORS)

# Manhattan distance of tile t on cell c, flat [t * 16 + c].
MDIST = [0] * 256
for _t in range(1, 16):
    for _c in range(16):
        MDIST[_t * 16 + _c] = abs(_c // 4 - (_t - 1) // 4) + abs(_c % 4 - (_t - 1) % 4)

# Manhattan change when tile t slides from nb into blank:
# MDELTA[t << 8 | blank << 4 | nb].
MDELTA = [0] * 4096
for _t in range(1, 16):
    for _blank in range(16):
        for _nb in range(16):
            MDELTA[_t << 8 | _blank << 4 | _nb] = (
                MDIST[_t * 16 + _blank] - MDIST[_t * 16 + _nb]
            )

GOAL = sum(t << (4 * (t - 1)) for t in range(1, 16))
SET_BYTES = 4 << 20  # 4 quadrant tables of 16**5 bytes


def _load_tables():
    """Return the five stored table sets as a list of bytes objects."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdb.txt")
    try:
        with open(path, "rb") as fh:
            raw = lzma.decompress(base64.b64decode(fh.read()))
    except Exception:
        raw = b""
    if len(raw) != SET_BYTES * len(STORED_GROUPS):
        return [bytes(SET_BYTES)] * len(STORED_GROUPS)
    return [raw[i * SET_BYTES:(i + 1) * SET_BYTES] for i in range(len(STORED_GROUPS))]


class Solver:
    """Precomputed move deltas and table references for the four partitions.

    For each partition the three group table indices (including the
    quadrant offset of the blank) are packed into one integer, 22 bits per
    group, so a move updates a partition's packed index with a single
    precomputed addition: PDELTA[partition][tile << 8 | blank << 4 | nb].
    """

    def __init__(self):
        sets = _load_tables()
        self.tables = []       # tables[partition][group] -> bytes
        self.pdelta = []       # pdelta[partition][move key] -> int
        self.slot_tiles = []   # slot_tiles[partition][group][slot] -> tile
        self.perms = []        # perms[partition][group] -> cell permutation
        for pi, partition in enumerate(PARTITIONS):
            tables = []
            slot_tiles = []
            perms = []
            pdelta = [0] * 4096
            for gi, group in enumerate(partition):
                set_id, sym_name = GROUP_SOURCE[pi][gi]
                perm = _symmetry(sym_name)
                stored = STORED_GROUPS[set_id]
                # Tile of this group occupying each stored slot: the tile
                # whose home cell the symmetry maps to the stored home.
                slots = []
                for stored_tile in stored:
                    for tile in group:
                        if perm[tile - 1] == stored_tile - 1:
                            slots.append(tile)
                            break
                if len(slots) != 5:
                    raise ValueError("group does not map onto stored group")
                tables.append(sets[set_id])
                slot_tiles.append(tuple(slots))
                perms.append(perm)
                # The blank moves on every slide, so every group's quadrant
                # offset changes; the moved tile's group also changes its
                # tile-position index.
                for blank in range(16):
                    for nb in range(16):
                        quad_delta = (
                            _quadrant(perm[nb]) - _quadrant(perm[blank])
                        ) << 20
                        for tile in range(1, 16):
                            pdelta[tile << 8 | blank << 4 | nb] += quad_delta << (
                                22 * gi
                            )
                for slot, tile in enumerate(slots):
                    for blank in range(16):
                        for nb in range(16):
                            delta = (perm[blank] - perm[nb]) << (4 * slot)
                            pdelta[tile << 8 | blank << 4 | nb] += delta << (22 * gi)
            self.tables.append(tuple(tables))
            self.slot_tiles.append(tuple(slot_tiles))
            self.perms.append(tuple(perms))
            self.pdelta.append(pdelta)

    def solve(self, board):
        """Minimum number of slides to solve one board (list of 16 ints)."""
        pos = [0] * 16
        bint = 0
        for i, t in enumerate(board):
            pos[t] = i
            bint |= t << (4 * i)
        if bint == GOAL:
            return 0
        blank = pos[0]
        man = 0
        for t in range(1, 16):
            man += MDIST[t * 16 + pos[t]]

        # Initial packed table indices, one per partition.
        ips = [0, 0, 0, 0]
        for pi in range(4):
            packed = 0
            for gi in range(3):
                perm = self.perms[pi][gi]
                index = _quadrant(perm[blank]) << 20
                for slot, tile in enumerate(self.slot_tiles[pi][gi]):
                    index |= perm[pos[tile]] << (4 * slot)
                packed |= index << (22 * gi)
            ips[pi] = packed

        (a0, a1, a2), (b0, b1, b2), (c0, c1, c2), (d0, d1, d2) = self.tables
        pd0, pd1, pd2, pd3 = self.pdelta
        neigh = NEIGHBORS
        mdelta = MDELTA
        goal = GOAL
        mask = 0x3FFFFF

        # Heuristic excess over Manhattan: largest partition table sum.
        # Inlined in the child loop below as well; a helper call per
        # generated node measurably slows the search.
        ip0, ip1, ip2, ip3 = ips
        ha = a0[ip0 & mask] + a1[(ip0 >> 22) & mask] + a2[ip0 >> 44]
        hb = b0[ip1 & mask] + b1[(ip1 >> 22) & mask] + b2[ip1 >> 44]
        if hb > ha:
            ha = hb
        hc = c0[ip2 & mask] + c1[(ip2 >> 22) & mask] + c2[ip2 >> 44]
        if hc > ha:
            ha = hc
        hd = d0[ip3 & mask] + d1[(ip3 >> 22) & mask] + d2[ip3 >> 44]
        if hd > ha:
            ha = hd
        h = man + ha
        # Bucket queue keyed by f * 128 - g: lowest f first, deepest first
        # within an f.  f and g stay well inside the allocated range.
        buckets = [None] * 16384
        cur = h * 128
        buckets[cur] = [(bint, ips[0], ips[1], ips[2], ips[3], man, blank, -1, 0)]
        seen = {bint: 0}
        seen_get = seen.get
        while True:
            bucket = buckets[cur]
            while not bucket:
                cur += 1
                bucket = buckets[cur]
            bint, ip0, ip1, ip2, ip3, man, blank, prev, g = bucket.pop()
            if seen_get(bint, 999) < g:
                continue
            if bint == goal:
                return g
            ng = g + 1
            bsh = blank << 2
            for nb, nsh, base_key in neigh[blank]:
                if nb == prev:
                    continue
                tile = (bint >> nsh) & 15
                nbint = bint ^ (tile << nsh) ^ (tile << bsh)
                if seen_get(nbint, 999) <= ng:
                    continue
                seen[nbint] = ng
                key = (tile << 8) | base_key
                nip0 = ip0 + pd0[key]
                nip1 = ip1 + pd1[key]
                nip2 = ip2 + pd2[key]
                nip3 = ip3 + pd3[key]
                nman = man + mdelta[key]
                ha = a0[nip0 & mask] + a1[(nip0 >> 22) & mask] + a2[nip0 >> 44]
                hb = b0[nip1 & mask] + b1[(nip1 >> 22) & mask] + b2[nip1 >> 44]
                if hb > ha:
                    ha = hb
                hc = c0[nip2 & mask] + c1[(nip2 >> 22) & mask] + c2[nip2 >> 44]
                if hc > ha:
                    ha = hc
                hd = d0[nip3 & mask] + d1[(nip3 >> 22) & mask] + d2[nip3 >> 44]
                if hd > ha:
                    ha = hd
                f = ng + nman + ha
                bi = f * 128 - ng
                node = (nbint, nip0, nip1, nip2, nip3, nman, nb, blank, ng)
                target = buckets[bi]
                if target is None:
                    buckets[bi] = [node]
                else:
                    target.append(node)
                if bi < cur:
                    cur = bi


def main():
    data = sys.stdin.buffer.read().split()
    if not data:
        return
    nums = [int(x) for x in data]
    solver = Solver()
    out = []
    for i in range(0, len(nums) - 15, 16):
        out.append(str(solver.solve(nums[i:i + 16])))
    sys.stdout.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
