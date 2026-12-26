# Sliding 15-Puzzle Blitz: Fastest Solver

[![make.fun](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![rank](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/qsc985/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/rank.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)
[![reward](https://make.fun/badge/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/qsc985/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012/reward.svg)](https://make.fun/bounty/u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-sliding-15-puzzle-blitz-fastest-solver-15911012)

Exact solver for the 4x4 sliding 15-puzzle: given one or more boards on
standard input (16 integers each, 0 = blank, boards back to back), it
prints the minimum number of single-tile slides needed to solve each
board, one integer per line.

## Run

```sh
python3 main.py < input.txt
```

Example input:

```text
2 3 7 4
1 5 0 8
9 6 10 12
13 14 11 15
```

Output: `9`

## How it works

A* search (bucket priority queue by f = g + h, deepest node first on
ties, transposition table) with an admissible heuristic from additive
pattern databases. The tiles are partitioned into three disjoint groups
of five in four different ways; precomputed tables give, per group, a
lower bound on that group's tile moves beyond Manhattan distance
(minimised over blank cells in the blank's 2x2 quadrant). The heuristic
is the Manhattan distance plus the largest of the four partitions' table
sums, so it never overestimates and every answer is proven optimal by
the search itself.

The twelve groups fall into five congruence classes under board
symmetries, so `pdb.txt` stores five groups' tables as LZMA-compressed,
base64-encoded text (about 741 KB); the other groups are read through
the symmetry that maps them onto a stored group. `build_pdb.py`
regenerates `pdb.txt` from scratch (0-1 BFS per group). Pure Python 3
standard library; no network.
