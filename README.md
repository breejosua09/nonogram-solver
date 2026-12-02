# Nonogram Solver — exact line solving + propagation + placement probing + coordinate-descent local search

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/breejosua09/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/breejosua09/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A deterministic nonogram solver in a single TypeScript file (`main.ts`, Node 22, no dependencies) for the [make.fun nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202) competition.

**Practice score: 500.000 / 1.000.000** (5 of 10 practice instances solved, ~9.5 s of the 60 s wall budget, byte-identical outputs across runs).

## Method

The solver works in layers, cheapest first, and every step is deterministic — work is counted in line solves and search steps, never in wall-clock time, so two executions always write the same bytes.

1. **Exact line solving.** Each row and column is solved exactly with a forward/backward dynamic program over its block clue: a cell is forced filled/empty only when every consistent placement agrees. Fully decided lines are verified with a cheap scan instead of the DP.
2. **Incremental constraint propagation.** A dirty-queue propagates forced cells across rows and columns to a fixed point. Only lines touched by a change are re-solved, which makes search nodes cheap.
3. **Probing.** Placement probing (try every placement of the most constrained line, intersect the survivors) and cell probing (try both values of a cell, fix the survivor when one side contradicts).
4. **Coordinate-descent local search.** One valid placement per row (row clues always satisfied); the cost is the sum over rows and columns of the minimum flips needed to satisfy each clue, computed by a min-flip DP. Each sweep recomputes per-cell forced fill/empty flip costs and re-optimises every row, then every column, against those prices, with deterministic seeded restarts and perturbations.
5. **Hint-guided placement-branching DFS.** When the earlier layers stall, depth-first search branches on the placements of the most constrained line (or a single cell), ordered by agreement with the local-search best grid. Used only for small/medium puzzles (≤ 50 a side); the 60–70 sets are left to the local search, where chronological DFS only burns the wall.

## Practice results

| instance | size | result |
|----------|------|--------|
| i001 | 22×17 | solved |
| i002 | 23×20 | solved |
| i003 | 30×24 | solved |
| i004 | 26×21 | solved |
| i005 | 44×43 | unsolved (local-search best cost 94) |
| i006 | 49×40 | solved |
| i007 | 61×66 | unsolved |
| i008 | 60×67 | unsolved |
| i009 | 65×69 | unsolved |
| i010 | 65×68 | unsolved |

The 60–70 puzzles are random planted grids at density ~0.5 where line solving alone decides almost nothing (2 of 4026 cells on i007), so they need search; the local search plateaus at a min-flips cost of ~300 there, and single-cell min-conflicts, large-neighbourhood re-completion and hint-guided DFS were all tried and did not crack them within budget. Every instance is still answered in the required format, so the entry passes the gate either way.

## Run it

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes `/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`), one `#`/`.` grid per puzzle. Set `MAKEFUN_DEBUG=1` for per-instance diagnostics on stderr.

## License

MIT — see [LICENSE](LICENSE).
