// Nonogram solver v2: exact line solving (prefix/suffix DP) + incremental
// constraint propagation + placement probing (probe-and-merge) + cell probing
// + placement branching DFS. Deterministic: fixed iteration orders, work
// counted in line solves, never the wall clock. Written from scratch for
// nonogram-solver-01-run-20261202.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

// ---------------------------------------------------------------------------
// Scratch buffers for the line DP (single-threaded, reused across calls).
// Max line length / block count seen in this competition is below 128.
// ---------------------------------------------------------------------------
const MAXN = 128;
const pref = new Uint8Array((MAXN + 1) * (MAXN + 1));
const suff = new Uint8Array((MAXN + 1) * (MAXN + 1));
const canFill = new Uint8Array(MAXN);
const canEmpty = new Uint8Array(MAXN);
const notEmptyPS = new Int32Array(MAXN + 1);
const lineBuf = new Int8Array(MAXN);
const outBuf = new Int8Array(MAXN);

function rangeNotEmpty(a: number, b: number): boolean {
  return notEmptyPS[b] - notEmptyPS[a] === b - a;
}

// Cheap consistency check for a fully decided line: do its blocks match?
function lineDecidedOk(cells: Int8Array, clue: number[]): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) {
      run++;
    } else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// Exact line solve: given a partial line `cells` (UNKNOWN/FILLED/EMPTY) and
// its block clue, write every forced decision into `out` (a copy of cells
// with forced cells decided). Returns the number of newly decided cells,
// or -1 when no placement of the clue is consistent with `cells`.
function solveLine(cells: Int8Array, clue: number[], out: Int8Array): number {
  const n = cells.length;
  const k = clue.length;
  out.set(cells);

  notEmptyPS[0] = 0;
  for (let i = 0; i < n; i++) notEmptyPS[i + 1] = notEmptyPS[i] + (cells[i] !== EMPTY ? 1 : 0);

  const W = MAXN + 1;
  for (let j = 0; j <= k; j++) pref[j] = j === 0 ? 1 : 0;
  for (let i = 1; i <= n; i++) {
    pref[i * W + 0] = cells[i - 1] !== FILLED && pref[(i - 1) * W] ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let ok = 0;
      if (cells[i - 1] !== FILLED && pref[(i - 1) * W + j]) ok = 1;
      if (!ok) {
        const s = i - clue[j - 1];
        if (s >= 0 && rangeNotEmpty(s, i) && (s === 0 || cells[s - 1] !== FILLED)) {
          if (s === 0 ? j === 1 : pref[(s - 1) * W + (j - 1)]) ok = 1;
        }
      }
      pref[i * W + j] = ok;
    }
  }
  if (!pref[n * W + k]) return -1;

  for (let j = 0; j <= k; j++) suff[n * W + j] = j === k ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      let ok = 0;
      if (cells[i] !== FILLED && suff[(i + 1) * W + j]) ok = 1;
      if (!ok && j < k) {
        const e = i + clue[j];
        if (e <= n && rangeNotEmpty(i, e) && (e === n || cells[e] !== FILLED)) {
          if (e === n ? j === k - 1 : suff[(e + 1) * W + (j + 1)]) ok = 1;
        }
      }
      suff[i * W + j] = ok;
    }
  }

  canFill.fill(0, 0, n);
  canEmpty.fill(0, 0, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= k; j++) {
      if (pref[i * W + j] && suff[(i + 1) * W + j]) {
        canEmpty[i] = 1;
        break;
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    for (let s = 0; s + b <= n; s++) {
      if (!rangeNotEmpty(s, s + b)) continue;
      if (s > 0 && cells[s - 1] === FILLED) continue;
      if (s + b < n && cells[s + b] === FILLED) continue;
      if (s === 0 ? j !== 0 : !pref[(s - 1) * W + j]) continue;
      if (s + b === n ? j !== k - 1 : !suff[(s + b + 1) * W + (j + 1)]) continue;
      for (let i = s; i < s + b; i++) canFill[i] = 1;
    }
  }

  let changed = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) continue;
    if (!canFill[i] && !canEmpty[i]) return -1;
    if (canFill[i] && !canEmpty[i]) {
      out[i] = FILLED;
      changed++;
    } else if (canEmpty[i] && !canFill[i]) {
      out[i] = EMPTY;
      changed++;
    }
  }
  return changed;
}

// ---------------------------------------------------------------------------
// Grid + incremental propagation
// ---------------------------------------------------------------------------
interface SolverState {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  work: number; // line solves performed
  budget: number; // max line solves allowed
  probes: number;
  dfsNodes: number;
  chooseCalls: number;
  propagateCalls: number;
  hint: Int8Array | null; // best complete grid found so far (local search): guides DFS branch order
}

const PROP_OK = 0;
const PROP_BAD = 1;
const PROP_SOLVED = 2;
const PROP_BUDGET = 3;

function countUnknown(grid: Int8Array): number {
  let c = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) c++;
  return c;
}

function allRowsDirty(st: SolverState): Uint8Array {
  return new Uint8Array(st.height).fill(1);
}
function allColsDirty(st: SolverState): Uint8Array {
  return new Uint8Array(st.width).fill(1);
}

// Propagate to a fixed point starting from the given dirty lines (arrays of
// 0/1, consumed in place). Lines fully decided are verified by a cheap scan
// instead of the DP. `grid` is mutated. Returns PROP_OK / BAD / SOLVED /
// BUDGET.
function propagate(
  grid: Int8Array,
  st: SolverState,
  rowDirty: Uint8Array,
  colDirty: Uint8Array,
): number {
  st.propagateCalls++;
  const W = st.width;
  const H = st.height;
  let unknown = countUnknown(grid);
  if (unknown === 0) return PROP_SOLVED;

  for (;;) {
    let anyDirty = false;
    for (let r = 0; r < H; r++) {
      if (!rowDirty[r]) continue;
      rowDirty[r] = 0;
      anyDirty = true;
      let unk = 0;
      for (let c = 0; c < W; c++) {
        lineBuf[c] = grid[r * W + c];
        if (lineBuf[c] === UNKNOWN) unk++;
      }
      if (unk === 0) {
        if (!lineDecidedOk(lineBuf.subarray(0, W), st.rows[r])) return PROP_BAD;
        continue;
      }
      if (++st.work > st.budget) return PROP_BUDGET;
      const ch = solveLine(lineBuf.subarray(0, W), st.rows[r], outBuf);
      if (ch < 0) return PROP_BAD;
      if (ch > 0) {
        for (let c = 0; c < W; c++) {
          if (outBuf[c] !== grid[r * W + c]) {
            grid[r * W + c] = outBuf[c];
            colDirty[c] = 1;
            unknown--;
          }
        }
        if (unknown === 0) return PROP_SOLVED;
      }
    }
    for (let c = 0; c < W; c++) {
      if (!colDirty[c]) continue;
      colDirty[c] = 0;
      anyDirty = true;
      let unk = 0;
      for (let r = 0; r < H; r++) {
        lineBuf[r] = grid[r * W + c];
        if (lineBuf[r] === UNKNOWN) unk++;
      }
      if (unk === 0) {
        if (!lineDecidedOk(lineBuf.subarray(0, H), st.cols[c])) return PROP_BAD;
        continue;
      }
      if (++st.work > st.budget) return PROP_BUDGET;
      const ch = solveLine(lineBuf.subarray(0, H), st.cols[c], outBuf);
      if (ch < 0) return PROP_BAD;
      if (ch > 0) {
        for (let r = 0; r < H; r++) {
          if (outBuf[r] !== grid[r * W + c]) {
            grid[r * W + c] = outBuf[r];
            rowDirty[r] = 1;
            unknown--;
          }
        }
        if (unknown === 0) return PROP_SOLVED;
      }
    }
    if (!anyDirty) return PROP_OK;
  }
}

// Dirty sets for exactly the rows/columns of the given flat cell indices.
function dirtyForCells(grid: Int8Array, st: SolverState, cells: number[]): [Uint8Array, Uint8Array] {
  const rd = new Uint8Array(st.height);
  const cd = new Uint8Array(st.width);
  for (const i of cells) {
    rd[(i / st.width) | 0] = 1;
    cd[i % st.width] = 1;
  }
  void grid;
  return [rd, cd];
}

// ---------------------------------------------------------------------------
// Placement enumeration for one line (capped by count and by search steps).
// ---------------------------------------------------------------------------
interface PlacementSet {
  starts: number[][];
  truncated: boolean;
}

function enumeratePlacements(cells: Int8Array, clue: number[], cap: number): PlacementSet {
  const n = cells.length;
  const k = clue.length;
  const starts: number[][] = [];
  let truncated = false;
  let steps = 0;
  const STEP_CAP = 8192;
  const cur = new Array<number>(k).fill(0);

  function rec(j: number, minStart: number): void {
    if (truncated) return;
    if (++steps > STEP_CAP) {
      truncated = true;
      return;
    }
    if (j === k) {
      for (let i = minStart; i < n; i++) if (cells[i] === FILLED) return;
      starts.push(cur.slice());
      if (starts.length > cap) truncated = true;
      return;
    }
    const b = clue[j];
    let rem = 0;
    for (let t = j + 1; t < k; t++) rem += clue[t] + 1;
    const maxStart = n - b - rem;
    for (let s = minStart; s <= maxStart; s++) {
      let ok = true;
      for (let i = minStart; i < s; i++) {
        if (cells[i] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      for (let i = s; i < s + b; i++) {
        if (cells[i] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      if (s + b < n && cells[s + b] === FILLED) continue;
      cur[j] = s;
      rec(j + 1, s + b + 1);
      if (truncated) return;
    }
  }

  rec(0, 0);
  return { starts, truncated };
}

// Apply a placement to a line; returns the flat indices of cells it changed.
function applyPlacement(
  grid: Int8Array,
  isRow: boolean,
  index: number,
  clue: number[],
  starts: number[],
  W: number,
): number[] {
  const len = isRow ? W : grid.length / W;
  const changed: number[] = [];
  const line = new Int8Array(len);
  for (let t = 0; t < clue.length; t++) {
    for (let i = 0; i < clue[t]; i++) line[starts[t] + i] = FILLED;
  }
  for (let i = 0; i < len; i++) {
    const v = line[i] === FILLED ? FILLED : EMPTY;
    const flat = isRow ? index * W + i : i * W + index;
    if (grid[flat] !== v) {
      grid[flat] = v;
      changed.push(flat);
    }
  }
  return changed;
}

function readLine(grid: Int8Array, isRow: boolean, index: number, W: number, H: number): Int8Array {
  const len = isRow ? W : H;
  const line = new Int8Array(len);
  if (isRow) for (let c = 0; c < W; c++) line[c] = grid[index * W + c];
  else for (let r = 0; r < H; r++) line[r] = grid[r * W + index];
  return line;
}

function unknownCountLine(grid: Int8Array, isRow: boolean, index: number, W: number, H: number): number {
  let unk = 0;
  if (isRow) {
    for (let c = 0; c < W; c++) if (grid[index * W + c] === UNKNOWN) unk++;
  } else {
    for (let r = 0; r < H; r++) if (grid[r * W + index] === UNKNOWN) unk++;
  }
  return unk;
}

// The line (row or column) with the fewest unknown cells (> 0). Ties: rows
// first, then lowest index. Null when the grid is fully decided.
function mostConstrainedLine(grid: Int8Array, st: SolverState): { isRow: boolean; index: number; clue: number[] } | null {
  let best: { isRow: boolean; index: number; clue: number[] } | null = null;
  let bestUnk = Infinity;
  for (let r = 0; r < st.height; r++) {
    const u = unknownCountLine(grid, true, r, st.width, st.height);
    if (u > 0 && u < bestUnk) {
      bestUnk = u;
      best = { isRow: true, index: r, clue: st.rows[r] };
    }
  }
  for (let c = 0; c < st.width; c++) {
    const u = unknownCountLine(grid, false, c, st.width, st.height);
    if (u > 0 && u < bestUnk) {
      bestUnk = u;
      best = { isRow: false, index: c, clue: st.cols[c] };
    }
  }
  return best;
}

// ---------------------------------------------------------------------------
// Branch-line choice by fewest consistent placements (full scan, used at
// the root where it is called rarely). Lines with more than `cap`
// placements are skipped.
// ---------------------------------------------------------------------------
interface BranchLine {
  isRow: boolean;
  index: number;
  clue: number[];
  placements: PlacementSet;
}

function chooseBranchLine(grid: Int8Array, st: SolverState, cap: number): BranchLine | null {
  st.chooseCalls++;
  let best: BranchLine | null = null;
  const consider = (isRow: boolean, index: number, clue: number[]): void => {
    const line = readLine(grid, isRow, index, st.width, st.height);
    let unk = 0;
    for (let i = 0; i < line.length; i++) if (line[i] === UNKNOWN) unk++;
    if (unk === 0) return;
    const placements = enumeratePlacements(line, clue, cap);
    if (placements.starts.length <= 1 && !placements.truncated) return;
    if (placements.truncated) return;
    if (best === null || placements.starts.length < best.placements.starts.length) {
      best = { isRow, index, clue, placements };
    }
  };
  for (let r = 0; r < st.height; r++) consider(true, r, st.rows[r]);
  for (let c = 0; c < st.width; c++) consider(false, c, st.cols[c]);
  return best;
}

// Probe-and-merge: try every placement of the branch line with full
// propagation; discard placements that contradict; intersect the surviving
// grids into `grid`. `forcedCells` receives the flat indices of cells this
// forced. Returns: >= 0 cells forced, -1 every placement contradicted,
// -2 budget hit, -3 solved (grid now holds the solution).
function probeMerge(
  grid: Int8Array,
  st: SolverState,
  bl: BranchLine,
  forcedCells: number[],
): number {
  st.probes++;
  const survivors: Int8Array[] = [];
  for (const starts of bl.placements.starts) {
    const g2 = grid.slice();
    const changed = applyPlacement(g2, bl.isRow, bl.index, bl.clue, starts, st.width);
    const [rd, cd] = dirtyForCells(g2, st, changed);
    const res = propagate(g2, st, rd, cd);
    if (res === PROP_BAD) continue;
    if (res === PROP_BUDGET) return -2;
    if (res === PROP_SOLVED) {
      grid.set(g2);
      return -3;
    }
    survivors.push(g2);
  }
  if (survivors.length === 0) return -1;
  let forced = 0;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const v = survivors[0][i];
    if (v === UNKNOWN) continue;
    let all = true;
    for (let s = 1; s < survivors.length; s++) {
      if (survivors[s][i] !== v) {
        all = false;
        break;
      }
    }
    if (all) {
      grid[i] = v;
      forcedCells.push(i);
      forced++;
    }
  }
  return forced;
}

// Cell probing: for up to `maxCells` unknown cells (taken from the most
// constrained lines first), try both values with propagation; a value that
// contradicts fixes the cell to the other value. Returns cells forced, -1
// on contradiction of both values for a cell, -2 budget, -3 solved.
function probeCells(grid: Int8Array, st: SolverState, maxCells: number): number {
  // Candidate cells: unknowns of lines ordered by fewest unknowns.
  const lines: { isRow: boolean; index: number; unk: number }[] = [];
  for (let r = 0; r < st.height; r++) {
    const u = unknownCountLine(grid, true, r, st.width, st.height);
    if (u > 0) lines.push({ isRow: true, index: r, unk: u });
  }
  for (let c = 0; c < st.width; c++) {
    const u = unknownCountLine(grid, false, c, st.width, st.height);
    if (u > 0) lines.push({ isRow: false, index: c, unk: u });
  }
  lines.sort((a, b) => a.unk - b.unk || (a.isRow === b.isRow ? a.index - b.index : a.isRow ? -1 : 1));
  const candidates: number[] = [];
  const seen = new Uint8Array(grid.length);
  for (const ln of lines) {
    if (candidates.length >= maxCells) break;
    if (ln.isRow) {
      for (let c = 0; c < st.width && candidates.length < maxCells; c++) {
        const i = ln.index * st.width + c;
        if (grid[i] === UNKNOWN && !seen[i]) {
          seen[i] = 1;
          candidates.push(i);
        }
      }
    } else {
      for (let r = 0; r < st.height && candidates.length < maxCells; r++) {
        const i = r * st.width + ln.index;
        if (grid[i] === UNKNOWN && !seen[i]) {
          seen[i] = 1;
          candidates.push(i);
        }
      }
    }
  }

  let forced = 0;
  for (const idx of candidates) {
    if (grid[idx] !== UNKNOWN) continue;
    const r = (idx / st.width) | 0;
    const c = idx % st.width;
    let solvedBy: Int8Array | null = null;
    let badFilled = false;
    let badEmpty = false;
    for (const v of [FILLED, EMPTY]) {
      const g2 = grid.slice();
      g2[idx] = v;
      const rd = new Uint8Array(st.height);
      const cd = new Uint8Array(st.width);
      rd[r] = 1;
      cd[c] = 1;
      const res = propagate(g2, st, rd, cd);
      if (res === PROP_BAD) {
        if (v === FILLED) badFilled = true;
        else badEmpty = true;
      } else if (res === PROP_BUDGET) {
        return -2;
      } else if (res === PROP_SOLVED) {
        solvedBy = g2;
        break;
      }
    }
    if (solvedBy !== null) {
      grid.set(solvedBy);
      return -3;
    }
    if (badFilled && badEmpty) return -1;
    if (badFilled || badEmpty) {
      const v = badFilled ? EMPTY : FILLED;
      grid[idx] = v;
      forced++;
      const rd = new Uint8Array(st.height);
      const cd = new Uint8Array(st.width);
      rd[r] = 1;
      cd[c] = 1;
      const res = propagate(grid, st, rd, cd);
      if (res === PROP_BAD) return -1;
      if (res === PROP_BUDGET) return -2;
      if (res === PROP_SOLVED) return -3;
    }
  }
  return forced;
}

// Depth-first search. Returns 1 solved, 0 no solution under this branch,
// -1 budget exhausted.
function dfs(grid: Int8Array, st: SolverState, depth: number): number {
  st.dfsNodes++;
  if (depth > 600) return 0;
  const mc = mostConstrainedLine(grid, st);
  if (mc === null) return 1; // fully decided (propagation verified it)
  const line = readLine(grid, mc.isRow, mc.index, st.width, st.height);
  const placements = enumeratePlacements(line, mc.clue, 64);
  if (!placements.truncated && placements.starts.length > 1) {
    let order = placements.starts.map((_, i) => i);
    if (st.hint) {
      // Hint-guided order: placements agreeing with the local-search best
      // grid on the most cells first.
      const hint = st.hint;
      const agree = placements.starts.map((starts) => {
        const filledSet = new Uint8Array(line.length);
        for (let t = 0; t < mc.clue.length; t++) {
          for (let i = 0; i < mc.clue[t]; i++) filledSet[starts[t] + i] = 1;
        }
        let a = 0;
        for (let i = 0; i < line.length; i++) {
          const hv = mc.isRow ? hint[mc.index * st.width + i] : hint[i * st.width + mc.index];
          if ((filledSet[i] ? FILLED : EMPTY) === hv) a++;
        }
        return a;
      });
      order.sort((a, b) => agree[b] - agree[a] || a - b);
    }
    for (const oi of order) {
      const starts = placements.starts[oi];
      const g2 = grid.slice();
      const changed = applyPlacement(g2, mc.isRow, mc.index, mc.clue, starts, st.width);
      const [rd, cd] = dirtyForCells(g2, st, changed);
      const res = propagate(g2, st, rd, cd);
      if (res === PROP_BAD) continue;
      if (res === PROP_BUDGET) return -1;
      if (res === PROP_SOLVED) {
        grid.set(g2);
        return 1;
      }
      const r = dfs(g2, st, depth + 1);
      if (r === 1) {
        grid.set(g2);
        return 1;
      }
      if (r === -1) return -1;
    }
    return 0;
  }
  // Too many placements (or exactly one, which propagation would have
  // forced): branch on the first unknown cell of this line, filled first.
  let idx = -1;
  if (mc.isRow) {
    for (let c = 0; c < st.width; c++) {
      if (grid[mc.index * st.width + c] === UNKNOWN) {
        idx = mc.index * st.width + c;
        break;
      }
    }
  } else {
    for (let r = 0; r < st.height; r++) {
      if (grid[r * st.width + mc.index] === UNKNOWN) {
        idx = r * st.width + mc.index;
        break;
      }
    }
  }
  if (idx === -1) return 1;
  const hintV = st.hint ? st.hint[idx] : FILLED;
  const cellOrder = hintV === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of cellOrder) {
    const g2 = grid.slice();
    g2[idx] = v;
    const rd = new Uint8Array(st.height);
    const cd = new Uint8Array(st.width);
    rd[(idx / st.width) | 0] = 1;
    cd[idx % st.width] = 1;
    const res = propagate(g2, st, rd, cd);
    if (res === PROP_BAD) continue;
    if (res === PROP_BUDGET) return -1;
    if (res === PROP_SOLVED) {
      grid.set(g2);
      return 1;
    }
    const r = dfs(g2, st, depth + 1);
    if (r === 1) {
      grid.set(g2);
      return 1;
    }
    if (r === -1) return -1;
  }
  return 0;
}

function solvePuzzle(p: Puzzle, budget: number): {
  grid: Int8Array;
  solved: boolean;
  work: number;
  probes: number;
  dfsNodes: number;
  chooseCalls: number;
  propagateCalls: number;
} {
  const st: SolverState = {
    width: p.width,
    height: p.height,
    rows: p.rows,
    cols: p.cols,
    work: 0,
    budget,
    probes: 0,
    dfsNodes: 0,
    chooseCalls: 0,
    propagateCalls: 0,
    hint: null,
  };
  const done = (): { grid: Int8Array; solved: boolean; work: number; probes: number; dfsNodes: number; chooseCalls: number; propagateCalls: number } => ({
    grid,
    solved: false,
    work: st.work,
    probes: st.probes,
    dfsNodes: st.dfsNodes,
    chooseCalls: st.chooseCalls,
    propagateCalls: st.propagateCalls,
  });
  const grid = new Int8Array(p.width * p.height); // all UNKNOWN
  let res = propagate(grid, st, allRowsDirty(st), allColsDirty(st));
  if (process.env.MAKEFUN_DEBUG) {
    console.error(`${p.width}x${p.height}: unknowns after propagate=${countUnknown(grid)}`);
  }
  if (res === PROP_SOLVED) {
    const d = done();
    d.solved = true;
    return d;
  }
  if (res === PROP_BAD || res === PROP_BUDGET) return done();

  // Local search first: on these random planted puzzles the row/column
  // coordinate descent cracks even the 60-70 sets in a sweep or two, where
  // chronological DFS thrashes. Probing + DFS stay as the fallback.
  let ls = localSearch(p, grid, 80, p.width * 131 + p.height * 17 + 12345);
  if (process.env.MAKEFUN_DEBUG) {
    console.error(`local-search-1: solved=${ls.solved} sweeps=${ls.sweeps} bestCost=${ls.bestCost}`);
  }
  if (ls.solved) {
    grid.set(ls.grid);
    const d = done();
    d.solved = true;
    return d;
  }
  // Second run, longer and from a new seed, but only when the first run got
  // close: far-off large puzzles do not converge in a second run either.
  if (ls.bestCost <= 200) {
    ls = localSearch(p, grid, 160, p.width * 131 + p.height * 17 + 99991);
    if (process.env.MAKEFUN_DEBUG) {
      console.error(`local-search-2: solved=${ls.solved} sweeps=${ls.sweeps} bestCost=${ls.bestCost}`);
    }
    if (ls.solved) {
      grid.set(ls.grid);
      const d = done();
      d.solved = true;
      return d;
    }
  }
  // The local-search best grid guides DFS branch order from here on.
  st.hint = ls.grid;

  // Probe rounds + DFS, but only for small/medium puzzles: on the 60-70
  // sets chronological DFS burns the whole wall without ever solving.
  if (Math.max(p.width, p.height) <= 50) {
    for (let round = 0; round < 100; round++) {
      const bl = chooseBranchLine(grid, st, 24);
      if (bl !== null) {
        const forcedCells: number[] = [];
        const forced = probeMerge(grid, st, bl, forcedCells);
        if (forced === -3) {
          const d = done();
          d.solved = true;
          return d;
        }
        if (forced === -1 || forced === -2) break;
        if (forced > 0) {
          const [rd, cd] = dirtyForCells(grid, st, forcedCells);
          res = propagate(grid, st, rd, cd);
          if (res === PROP_SOLVED) {
            const d = done();
            d.solved = true;
            return d;
          }
          if (res === PROP_BAD || res === PROP_BUDGET) break;
          continue;
        }
      }
      const cellForced = probeCells(grid, st, 80);
      if (cellForced === -3) {
        const d = done();
        d.solved = true;
        return d;
      }
      if (cellForced === -1 || cellForced === -2) break;
      if (cellForced > 0) continue;
      // Nothing probed: branch.
      const r = dfs(grid, st, 0);
      if (r === 1) {
        const d = done();
        d.solved = true;
        return d;
      }
      break;
    }
  }

  // Best effort: the local-search grid (complete, valid format).
  grid.set(ls.grid);
  return done();
}

// ---------------------------------------------------------------------------
// Local search: coordinate descent over row placements.
// State: one valid placement per row (row clues always satisfied). Cost: sum
// over rows and columns of the minimum flips needed to satisfy each clue.
// Each sweep recomputes, for every column, the forced-fill / forced-empty
// flip costs per cell (forward/backward min-flip DP), then re-optimises every
// row with a min-cost placement DP against those column prices, then does the
// symmetric column phase. Deterministic: fixed-seed PRNG, step budgets only,
// never the clock.
// ---------------------------------------------------------------------------

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return (): number => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const INF32 = 1000000000;
const fwdF = new Int32Array((MAXN + 1) * (MAXN + 1));
const bwdF = new Int32Array((MAXN + 1) * (MAXN + 1));
const psF = new Int32Array(MAXN + 1);
const psE = new Int32Array(MAXN + 1);
const ffArr = new Int32Array(MAXN);
const feArr = new Int32Array(MAXN);
const rowG = new Int32Array((MAXN + 1) * (MAXN + 1));
const rowChoice = new Int8Array((MAXN + 1) * (MAXN + 1));

// Min-flip DP for one line: minimum flips to satisfy `clue` given current
// `cells`, plus per-cell forced costs (only when wantForced). Writes forced
// costs into ffArr/feArr (module scratch, valid until the next call).
function lineFlip(cells: Int8Array, clue: number[], wantForced: boolean): number {
  const n = cells.length;
  const k = clue.length;
  const W = MAXN + 1;
  psF[0] = 0;
  psE[0] = 0;
  for (let i = 0; i < n; i++) {
    psF[i + 1] = psF[i] + (cells[i] !== FILLED ? 1 : 0);
    psE[i + 1] = psE[i] + (cells[i] !== EMPTY ? 1 : 0);
  }
  for (let j = 0; j <= k; j++) {
    fwdF[j] = j === 0 ? 0 : INF32;
    bwdF[n * W + j] = j === k ? 0 : INF32;
  }
  for (let i = 1; i <= n; i++) {
    fwdF[i * W] = fwdF[(i - 1) * W] + (psE[i] - psE[i - 1]);
    for (let j = 1; j <= k; j++) {
      let best = fwdF[(i - 1) * W + j] + (psE[i] - psE[i - 1]);
      const s = i - clue[j - 1];
      if (s >= 0) {
        const pre = s === 0 ? (j === 1 ? 0 : INF32) : fwdF[(s - 1) * W + (j - 1)] + (psE[s] - psE[s - 1]);
        const cand = pre + (psF[i] - psF[s]);
        if (cand < best) best = cand;
      }
      fwdF[i * W + j] = best;
    }
  }
  for (let i = n - 1; i >= 0; i--) {
    for (let j = 0; j <= k; j++) {
      let best = (psE[i + 1] - psE[i]) + bwdF[(i + 1) * W + j];
      if (j < k) {
        const e = i + clue[j];
        if (e <= n) {
          const post = e === n ? (j === k - 1 ? 0 : INF32) : (psE[e + 1] - psE[e]) + bwdF[(e + 1) * W + (j + 1)];
          const cand = (psF[e] - psF[i]) + post;
          if (cand < best) best = cand;
        }
      }
      bwdF[i * W + j] = best;
    }
  }
  const minFlips = fwdF[n * W + k];
  if (!wantForced) return minFlips;
  for (let i = 0; i < n; i++) {
    let fe = INF32;
    for (let j = 0; j <= k; j++) {
      const cand = fwdF[i * W + j] + (psE[i + 1] - psE[i]) + bwdF[(i + 1) * W + j];
      if (cand < fe) fe = cand;
    }
    feArr[i] = fe;
    let ff = INF32;
    for (let j = 0; j < k; j++) {
      const b = clue[j];
      for (let s = i - b + 1; s <= i; s++) {
        if (s < 0 || s + b > n) continue;
        const pre = s === 0 ? (j === 0 ? 0 : INF32) : fwdF[(s - 1) * W + j] + (psE[s] - psE[s - 1]);
        if (pre >= INF32) continue;
        const e = s + b;
        const post = e === n ? (j === k - 1 ? 0 : INF32) : (psE[e + 1] - psE[e]) + bwdF[(e + 1) * W + (j + 1)];
        if (post >= INF32) continue;
        const cand = pre + (psF[e] - psF[s]) + post;
        if (cand < ff) ff = cand;
      }
    }
    ffArr[i] = ff;
  }
  return minFlips;
}

// Min-cost placement for one line: choose block starts minimising the sum of
// wF over filled cells plus wE over empty cells. Returns block starts.
function bestRowPlacement(clue: number[], wF: Int32Array, wE: Int32Array, n: number): number[] {
  const k = clue.length;
  const W = MAXN + 1;
  for (let j = 0; j <= k; j++) {
    rowG[j] = j === 0 ? 0 : INF32;
    rowChoice[j] = 0;
  }
  for (let i = 1; i <= n; i++) {
    rowG[i * W] = rowG[(i - 1) * W] + wE[i - 1];
    rowChoice[i * W] = 0;
    for (let j = 1; j <= k; j++) {
      let best = rowG[(i - 1) * W + j] + wE[i - 1];
      let ch = 0;
      const s = i - clue[j - 1];
      if (s >= 0) {
        const pre = s === 0 ? (j === 1 ? 0 : INF32) : rowG[(s - 1) * W + (j - 1)] + wE[s - 1];
        if (pre < INF32) {
          let sum = pre;
          for (let t = s; t < i; t++) sum += wF[t];
          if (sum < best) {
            best = sum;
            ch = 1;
          }
        }
      }
      rowG[i * W + j] = best;
      rowChoice[i * W + j] = ch;
    }
  }
  const starts: number[] = new Array<number>(k).fill(0);
  let i = n;
  let j = k;
  while (j > 0) {
    if (rowChoice[i * W + j] === 1) {
      const s = i - clue[j - 1];
      starts[j - 1] = s;
      i = s - 1;
      j--;
    } else {
      i--;
    }
    if (i < 0) break;
  }
  return starts;
}

function setRowFromPlacement(grid: Int8Array, r: number, W: number, clue: number[], starts: number[]): void {
  for (let c = 0; c < W; c++) grid[r * W + c] = EMPTY;
  for (let t = 0; t < clue.length; t++) {
    for (let i = 0; i < clue[t]; i++) grid[r * W + starts[t] + i] = FILLED;
  }
}

// Local search driver. `decided` marks cells forced by propagation (must be
// respected: they are entailed by the clues). Alternates row and column
// re-optimisation phases with batched Gauss-Seidel delta refreshes and
// iterated-local-search perturbations. Returns the best complete grid found
// and whether it satisfies every clue.
function localSearch(
  p: Puzzle,
  decided: Int8Array,
  maxSweeps: number,
  seedBase: number,
): { grid: Int8Array; solved: boolean; sweeps: number; bestCost: number } {
  const W = p.width;
  const H = p.height;
  const grid = new Int8Array(W * H);
  const colLine = new Int8Array(H);
  const rowLine = new Int8Array(W);
  const delta = new Int32Array(W * H);
  const wF = new Int32Array(Math.max(W, H));
  const wE = new Int32Array(Math.max(W, H));
  let bestGrid: Int8Array | null = null;
  let bestCost = Infinity;
  let sweeps = 0;

  const totalCost = (): number => {
    // Honest cost: rows AND columns. Either phase may break the other's
    // lines, so cost 0 must mean every clue is satisfied.
    let total = 0;
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) colLine[r] = grid[r * W + c];
      total += lineFlip(colLine, p.cols[c], false);
    }
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) rowLine[c] = grid[r * W + c];
      total += lineFlip(rowLine, p.rows[r], false);
    }
    return total;
  };

  const computeColDeltas = (): void => {
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) colLine[r] = grid[r * W + c];
      lineFlip(colLine, p.cols[c], true);
      for (let r = 0; r < H; r++) delta[r * W + c] = ffArr[r] - feArr[r];
    }
  };

  const computeRowDeltas = (): void => {
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) rowLine[c] = grid[r * W + c];
      lineFlip(rowLine, p.rows[r], true);
      for (let c = 0; c < W; c++) delta[r * W + c] = ffArr[c] - feArr[c];
    }
  };

  const reoptRow = (r: number): void => {
    for (let c = 0; c < W; c++) {
      const cur = grid[r * W + c];
      wF[c] = delta[r * W + c] * 1000 + (cur === FILLED ? 0 : 1);
      wE[c] = cur === EMPTY ? 0 : 1;
    }
    const starts = bestRowPlacement(p.rows[r], wF, wE, W);
    setRowFromPlacement(grid, r, W, p.rows[r], starts);
  };

  const reoptCol = (c: number): void => {
    for (let r = 0; r < H; r++) {
      const cur = grid[r * W + c];
      wF[r] = delta[r * W + c] * 1000 + (cur === FILLED ? 0 : 1);
      wE[r] = cur === EMPTY ? 0 : 1;
    }
    const starts = bestRowPlacement(p.cols[c], wF, wE, H);
    for (let r = 0; r < H; r++) grid[r * W + c] = EMPTY;
    for (let t = 0; t < p.cols[c].length; t++) {
      for (let i = 0; i < p.cols[c][t]; i++) grid[(starts[t] + i) * W + c] = FILLED;
    }
  };

  const randomPlaceRow = (r: number, rng: () => number): void => {
    for (let c = 0; c < W; c++) {
      const v = decided[r * W + c];
      if (v === FILLED) wF[c] = -1000000;
      else if (v === EMPTY) wF[c] = 1000000;
      else wF[c] = Math.floor(rng() * 101) - 50;
      wE[c] = 0;
    }
    const starts = bestRowPlacement(p.rows[r], wF, wE, W);
    setRowFromPlacement(grid, r, W, p.rows[r], starts);
  };

  const randomInit = (rng: () => number): void => {
    for (let r = 0; r < H; r++) randomPlaceRow(r, rng);
  };

  const maxRestarts = 40;
  for (let restart = 0; restart < maxRestarts && sweeps < maxSweeps; restart++) {
    const rng = mulberry32((seedBase + restart * 2654435761) >>> 0);
    randomInit(rng);
    let cost = totalCost();
    if (cost === 0) return { grid: grid.slice(), solved: true, sweeps, bestCost: 0 };
    if (cost < bestCost) {
      bestCost = cost;
      bestGrid = grid.slice();
    }
    let stale = 0;
    let perturbs = 0;
    while (sweeps < maxSweeps && stale < 12) {
      sweeps++;
      // Row phase: re-optimise every row against the column prices computed
      // once at the phase start (Jacobi); then the symmetric column phase.
      computeColDeltas();
      for (let r = 0; r < H; r++) reoptRow(r);
      computeRowDeltas();
      for (let c = 0; c < W; c++) reoptCol(c);
      const newCost = totalCost();
      if (newCost === 0) return { grid: grid.slice(), solved: true, sweeps, bestCost: 0 };
      if (newCost < cost) {
        cost = newCost;
        stale = 0;
        perturbs = 0;
        if (newCost < bestCost) {
          bestCost = newCost;
          bestGrid = grid.slice();
        }
      } else {
        stale++;
        if (stale >= 12) break;
        if (perturbs < 6) {
          perturbs++;
          stale = 0;
          const nPerturb = 4 + Math.floor(rng() * 5);
          for (let t = 0; t < nPerturb; t++) {
            randomPlaceRow(Math.floor(rng() * H), rng);
          }
          cost = totalCost();
          if (cost === 0) return { grid: grid.slice(), solved: true, sweeps, bestCost: 0 };
          if (cost < bestCost) {
            bestCost = cost;
            bestGrid = grid.slice();
          }
        }
      }
    }
  }
  return { grid: bestGrid ?? grid, solved: false, sweeps, bestCost };
}

// ---------------------------------------------------------------------------
// IO
// ---------------------------------------------------------------------------
function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s: string): number[] => {
    const t = s.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < height; r++) rows.push(clue(lines[1 + r] ?? '0'));
  for (let c = 0; c < width; c++) cols.push(clue(lines[1 + height + c] ?? '0'));
  return { width, height, rows, cols };
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    // Work budget scales with puzzle size; deterministic, never clock-based.
    const budget = 8000 + 8 * p.width * p.height;
    const { grid, solved, work, probes, dfsNodes, chooseCalls, propagateCalls } = solvePuzzle(p, budget);
    if (process.env.MAKEFUN_DEBUG) {
      console.error(
        `${id}: solved=${solved} work=${work} probes=${probes} dfsNodes=${dfsNodes} chooseCalls=${chooseCalls} propagateCalls=${propagateCalls} budget=${budget}`,
      );
    }
    const lines: string[] = [];
    for (let r = 0; r < p.height; r++) {
      let row = '';
      for (let c = 0; c < p.width; c++) {
        const v = grid[r * p.width + c];
        row += v === FILLED ? '#' : '.';
      }
      lines.push(row);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
