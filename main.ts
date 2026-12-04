// Nonogram solver v2: exact line DP + propagation + loopy belief propagation
// (BP) guided depth-first search.
//
// Why BP: on the big random puzzles line solving alone settles almost
// nothing (44x43: 18 of 1892 cells), so the search needs guidance from
// outside single lines. Loopy BP passes messages between each row and
// column factor; the marginals it converges to are usually near 0/1 and
// point at the planted grid, so branching on the most uncertain cell and
// trying its likelier value first walks almost straight to a solution.
//
// All work is budgeted by counts, never by the clock, so two runs write
// the same bytes. BP runs a fixed number of damped iterations, warm-started
// from the parent node's beliefs, so its result is a pure function of the
// grid state.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Grid values: -1 unknown, 0 empty, 1 filled.

// ---- scratch buffers, reused so the search loop allocates nothing ----
const MAXN = 72;
const fwd = new Float64Array((MAXN + 1) * (MAXN + 1));
const bwd = new Float64Array((MAXN + 1) * (MAXN + 2));
const fillBad = new Int32Array(MAXN + 1);
const empBad = new Int32Array(MAXN + 1);
const diff = new Float64Array(MAXN + 2);
const prodPref = new Float64Array(MAXN + 1);
const zeroPref = new Int32Array(MAXN + 1);
const propKnown = new Int8Array(MAXN);
const propForced = new Int8Array(MAXN);
const margLine = new Float64Array(MAXN);

// ---- puzzle parsing ----
function parsePuzzle(text: string) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.split(' ').map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    w: w as number,
    h: h as number,
    rows: lines.slice(1, 1 + h).map(clue),
    cols: lines.slice(1 + h, 1 + h + w).map(clue),
  };
}

// ---- exact line solve ----
// known: Int8Array length n of -1/0/1. forced: Int8Array length n, written
// with -1 unknown, 0 empty, 1 filled for every cell the line settles.
// Returns false when no placement fits the known cells (contradiction).
function solveLine(n: number, blocks: number[], known: Int8Array, forced: Int8Array): boolean {
  const k = blocks.length;
  const W = MAXN + 1;
  fillBad[0] = 0;
  empBad[0] = 0;
  for (let i = 0; i < n; i++) {
    fillBad[i + 1] = fillBad[i] + (known[i] === 0 ? 1 : 0);
    empBad[i + 1] = empBad[i] + (known[i] === 1 ? 1 : 0);
  }
  const fillOk = (a: number, b: number) => fillBad[b + 1] - fillBad[a] === 0;
  const empOk = (i: number) => known[i] !== 1;
  fwd[0] = 1;
  for (let i = 1; i <= n; i++) fwd[i] = empBad[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const L = blocks[j - 1]!;
    const base = j * W;
    const prev = (j - 1) * W;
    fwd[base] = 0;
    for (let i = 1; i <= n; i++) {
      let ok = fwd[base + i - 1] === 1 && empOk(i - 1);
      if (!ok && i - 1 - L >= 0) {
        const s = i - 1 - L;
        ok = fwd[prev + s] === 1 && fillOk(s, i - 2) && empOk(i - 1);
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  const W2 = MAXN + 2;
  for (let i = 0; i <= n; i++) bwd[k * W2 + i] = empBad[n] - empBad[i] === 0 ? 1 : 0;
  bwd[k * W2 + n] = 1;
  for (let j = k - 1; j >= 0; j--) {
    const L = blocks[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let ok = empOk(i) && bwd[base + i + 1] === 1;
      if (!ok && i + 1 + L <= n) {
        ok = fillOk(i + 1, i + L) && bwd[next + i + 1 + L] === 1 && empOk(i);
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  let solvable = fwd[k * W + n] === 1;
  if (!solvable && k > 0) {
    const L = blocks[k - 1]!;
    solvable = fwd[(k - 1) * W + n - L] === 1 && fillOk(n - L, n - 1);
  }
  if (!solvable) return false;
  const canEmpty = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (!empOk(i)) continue; // a known-filled cell can never be empty
    for (let j = 0; j <= k; j++) {
      const g = fwd[j * W + i] === 1 ||
        (j > 0 && i >= blocks[j - 1]! && fwd[(j - 1) * W + i - blocks[j - 1]!] === 1 && fillOk(i - blocks[j - 1]!, i - 1));
      if (!g) continue;
      const h = bwd[j * W2 + i + 1] === 1 ||
        (j < k && i + 1 + blocks[j]! <= n && fillOk(i + 1, i + blocks[j]!) && bwd[(j + 1) * W2 + i + 1 + blocks[j]!] === 1);
      if (h) { canEmpty[i] = 1; break; }
    }
  }
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const L = blocks[j]!;
    const fbase = j * W;
    const bbase = (j + 1) * W2;
    for (let s = 0; s + L <= n; s++) {
      if (fillOk(s, s + L - 1) && fwd[fbase + s] === 1 && bwd[bbase + s + L] === 1) {
        diff[s] += 1;
        diff[s + L] -= 1;
      }
    }
  }
  let cover = 0;
  for (let i = 0; i < n; i++) {
    cover += diff[i]!;
    const canFill = cover > 0;
    if (!canFill && !canEmpty[i]) return false;
    forced[i] = canFill ? (canEmpty[i] ? -1 : 1) : 0;
  }
  return true;
}

// ---- propagation ----
// grid: Int8Array h*w. Returns 'solved' | 'stuck' | 'bad'.
function propagate(grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][], init?: number[]): string {
  const lineKnown = propKnown;
  const lineForced = propForced;
  const queue: number[] = [];
  const inQ = new Uint8Array(h + w);
  const start = init ?? Array.from({ length: h + w }, (_, i) => i);
  for (const l of start) { queue.push(l); inQ[l] = 1; }
  let qi = 0;
  while (qi < queue.length) {
    const l = queue[qi++]!;
    inQ[l] = 0;
    const isRow = l < h;
    const n = isRow ? w : h;
    const blocks = isRow ? rows[l]! : cols[l - h]!;
    if (isRow) {
      for (let x = 0; x < w; x++) lineKnown[x] = grid[l * w + x]!;
    } else {
      const x = l - h;
      for (let y = 0; y < h; y++) lineKnown[y] = grid[y * w + x]!;
    }
    if (!solveLine(n, blocks, lineKnown, lineForced)) return 'bad';
    for (let i = 0; i < n; i++) {
      const v = lineForced[i]!;
      if (v === -1) continue;
      if (isRow) {
        const idx = l * w + i;
        if (grid[idx] === -1) {
          grid[idx] = v;
          const cl = h + i;
          if (!inQ[cl]) { queue.push(cl); inQ[cl] = 1; }
        }
      } else {
        const idx = i * w + (l - h);
        if (grid[idx] === -1) {
          grid[idx] = v;
          if (!inQ[i]) { queue.push(i); inQ[i] = 1; }
        }
      }
    }
  }
  for (let i = 0; i < w * h; i++) if (grid[i] === -1) return 'stuck';
  return 'solved';
}

// ---- weighted line marginals ----
// One line's factor, weighed by the incoming message wF per cell (the
// perpendicular factor's belief that the cell is filled, 0/1 when the cell
// is known). Writes each cell's marginal (fraction of placement weight
// that fills it) into out. Returns false when no placement has weight
// (contradiction). Linear space: block products come from prefix products
// of wF, so no log/exp is needed; wF is clamped to [0.01, 0.99] for
// unknown cells, keeping every product inside double range.
function lineMarginals(n: number, blocks: number[], known: Int8Array, wF: Float64Array, out: Float64Array): boolean {
  const k = blocks.length;
  const W = MAXN + 1;
  const W2 = MAXN + 2;
  const fw = fwd;
  const bw = bwd;
  prodPref[0] = 1;
  zeroPref[0] = 0;
  for (let i = 0; i < n; i++) {
    const wf = wF[i]!;
    zeroPref[i + 1] = zeroPref[i] + (wf === 0 ? 1 : 0);
    // reset the running product after a zero cell: without the reset every
    // later prefix product is 0 and a block product spanning the zero
    // divides 0 by 0. A product inside one zero-free segment stays > 0.
    prodPref[i + 1] = wf === 0 ? 1 : prodPref[i]! * wf;
  }
  const blockProd = (a: number, b: number) => {
    if (zeroPref[b + 1]! - zeroPref[a]! > 0) return 0;
    return prodPref[b + 1]! / prodPref[a]!;
  };
  const wE = (i: number) => 1 - wF[i]!;
  fw[0] = 1;
  for (let i = 1; i <= n; i++) fw[i] = fw[i - 1]! * wE(i - 1);
  for (let j = 1; j <= k; j++) {
    const L = blocks[j - 1]!;
    const base = j * W;
    const prev = (j - 1) * W;
    fw[base] = 0;
    for (let i = 1; i <= n; i++) {
      let v = fw[base + i - 1]! * wE(i - 1);
      if (i - 1 - L >= 0) v += fw[prev + i - 1 - L]! * blockProd(i - 1 - L, i - 2) * wE(i - 1);
      fw[base + i] = v;
    }
  }
  for (let i = 0; i <= n; i++) bw[k * W2 + i] = 0;
  bw[k * W2 + n] = 1;
  for (let i = n - 1; i >= 0; i--) bw[k * W2 + i] = wE(i) * bw[k * W2 + i + 1]!;
  for (let j = k - 1; j >= 0; j--) {
    const L = blocks[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    bw[base + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let v = wE(i) * bw[base + i + 1]!;
      if (i + 1 + L <= n) v += blockProd(i + 1, i + L) * bw[next + i + 1 + L]! * wE(i);
      bw[base + i] = v;
    }
  }
  const Z = fw[k * W + n]! + (k > 0 ? fw[(k - 1) * W + n - blocks[k - 1]!]! * blockProd(n - blocks[k - 1]!, n - 1) : 0);
  if (Z <= 0) return false;
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const L = blocks[j]!;
    const fbase = j * W;
    const bbase = (j + 1) * W2;
    for (let s = 0; s + L <= n; s++) {
      const wt = fw[fbase + s]! * blockProd(s, s + L - 1) * bw[bbase + s + L]!;
      if (wt > 0) { diff[s] += wt; diff[s + L] -= wt; }
    }
  }
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += diff[i]!;
    // Every placement fills cell i or leaves it empty, so the empty weight
    // is Z minus the filled weight: no second DP pass is needed.
    const emptyW = Z - run > 0 ? Z - run : 0;
    out[i] = run / (run + emptyW);
  }
  return true;
}

// ---- top-K placements of a line by BP weight (beam search) ----
// Weights come from the other direction's BP marginals. Known cells pin
// their value (impossible values get -INF). Returns up to K placements
// (Int8Array 0/1) in decreasing weight order. Beam search with a suffix-max
// (A*) priority explores the placement space broadly, unlike MAP +
// 1-deviation, which missed the true placement too often.
const NEG = -1e9;
function topPlacements(n: number, blocks: number[], known: Int8Array, wF: Float64Array, K: number, beamW: number): Int8Array[] {
  const lwF = new Float64Array(n);
  const lwE = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (known[i] === 1) { lwF[i] = 0; lwE[i] = NEG; }
    else if (known[i] === 0) { lwF[i] = NEG; lwE[i] = 0; }
    else {
      const p = Math.min(0.99, Math.max(0.01, wF[i]));
      lwF[i] = Math.log(p);
      lwE[i] = Math.log(1 - p);
    }
  }
  const pfF = new Float64Array(n + 1);
  const pfE = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) { pfF[i + 1] = pfF[i] + lwF[i]; pfE[i + 1] = pfE[i] + lwE[i]; }
  const rangeF = (a: number, b: number) => (b < a ? 0 : pfF[b + 1] - pfF[a]);
  const rangeE = (a: number, b: number) => (b < a ? 0 : pfE[b + 1] - pfE[a]);
  const k = blocks.length;
  const W = MAXN + 1;
  const suf = new Float64Array((k + 1) * W);
  for (let i = 0; i <= n; i++) suf[k * W + i] = i < n ? rangeE(i, n - 1) : 0;
  for (let j = k - 1; j >= 0; j--) {
    const L = blocks[j]!;
    for (let i = n; i >= 0; i--) {
      let best = NEG;
      if (i < n) best = lwE[i]! + suf[j * W + i + 1]!;
      if (i + L <= n) {
        const c = rangeF(i, i + L - 1) + (i + L < n ? lwE[i + L]! + suf[(j + 1) * W + i + L + 1]! : (j + 1 === k ? 0 : NEG));
        if (c > best) best = c;
      }
      suf[j * W + i] = best;
    }
    suf[j * W + n] = NEG;
  }
  type Beam = { score: number; nextPos: number; starts: number[]; prio: number };
  let beam: Beam[] = [{ score: 0, nextPos: 0, starts: [], prio: suf[0]! }];
  for (let j = 0; j < k; j++) {
    const L = blocks[j]!;
    const cands: Beam[] = [];
    for (const b of beam) {
      for (let st = b.nextPos; st + L <= n; st++) {
        const sc = b.score + rangeE(b.nextPos, st - 1) + rangeF(st, st + L - 1);
        const rem = st + L < n ? lwE[st + L]! + suf[(j + 1) * W + st + L + 1]! : (j + 1 === k ? 0 : NEG);
        const prio = sc + rem;
        if (prio <= NEG / 2) continue;
        cands.push({ score: sc, nextPos: st + L, starts: [...b.starts, st], prio });
      }
    }
    cands.sort((a, b) => b.prio - a.prio);
    beam = cands.slice(0, beamW);
    if (!beam.length) return [];
  }
  const results: { score: number; starts: number[] }[] = [];
  for (const b of beam) {
    const sc = b.score + rangeE(b.nextPos, n - 1);
    if (sc <= NEG / 2) continue;
    results.push({ score: sc, starts: b.starts });
  }
  results.sort((a, b) => b.score - a.score);
  return results.slice(0, K).map((r) => {
    const arr = new Int8Array(n).fill(0);
    r.starts.forEach((st, j) => { for (let t = st; t < st + blocks[j]!; t++) arr[t] = 1; });
    return arr;
  });
}

// ---- loopy belief propagation ----
// rowBel/colBel: per-cell beliefs from the row/column factors. One sweep
// recomputes every row from the column beliefs and every column from the
// row beliefs, damped; `iters` sweeps run, warm-started from the beliefs
// passed in. marg gets the combined marginal per cell. Returns false on
// contradiction. Known cells stay pinned at 0/1.
const BP_ITERS = 8;
const lineW = new Float64Array(MAXN);
const lineKnown2 = new Int8Array(MAXN);

function runBP(grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][], rowBel: Float64Array, colBel: Float64Array, marg: Float64Array, iters: number): boolean {
  const clamp = (v: number) => (v < 0.01 ? 0.01 : v > 0.99 ? 0.99 : v);
  for (let it = 0; it < iters; it++) {
    // rows from column beliefs
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const g = grid[y * w + x]!;
        lineKnown2[x] = g;
        lineW[x] = g === 1 ? 1 : g === 0 ? 0 : clamp(colBel[y * w + x]!);
      }
      if (!lineMarginals(w, rows[y]!, lineKnown2, lineW, margLine)) return false;
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        if (grid[idx] === -1) {
          const m = margLine[x]!;
          const wgt = lineW[x]!;
          const r1 = m / wgt;
          const r0 = (1 - m) / (1 - wgt);
          let r = r1 / (r1 + r0);
          r = r < 0.01 ? 0.01 : r > 0.99 ? 0.99 : r;
          rowBel[idx] = 0.5 * rowBel[idx]! + 0.5 * r;
        }
      }
    }
    // columns from row beliefs
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) {
        const g = grid[y * w + x]!;
        lineKnown2[y] = g;
        lineW[y] = g === 1 ? 1 : g === 0 ? 0 : clamp(rowBel[y * w + x]!);
      }
      if (!lineMarginals(h, cols[x]!, lineKnown2, lineW, margLine)) return false;
      for (let y = 0; y < h; y++) {
        const idx = y * w + x;
        if (grid[idx] === -1) {
          const m = margLine[y]!;
          const wgt = lineW[y]!;
          const r1 = m / wgt;
          const r0 = (1 - m) / (1 - wgt);
          let r = r1 / (r1 + r0);
          r = r < 0.01 ? 0.01 : r > 0.99 ? 0.99 : r;
          colBel[idx] = 0.5 * colBel[idx]! + 0.5 * r;
        }
      }
    }
  }
  for (let i = 0; i < w * h; i++) {
    if (grid[i] !== -1) { marg[i] = grid[i]!; continue; }
    const r = rowBel[i]!;
    const c = colBel[i]!;
    marg[i] = (r * c) / (r * c + (1 - r) * (1 - c));
  }
  return true;
}

// ---- probing ----
// Try every unknown cell both ways (with propagation); a value that
// contradicts is ruled out, forcing the other. Repeats until a full pass
// fixes nothing. `trialCap` bounds the work. Returns 'solved' | 'stuck' | 'bad'.
function probe(grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][], trialCap: number): string {
  let trials = 0;
  for (;;) {
    let changed = false;
    for (let idx = 0; idx < w * h; idx++) {
      if (grid[idx] !== -1) continue;
      const y = (idx / w) | 0;
      const x = idx % w;
      let ok0 = true;
      let ok1 = true;
      for (let t = 0; t < 2; t++) {
        const v = t;
        const g2 = grid.slice();
        g2[idx] = v;
        trials++;
        if (trials > trialCap) return 'stuck';
        const st = propagate(g2, w, h, rows, cols, [y, h + x]);
        if (st === 'bad') { if (v === 0) ok0 = false; else ok1 = false; }
        if (st === 'solved') {
          grid.set(g2);
          return 'solved';
        }
      }
      if (!ok0 && !ok1) return 'bad';
      if (!ok0 || !ok1) {
        grid[idx] = ok0 ? 0 : 1;
        const st = propagate(grid, w, h, rows, cols, [y, h + x]);
        if (st === 'bad') return 'bad';
        if (st === 'solved') return 'solved';
        changed = true;
      }
    }
    if (!changed) {
      for (let i = 0; i < w * h; i++) if (grid[i] === -1) return 'stuck';
      return 'solved';
    }
  }
}

// ---- depth-first search ----
const budget = { nodes: 0 };

function dfs(grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][], rowBel: Float64Array, colBel: Float64Array, marg: Float64Array, depth: number, init?: number[]): boolean {
  const st = propagate(grid, w, h, rows, cols, init);
  if (st === 'bad') return false;
  if (st === 'solved') return true;
  if (--budget.nodes < 0) return false;
  if (!runBP(grid, w, h, rows, cols, rowBel, colBel, marg, BP_ITERS)) return false;
  let bi = -1;
  let bd = 2;
  for (let i = 0; i < w * h; i++) {
    if (grid[i] === -1) {
      const d = Math.abs(marg[i]! - 0.5);
      if (d < bd) { bd = d; bi = i; }
    }
  }
  if (bi < 0) return false;
  const y = (bi / w) | 0;
  const x = bi % w;
  const rowKnown = new Int8Array(w);
  const rowW = new Float64Array(w);
  for (let i = 0; i < w; i++) { rowKnown[i] = grid[y * w + i]!; rowW[i] = marg[y * w + i]!; }
  const colKnown = new Int8Array(h);
  const colW = new Float64Array(h);
  for (let i = 0; i < h; i++) { colKnown[i] = grid[i * w + x]!; colW[i] = marg[i * w + x]!; }
  const rowTop = topPlacements(w, rows[y]!, rowKnown, rowW, 12, 64);
  const colTop = topPlacements(h, cols[x]!, colKnown, colW, 12, 64);
  if (!rowTop.length && !colTop.length) return false;
  const useRow = !!rowTop.length && (!colTop.length || rowTop.length <= colTop.length);
  const placements = useRow ? rowTop : colTop;
  for (const pl of placements) {
    const g2 = grid.slice();
    if (useRow) {
      for (let i = 0; i < w; i++) g2[y * w + i] = pl[i]!;
    } else {
      for (let i = 0; i < h; i++) g2[i * w + x] = pl[i]!;
    }
    const init2: number[] = useRow ? [y] : [h + x];
    if (useRow) { for (let i = 0; i < w; i++) init2.push(h + i); }
    else { for (let i = 0; i < h; i++) init2.push(i); }
    if (dfs(g2, w, h, rows, cols, rowBel, colBel, marg, depth + 1, init2)) {
      grid.set(g2);
      return true;
    }
  }
  return false;
}

// ---- minFlips cost (min Hamming distance of a line to a valid placement) ----
// DP over blocks; the gap cell before a block is enforced via dp[prev+gapIdx].
function minCostLine(n: number, blocks: number[], pat: Int8Array, off: number, stride: number): number {
  const k = blocks.length;
  const INF = 1e9;
  const dp = new Float64Array((k + 1) * (n + 1)).fill(INF);
  dp[0] = 0;
  for (let i = 1; i <= n; i++) dp[i] = dp[i - 1]! + (pat[off + (i - 1) * stride]! === 1 ? 1 : 0);
  for (let j = 1; j <= k; j++) {
    const L = blocks[j - 1]!;
    const base = j * (n + 1);
    const prev = (j - 1) * (n + 1);
    for (let i = 0; i <= n; i++) {
      let best = INF;
      if (i > 0) best = dp[base + i - 1]! + (pat[off + (i - 1) * stride]! === 1 ? 1 : 0);
      if (i >= L) {
        const gapIdx = i - L - 1;
        let c = gapIdx < 0 ? dp[prev]! : dp[prev + gapIdx]! + (pat[off + gapIdx * stride]! === 1 ? 1 : 0);
        for (let t = i - L; t < i; t++) c += pat[off + t * stride]! === 0 ? 1 : 0;
        if (c < best) best = c;
      }
      dp[base + i] = best;
    }
  }
  return dp[k * (n + 1) + n]!;
}
function lineOk2(n: number, blocks: number[], pat: Int8Array, off: number, stride: number): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < n; i++) {
    const v = pat[off + i * stride]!;
    if (v === 1) run++;
    else if (run > 0) {
      if (bi >= blocks.length || blocks[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= blocks.length || blocks[bi] !== run) return false;
    bi++;
  }
  return bi === blocks.length;
}
// Greedy hill-climbing on total minFlips cost; only scans cells in violated
// lines. Deterministic. Returns the cost.
function greedy(grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][]): number {
  const rowCost = new Float64Array(h);
  const colCost = new Float64Array(w);
  let cost = 0;
  for (let y = 0; y < h; y++) { rowCost[y] = minCostLine(w, rows[y]!, grid, y * w, 1); cost += rowCost[y]!; }
  for (let x = 0; x < w; x++) { colCost[x] = minCostLine(h, cols[x]!, grid, x, w); cost += colCost[x]!; }
  for (let iter = 0; iter < 100 && cost > 0; iter++) {
    let bestIdx = -1;
    let bestDelta = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (rowCost[y] === 0 && colCost[x] === 0) continue;
      const idx = y * w + x;
      grid[idx] = 1 - grid[idx]!;
      const nr = minCostLine(w, rows[y]!, grid, y * w, 1);
      const nc = minCostLine(h, cols[x]!, grid, x, w);
      grid[idx] = 1 - grid[idx]!;
      const delta = (nr + nc) - (rowCost[y]! + colCost[x]!);
      if (delta < bestDelta) { bestDelta = delta; bestIdx = idx; }
    }
    if (bestIdx < 0) break;
    grid[bestIdx] = 1 - grid[bestIdx]!;
    cost += bestDelta;
    const y = (bestIdx / w) | 0;
    const x = bestIdx % w;
    rowCost[y] = minCostLine(w, rows[y]!, grid, y * w, 1);
    colCost[x] = minCostLine(h, cols[x]!, grid, x, w);
  }
  return cost;
}
// Ruin-and-recreate: unassign a region, then propagate + a small
// first-unknown cell DFS to refill it. Returns true if solved.
let ruinNodes = 0;
function ruinDfs(grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][]): boolean {
  const st = propagate(grid, w, h, rows, cols);
  if (st === 'bad') return false;
  if (st === 'solved') return true;
  if (++ruinNodes > 80) return false;
  let bi = -1;
  for (let i = 0; i < w * h; i++) if (grid[i] === -1) { bi = i; break; }
  if (bi < 0) return false;
  for (const v of [1, 0]) {
    const g2 = grid.slice();
    g2[bi] = v;
    if (ruinDfs(g2, w, h, rows, cols)) { grid.set(g2); return true; }
    if (ruinNodes > 80) return false;
  }
  return false;
}
function ruinSolve(grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][]): boolean {
  // Violated rows/cols of the current (greedy) grid.
  const vRows: number[] = [];
  const vCols: number[] = [];
  for (let y = 0; y < h; y++) if (!lineOk2(w, rows[y]!, grid, y * w, 1)) vRows.push(y);
  for (let x = 0; x < w; x++) if (!lineOk2(h, cols[x]!, grid, x, w)) vCols.push(x);
  if (!vRows.length && !vCols.length) return true;
  const base = grid.slice();
  // Try widening ruins: violated rows fully + a band of columns around the
  // violated columns (and the symmetric version). Width grows 0,1,2,4,8.
  for (const widen of [0, 2, 4]) {
    // rows + column band
    {
      const g = base.slice();
      for (const y of vRows) for (let x = 0; x < w; x++) g[y * w + x] = -1;
      const lo = Math.max(0, Math.min(...vCols) - widen);
      const hi = Math.min(w - 1, Math.max(...vCols) + widen);
      for (let x = lo; x <= hi; x++) for (let y = 0; y < h; y++) g[y * w + x] = -1;
      ruinNodes = 0;
      if (ruinDfs(g, w, h, rows, cols)) { grid.set(g); return true; }
    }
    // columns + row band
    {
      const g = base.slice();
      for (const x of vCols) for (let y = 0; y < h; y++) g[y * w + x] = -1;
      const lo = Math.max(0, Math.min(...vRows) - widen);
      const hi = Math.min(h - 1, Math.max(...vRows) + widen);
      for (let y = lo; y <= hi; y++) for (let x = 0; x < w; x++) g[y * w + x] = -1;
      ruinNodes = 0;
      if (ruinDfs(g, w, h, rows, cols)) { grid.set(g); return true; }
    }
  }
  return false;
}

// ---- solve one puzzle ----
function solvePuzzle(p: { w: number; h: number; rows: number[][]; cols: number[][] }, nodeBudget: number): Int8Array {
  const { w, h, rows, cols } = p;
  const grid = new Int8Array(w * h).fill(-1);
  const marg = new Float64Array(w * h);
  const rowBel = new Float64Array(w * h).fill(0.5);
  const colBel = new Float64Array(w * h).fill(0.5);
  const st = propagate(grid, w, h, rows, cols);
  if (st === 'solved') return grid;
  // Probing collapses the 40-50 puzzles almost entirely (a few key cells
  // cascade through propagation) and costs little; cap its trials.
  const pst = probe(grid, w, h, rows, cols, 30000);
  if (pst === 'solved') return grid;
  if (pst === 'bad') return new Int8Array(w * h).fill(0);
  budget.nodes = nodeBudget;
  const ok = dfs(grid, w, h, rows, cols, rowBel, colBel, marg, 0);
  if (ok) return grid;

  // budget out: answer with the BP-best grid (valid format, may score 0)
  if (!runBP(grid, w, h, rows, cols, rowBel, colBel, marg, 30)) {
    return new Int8Array(w * h).fill(0);
  }
  const out = new Int8Array(w * h);
  for (let i = 0; i < w * h; i++) out[i] = grid[i] === -1 ? (marg[i]! >= 0.5 ? 1 : 0) : grid[i]!;
  // Ruin-and-recreate: the BP-argmax is only a few flips off; greedy gets
  // it closer, then ruining the violated lines (widening) lets propagation
  // + a small DFS refill the region correctly.
  greedy(out, w, h, rows, cols);
  if (ruinSolve(out, w, h, rows, cols)) return out;
  // Uncertainty ruin: unassign every cell BP is unsure about (|marg-0.5| <
  // threshold), then propagate + small DFS. Catches wrong cells that sit in
  // lines that happen to satisfy their clues.
  for (const th of [0.1, 0.2, 0.3]) {
    const g = out.slice();
    for (let i = 0; i < w * h; i++) if (Math.abs(marg[i]! - 0.5) < th) g[i] = -1;
    ruinNodes = 0;
    if (ruinDfs(g, w, h, rows, cols)) return g;
  }
  return out;
}

// ---- main ----
const ids = readdirSync(IN).sort();
const puzzles = ids.map((id) => ({ id, p: parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')) }));
// smallest first: cheap puzzles leave their work budget to the big ones
puzzles.sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h);
const TOTAL_NODES = 500;
const totalArea = puzzles.reduce((s, x) => s + x.p.w * x.p.h, 0);
for (const { id, p } of puzzles) {
  const share = Math.max(200, Math.floor((TOTAL_NODES * p.w * p.h) / totalArea));
  const grid = solvePuzzle(p, share);
  const lines: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let s = '';
    for (let x = 0; x < p.w; x++) s += grid[y * p.w + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
