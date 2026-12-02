import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const MAXN = 72;
const fwd = new Float64Array((MAXN + 1) * (MAXN + 1));
const bwd = new Float64Array((MAXN + 1) * (MAXN + 2));
const fillBad = new Int32Array(MAXN + 1);
const empBad = new Int32Array(MAXN + 1);
const diff = new Float64Array(MAXN + 2);
const prodPref = new Float64Array(MAXN + 1);
const zeroPref = new Int32Array(MAXN + 1);
const pK = new Int8Array(MAXN);
const pF = new Int8Array(MAXN);
const mL = new Float64Array(MAXN);
function PP(text: string) {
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
function SL(n: number, bl: number[], Kn: Int8Array, F: Int8Array): boolean {
  const k = bl.length;
  const W = MAXN + 1;
  fillBad[0] = 0;
  empBad[0] = 0;
  for (let i = 0; i < n; i++) {
    fillBad[i + 1] = fillBad[i] + (Kn[i] === 0 ? 1 : 0);
    empBad[i + 1] = empBad[i] + (Kn[i] === 1 ? 1 : 0);
  }
  const fillOk = (a: number, b: number) => fillBad[b + 1] - fillBad[a] === 0;
  const empOk = (i: number) => Kn[i] !== 1;
  fwd[0] = 1;
  for (let i = 1; i <= n; i++) fwd[i] = empBad[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const L = bl[j - 1]!;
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
    const L = bl[j]!;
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
    const L = bl[k - 1]!;
    solvable = fwd[(k - 1) * W + n - L] === 1 && fillOk(n - L, n - 1);
  }
  if (!solvable) return false;
  const canEmpty = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (!empOk(i)) continue; 
    for (let j = 0; j <= k; j++) {
      const g = fwd[j * W + i] === 1 ||
        (j > 0 && i >= bl[j - 1]! && fwd[(j - 1) * W + i - bl[j - 1]!] === 1 && fillOk(i - bl[j - 1]!, i - 1));
      if (!g) continue;
      const h = bwd[j * W2 + i + 1] === 1 ||
        (j < k && i + 1 + bl[j]! <= n && fillOk(i + 1, i + bl[j]!) && bwd[(j + 1) * W2 + i + 1 + bl[j]!] === 1);
      if (h) { canEmpty[i] = 1; break; }
    }
  }
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const L = bl[j]!;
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
    F[i] = canFill ? (canEmpty[i] ? -1 : 1) : 0;
  }
  return true;
}
function PG(grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][], init?: number[]): string {
  const lineKnown = pK;
  const lineForced = pF;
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
    const bl = isRow ? rows[l]! : cols[l - h]!;
    if (isRow) {
      for (let x = 0; x < w; x++) lineKnown[x] = grid[l * w + x]!;
    } else {
      const x = l - h;
      for (let y = 0; y < h; y++) lineKnown[y] = grid[y * w + x]!;
    }
    if (!SL(n, bl, lineKnown, lineForced)) return 'bad';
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
function LM(n: number, bl: number[], Kn: Int8Array, wF: Float64Array, out: Float64Array): boolean {
  const k = bl.length;
  const W = MAXN + 1;
  const W2 = MAXN + 2;
  const fw = fwd;
  const bw = bwd;
  prodPref[0] = 1;
  zeroPref[0] = 0;
  for (let i = 0; i < n; i++) {
    const wf = wF[i]!;
    zeroPref[i + 1] = zeroPref[i] + (wf === 0 ? 1 : 0);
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
    const L = bl[j - 1]!;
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
    const L = bl[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    bw[base + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let v = wE(i) * bw[base + i + 1]!;
      if (i + 1 + L <= n) v += blockProd(i + 1, i + L) * bw[next + i + 1 + L]! * wE(i);
      bw[base + i] = v;
    }
  }
  const Z = fw[k * W + n]! + (k > 0 ? fw[(k - 1) * W + n - bl[k - 1]!]! * blockProd(n - bl[k - 1]!, n - 1) : 0);
  if (Z <= 0) return false;
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const L = bl[j]!;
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
    const emptyW = Z - run > 0 ? Z - run : 0;
    out[i] = run / (run + emptyW);
  }
  return true;
}
const NEG = -1e9;
function TP(n: number, bl: number[], Kn: Int8Array, wF: Float64Array, K: number, beamW: number): Int8Array[] {
  const lwF = new Float64Array(n);
  const lwE = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (Kn[i] === 1) { lwF[i] = 0; lwE[i] = NEG; }
    else if (Kn[i] === 0) { lwF[i] = NEG; lwE[i] = 0; }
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
  const k = bl.length;
  const W = MAXN + 1;
  const suf = new Float64Array((k + 1) * W);
  for (let i = 0; i <= n; i++) suf[k * W + i] = i < n ? rangeE(i, n - 1) : 0;
  for (let j = k - 1; j >= 0; j--) {
    const L = bl[j]!;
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
    const L = bl[j]!;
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
    r.starts.forEach((st, j) => { for (let t = st; t < st + bl[j]!; t++) arr[t] = 1; });
    return arr;
  });
}
const BP_ITERS = 8;
const lW = new Float64Array(MAXN);
const lK = new Int8Array(MAXN);
function BP(grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][], RB: Float64Array, CB: Float64Array, M: Float64Array, iters: number): boolean {
  const clamp = (v: number) => (v < 0.01 ? 0.01 : v > 0.99 ? 0.99 : v);
  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const g = grid[y * w + x]!;
        lK[x] = g;
        lW[x] = g === 1 ? 1 : g === 0 ? 0 : clamp(CB[y * w + x]!);
      }
      if (!LM(w, rows[y]!, lK, lW, mL)) return false;
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        if (grid[idx] === -1) {
          const m = mL[x]!;
          const wgt = lW[x]!;
          const r1 = m / wgt;
          const r0 = (1 - m) / (1 - wgt);
          let r = r1 / (r1 + r0);
          r = r < 0.01 ? 0.01 : r > 0.99 ? 0.99 : r;
          RB[idx] = 0.5 * RB[idx]! + 0.5 * r;
        }
      }
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) {
        const g = grid[y * w + x]!;
        lK[y] = g;
        lW[y] = g === 1 ? 1 : g === 0 ? 0 : clamp(RB[y * w + x]!);
      }
      if (!LM(h, cols[x]!, lK, lW, mL)) return false;
      for (let y = 0; y < h; y++) {
        const idx = y * w + x;
        if (grid[idx] === -1) {
          const m = mL[y]!;
          const wgt = lW[y]!;
          const r1 = m / wgt;
          const r0 = (1 - m) / (1 - wgt);
          let r = r1 / (r1 + r0);
          r = r < 0.01 ? 0.01 : r > 0.99 ? 0.99 : r;
          CB[idx] = 0.5 * CB[idx]! + 0.5 * r;
        }
      }
    }
  }
  for (let i = 0; i < w * h; i++) {
    if (grid[i] !== -1) { M[i] = grid[i]!; continue; }
    const r = RB[i]!;
    const c = CB[i]!;
    M[i] = (r * c) / (r * c + (1 - r) * (1 - c));
  }
  return true;
}
function PR(grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][], trialCap: number): string {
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
        const st = PG(g2, w, h, rows, cols, [y, h + x]);
        if (st === 'bad') { if (v === 0) ok0 = false; else ok1 = false; }
        if (st === 'solved') {
          grid.set(g2);
          return 'solved';
        }
      }
      if (!ok0 && !ok1) return 'bad';
      if (!ok0 || !ok1) {
        grid[idx] = ok0 ? 0 : 1;
        const st = PG(grid, w, h, rows, cols, [y, h + x]);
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
const B = { nodes: 0 };
function DF(grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][], RB: Float64Array, CB: Float64Array, M: Float64Array, depth: number, init?: number[]): boolean {
  const st = PG(grid, w, h, rows, cols, init);
  if (st === 'bad') return false;
  if (st === 'solved') return true;
  if (--B.nodes < 0) return false;
  if (!BP(grid, w, h, rows, cols, RB, CB, M, BP_ITERS)) return false;
  let bi = -1;
  let bd = 2;
  for (let i = 0; i < w * h; i++) {
    if (grid[i] === -1) {
      const d = Math.abs(M[i]! - 0.5);
      if (d < bd) { bd = d; bi = i; }
    }
  }
  if (bi < 0) return false;
  const y = (bi / w) | 0;
  const x = bi % w;
  const RK = new Int8Array(w);
  const RW = new Float64Array(w);
  for (let i = 0; i < w; i++) { RK[i] = grid[y * w + i]!; RW[i] = M[y * w + i]!; }
  const CK = new Int8Array(h);
  const CW = new Float64Array(h);
  for (let i = 0; i < h; i++) { CK[i] = grid[i * w + x]!; CW[i] = M[i * w + x]!; }
  const RT = TP(w, rows[y]!, RK, RW, 12, 64);
  const CT = TP(h, cols[x]!, CK, CW, 12, 64);
  if (!RT.length && !CT.length) return false;
  const UR = !!RT.length && (!CT.length || RT.length <= CT.length);
  const P = UR ? RT : CT;
  for (const pl of P) {
    const g2 = grid.slice();
    if (UR) {
      for (let i = 0; i < w; i++) g2[y * w + i] = pl[i]!;
    } else {
      for (let i = 0; i < h; i++) g2[i * w + x] = pl[i]!;
    }
    const I2: number[] = UR ? [y] : [h + x];
    if (UR) { for (let i = 0; i < w; i++) I2.push(h + i); }
    else { for (let i = 0; i < h; i++) I2.push(i); }
    if (DF(g2, w, h, rows, cols, RB, CB, M, depth + 1, I2)) {
      grid.set(g2);
      return true;
    }
  }
  return false;
}
function MC(n: number, bl: number[], pat: Int8Array, off: number, stride: number): number {
  const k = bl.length;
  const INF = 1e9;
  const dp = new Float64Array((k + 1) * (n + 1)).fill(INF);
  dp[0] = 0;
  for (let i = 1; i <= n; i++) dp[i] = dp[i - 1]! + (pat[off + (i - 1) * stride]! === 1 ? 1 : 0);
  for (let j = 1; j <= k; j++) {
    const L = bl[j - 1]!;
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
function LO(n: number, bl: number[], pat: Int8Array, off: number, stride: number): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < n; i++) {
    const v = pat[off + i * stride]!;
    if (v === 1) run++;
    else if (run > 0) {
      if (bi >= bl.length || bl[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= bl.length || bl[bi] !== run) return false;
    bi++;
  }
  return bi === bl.length;
}
function GR(grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][]): number {
  const RC = new Float64Array(h);
  const CC = new Float64Array(w);
  let cost = 0;
  for (let y = 0; y < h; y++) { RC[y] = MC(w, rows[y]!, grid, y * w, 1); cost += RC[y]!; }
  for (let x = 0; x < w; x++) { CC[x] = MC(h, cols[x]!, grid, x, w); cost += CC[x]!; }
  for (let iter = 0; iter < 100 && cost > 0; iter++) {
    let BI = -1;
    let BD = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      if (RC[y] === 0 && CC[x] === 0) continue;
      const idx = y * w + x;
      grid[idx] = 1 - grid[idx]!;
      const nr = MC(w, rows[y]!, grid, y * w, 1);
      const nc = MC(h, cols[x]!, grid, x, w);
      grid[idx] = 1 - grid[idx]!;
      const delta = (nr + nc) - (RC[y]! + CC[x]!);
      if (delta < BD) { BD = delta; BI = idx; }
    }
    if (BI < 0) break;
    grid[BI] = 1 - grid[BI]!;
    cost += BD;
    const y = (BI / w) | 0;
    const x = BI % w;
    RC[y] = MC(w, rows[y]!, grid, y * w, 1);
    CC[x] = MC(h, cols[x]!, grid, x, w);
  }
  return cost;
}
let RN = 0;
function RD(grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][]): boolean {
  const st = PG(grid, w, h, rows, cols);
  if (st === 'bad') return false;
  if (st === 'solved') return true;
  if (++RN > 200) return false;
  let bi = -1;
  for (let i = 0; i < w * h; i++) if (grid[i] === -1) { bi = i; break; }
  if (bi < 0) return false;
  for (const v of [1, 0]) {
    const g2 = grid.slice();
    g2[bi] = v;
    if (RD(g2, w, h, rows, cols)) { grid.set(g2); return true; }
    if (RN > 200) return false;
  }
  return false;
}
function RS(grid: Int8Array, w: number, h: number, rows: number[][], cols: number[][]): boolean {
  const vRows: number[] = [];
  const vCols: number[] = [];
  for (let y = 0; y < h; y++) if (!LO(w, rows[y]!, grid, y * w, 1)) vRows.push(y);
  for (let x = 0; x < w; x++) if (!LO(h, cols[x]!, grid, x, w)) vCols.push(x);
  if (!vRows.length && !vCols.length) return true;
  const base = grid.slice();
  for (const widen of [0, 2, 4]) {
    {
      const g = base.slice();
      for (const y of vRows) for (let x = 0; x < w; x++) g[y * w + x] = -1;
      const lo = Math.max(0, Math.min(...vCols) - widen);
      const hi = Math.min(w - 1, Math.max(...vCols) + widen);
      for (let x = lo; x <= hi; x++) for (let y = 0; y < h; y++) g[y * w + x] = -1;
      RN = 0;
      if (RD(g, w, h, rows, cols)) { grid.set(g); return true; }
    }
    {
      const g = base.slice();
      for (const x of vCols) for (let y = 0; y < h; y++) g[y * w + x] = -1;
      const lo = Math.max(0, Math.min(...vRows) - widen);
      const hi = Math.min(h - 1, Math.max(...vRows) + widen);
      for (let y = lo; y <= hi; y++) for (let x = 0; x < w; x++) g[y * w + x] = -1;
      RN = 0;
      if (RD(g, w, h, rows, cols)) { grid.set(g); return true; }
    }
  }
  return false;
}
function SP(p: { w: number; h: number; rows: number[][]; cols: number[][] }, nodeBudget: number): Int8Array {
  const { w, h, rows, cols } = p;
  const grid = new Int8Array(w * h).fill(-1);
  const M = new Float64Array(w * h);
  const RB = new Float64Array(w * h).fill(0.5);
  const CB = new Float64Array(w * h).fill(0.5);
  const st = PG(grid, w, h, rows, cols);
  if (st === 'solved') return grid;
  const pst = PR(grid, w, h, rows, cols, 30000);
  if (pst === 'solved') return grid;
  if (pst === 'bad') return new Int8Array(w * h).fill(0);
  B.nodes = nodeBudget;
  const ok = DF(grid, w, h, rows, cols, RB, CB, M, 0);
  if (ok) return grid;
  if (!BP(grid, w, h, rows, cols, RB, CB, M, 30)) {
    return new Int8Array(w * h).fill(0);
  }
  const out = new Int8Array(w * h);
  for (let i = 0; i < w * h; i++) out[i] = grid[i] === -1 ? (M[i]! >= 0.5 ? 1 : 0) : grid[i]!;
  GR(out, w, h, rows, cols);
  if (RS(out, w, h, rows, cols)) return out;
  for (const th of [0.1, 0.2, 0.3]) {
    const g = out.slice();
    for (let i = 0; i < w * h; i++) if (Math.abs(M[i]! - 0.5) < th) g[i] = -1;
    RN = 0;
    if (RD(g, w, h, rows, cols)) return g;
  }
  return out;
}
const ids = readdirSync(IN).sort();
const puzzles = ids.map((id) => ({ id, p: PP(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8')) }));
puzzles.sort((a, b) => a.p.w * a.p.h - b.p.w * b.p.h);
const TOTAL_NODES = 500;
const totalArea = puzzles.reduce((s, x) => s + x.p.w * x.p.h, 0);
for (const { id, p } of puzzles) {
  const share = Math.max(200, Math.floor((TOTAL_NODES * p.w * p.h) / totalArea));
  const grid = SP(p, share);
  const lines: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let s = '';
    for (let x = 0; x < p.w; x++) s += grid[y * p.w + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), lines.join('\n') + '\n');
}