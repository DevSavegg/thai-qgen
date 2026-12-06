import { CELL, GLYPHS, MARKS, MAX_GLYPHS } from "./constants";

/** A source of random numbers in [0, 1); tests pass a seeded one. */
export type Random = () => number;

/** The glyph grid: positions and per-glyph data in typed arrays. */
export interface Grid {
  spacing: number;
  cols: number;
  rows: number;
  x0: number;
  y0: number;
  gx: Float32Array;
  gy: Float32Array;
  /** How visible each glyph may be (the calm zone), 0..1. */
  calm: Float32Array;
  /** Shimmer stagger, 0..1. */
  phase: Float32Array;
  /** Glyph index into GLYPHS. */
  glyph: Uint8Array;
  /** The neighbouring glyph, shown while lit. */
  alt: Uint8Array;
}

/**
 * @param w canvas width (CSS px)
 * @param h canvas height (CSS px)
 * @return the grid spacing: at least CELL, grown in half pixels until the grid holds at most
 *         MAX_GLYPHS glyphs
 */
export function gridSpacing(w: number, h: number): number {
  let spacing = Math.max(CELL, Math.sqrt((w * h) / MAX_GLYPHS));
  while ((Math.floor(w / spacing) + 1) * (Math.floor(h / spacing) + 1) > MAX_GLYPHS) {
    spacing += 0.5;
  }
  return spacing;
}

/**
 * Lays the glyph grid out, centred in the canvas, with new random glyphs: mostly Thai
 * consonants, about one in six is A-D, "?" or the check.
 *
 * @param w canvas width (CSS px, at least 1)
 * @param h canvas height (CSS px, at least 1)
 * @param random the random source
 * @return the grid; every calm value starts at 1
 */
export function layoutGrid(w: number, h: number, random: Random = Math.random): Grid {
  const spacing = gridSpacing(w, h);
  const cols = Math.floor(w / spacing) + 1;
  const rows = Math.floor(h / spacing) + 1;
  const x0 = (w - (cols - 1) * spacing) / 2;
  const y0 = (h - (rows - 1) * spacing) / 2;
  const n = cols * rows;
  const grid: Grid = {
    spacing,
    cols,
    rows,
    x0,
    y0,
    gx: new Float32Array(n),
    gy: new Float32Array(n),
    calm: new Float32Array(n).fill(1),
    phase: new Float32Array(n),
    glyph: new Uint8Array(n),
    alt: new Uint8Array(n),
  };
  for (let r = 0; r < rows; r += 1) {
    for (let c = 0; c < cols; c += 1) {
      const i = r * cols + c;
      grid.gx[i] = x0 + c * spacing;
      grid.gy[i] = y0 + r * spacing;
      grid.glyph[i] =
        random() < 0.83 ? Math.floor(random() * MARKS) : MARKS + Math.floor(random() * (GLYPHS.length - MARKS));
      grid.alt[i] = (grid.glyph[i] + 1) % GLYPHS.length;
      grid.phase[i] = random();
    }
  }
  return grid;
}

/**
 * @param seed any integer
 * @return a small deterministic random source (mulberry32), for tests and debugging
 */
export function seededRandom(seed: number): Random {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
