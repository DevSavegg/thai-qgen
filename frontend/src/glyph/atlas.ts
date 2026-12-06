import { NO_CALM, type CalmBox } from "./calm";
import { FONT_PX, GLYPH_FONT, GLYPHS, QUAD } from "./constants";
import { idleLens, type Lens, type Ring } from "./frame";
import type { Grid } from "./layout";

/** Frame cost counters behind qgenGlyphField.stats(). */
export interface FrameStats {
  frames: number;
  totalMs: number;
  maxMs: number;
  partial: number;
  last: number[];
  fallbacks: number;
}

/** The field's mutable state, shared by the loop and the renderers. */
export interface FieldState {
  canvas: HTMLCanvasElement;
  w: number;
  h: number;
  dpr: number;
  grid: Grid | null;
  calmBox: CalmBox;
  baseAlpha: number;
  litAlpha: number;
  shimmerStart: number;
  lens: Lens;
  rings: Ring[];
  /** The calm zone or the colours changed: the next frame redraws everything. */
  needsFull: boolean;
  stats: FrameStats;
}

/** A way of drawing the field. */
export interface Renderer {
  kind: "webgl" | "2d";
  /** The grid changed (layout): upload it, rebuild the atlas if the pixel ratio changed. */
  grid(): void;
  /** The theme changed: new colours and alphas. */
  recolour(): void;
  /**
   * @param now the frame time (ms)
   * @param still true for a still frame (no shimmer, lens or rings)
   * @param full false when only the lens moved (the 2D renderer then redraws its box only)
   */
  draw(now: number, still: boolean, full: boolean): void;
  /** @return the drawing context, for checks in the console */
  context(): unknown;
}

/**
 * @param canvas the canvas the field draws on
 * @return a fresh state with no grid yet
 */
export function newFieldState(canvas: HTMLCanvasElement): FieldState {
  return {
    canvas,
    w: 0,
    h: 0,
    dpr: 1,
    grid: null,
    calmBox: { ...NO_CALM },
    baseAlpha: 0.07,
    litAlpha: 0.42,
    shimmerStart: -1e9,
    lens: idleLens(),
    rings: [],
    needsFull: true,
    stats: { frames: 0, totalMs: 0, maxMs: 0, partial: 0, last: [], fallbacks: 0 },
  };
}

/**
 * @param name a CSS custom property on :root
 * @param fallback the value to use when it is unset
 * @return its computed value, trimmed
 */
export function token(name: string, fallback: string): string {
  const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return value || fallback;
}

/**
 * Reads the field's base and lit opacity tokens into the state.
 *
 * @param state the field state
 */
export function readAlphas(state: FieldState): void {
  state.baseAlpha = parseFloat(token("--glyph-alpha", "0.07")) || 0.07;
  state.litAlpha = parseFloat(token("--glyph-lit-alpha", "0.42")) || 0.42;
}

/**
 * @param colour any CSS colour
 * @return its red, green and blue as 0..1, read through a 1 x 1 canvas
 */
export function rgb(colour: string): [number, number, number] {
  const probe = document.createElement("canvas");
  probe.width = 1;
  probe.height = 1;
  const p = probe.getContext("2d");
  if (!p) {
    return [0, 0, 0];
  }
  p.fillStyle = "#000";
  p.fillStyle = colour;
  p.fillRect(0, 0, 1, 1);
  const d = p.getImageData(0, 0, 1, 1).data;
  return [d[0] / 255, d[1] / 255, d[2] / 255];
}

/**
 * Draws each glyph once per colour into strips; the renderers stamp copies of its cells.
 *
 * @param cellPx one glyph cell's size in device pixels
 * @param colours the fill colour of each strip, drawn one under the other
 * @return the atlas canvas
 */
export function drawAtlas(cellPx: number, colours: string[]): HTMLCanvasElement {
  const atlas = document.createElement("canvas");
  atlas.width = GLYPHS.length * cellPx;
  atlas.height = colours.length * cellPx;
  const a = atlas.getContext("2d");
  if (!a) {
    return atlas;
  }
  a.font = `500 ${Math.round(FONT_PX * (cellPx / QUAD))}px ${GLYPH_FONT}`;
  a.textAlign = "center";
  a.textBaseline = "middle";
  colours.forEach((colour, row) => {
    a.fillStyle = colour;
    GLYPHS.forEach((ch, i) => a.fillText(ch, i * cellPx + cellPx / 2, row * cellPx + cellPx / 2 + cellPx / QUAD));
  });
  return atlas;
}
