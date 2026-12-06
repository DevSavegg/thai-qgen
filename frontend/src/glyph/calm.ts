import { CALM_FADE, CALM_PAD, CALM_SQUARENESS } from "./constants";

/**
 * The calm zone: a superellipse around the calm block (the composer, the sign-in card, the
 * practice page) plus CALM_PAD, inside which glyphs fade to nothing, so nothing moves behind
 * what people read or type.
 */
export interface CalmBox {
  /** False when the page has no calm block: every glyph is fully visible. */
  on: boolean;
  cx: number;
  cy: number;
  /** Horizontal semi-axis (px). */
  a: number;
  /** Vertical semi-axis (px). */
  b: number;
  /** CALM_FADE relative to the smaller semi-axis. */
  fade: number;
}

/** A rectangle in viewport coordinates. */
export interface Rect {
  left: number;
  top: number;
  width: number;
  height: number;
}

/** The calm box when a page has no calm block. */
export const NO_CALM: CalmBox = { on: false, cx: 0, cy: 0, a: 1, b: 1, fade: 1 };

/**
 * @param t a value to ease
 * @return smoothstep of t clamped to 0..1
 */
export function smooth(t: number): number {
  return t <= 0 ? 0 : t >= 1 ? 1 : t * t * (3 - 2 * t);
}

/**
 * @param block the calm block's rectangle
 * @param field the canvas rectangle
 * @return the superellipse that puts the block's corners on its edge, padded by CALM_PAD
 */
export function calmBox(block: Rect, field: Rect): CalmBox {
  // 2^(1/n) puts the box's corners on the superellipse (so they are calm too); then the padding.
  const corner = Math.pow(2, 1 / CALM_SQUARENESS);
  const a = (block.width / 2) * corner + CALM_PAD;
  const b = (block.height / 2) * corner + CALM_PAD;
  return {
    on: true,
    cx: block.left + block.width / 2 - field.left,
    cy: block.top + block.height / 2 - field.top,
    a,
    b,
    fade: CALM_FADE / Math.min(a, b),
  };
}

/**
 * @param x a glyph's x (px, canvas coordinates)
 * @param y a glyph's y
 * @param box the calm zone
 * @return how visible the glyph may be: 0 inside the zone, 1 well outside it
 */
export function calmAt(x: number, y: number, box: CalmBox): number {
  if (!box.on) {
    return 1;
  }
  const u = Math.abs(x - box.cx) / box.a;
  const v = Math.abs(y - box.cy) / box.b;
  const r = Math.pow(Math.pow(u, CALM_SQUARENESS) + Math.pow(v, CALM_SQUARENESS), 1 / CALM_SQUARENESS);
  return smooth((r - 1) / box.fade);
}

/**
 * Fills each glyph's calm value.
 *
 * @param gx glyph x positions
 * @param gy glyph y positions
 * @param calm the array to fill
 * @param box the calm zone
 */
export function fillCalm(gx: Float32Array, gy: Float32Array, calm: Float32Array, box: CalmBox): void {
  if (!box.on) {
    calm.fill(1);
    return;
  }
  for (let i = 0; i < gx.length; i += 1) {
    calm[i] = calmAt(gx[i], gy[i], box);
  }
}
