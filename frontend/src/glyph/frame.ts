import { smooth } from "./calm";
import { LENS_PUSH, LENS_R, MAX_RINGS, RING_MS, RING_W, SHIMMER_MS } from "./constants";

/** The pointer lens: eased toward the pointer, strength 0 (off) to 1 (on). */
export interface Lens {
  x: number;
  y: number;
  tx: number;
  ty: number;
  strength: number;
  target: number;
  drawnX: number;
  drawnY: number;
}

/** A ripple started by a click on the background. */
export interface Ring {
  x: number;
  y: number;
  t0: number;
  /** Radius it grows to (px). */
  max: number;
}

/** A ripple at one moment. */
export interface RingNow {
  x: number;
  y: number;
  r: number;
  fade: number;
}

/** Everything one frame needs besides the grid. */
export interface FrameInput {
  /** The opening shimmer's progress, 0..1 (1 when over or for a still frame). */
  shimmer: number;
  /** True when the lens draws (motion on and strength above 0.002). */
  lensOn: boolean;
  lensX: number;
  lensY: number;
  lensStrength: number;
  rings: RingNow[];
  baseAlpha: number;
  litAlpha: number;
}

/** One glyph's drawing state in a frame. */
export interface GlyphState {
  /** False when the calm zone hides it. */
  visible: boolean;
  /** Which glyph to stamp (the neighbour while lit above 0.35). */
  index: number;
  /** Centre after the lens push. */
  x: number;
  y: number;
  /** Opacity of the ink layer. */
  ink: number;
  /** Opacity of the accent layer drawn over it (0 for none). */
  accent: number;
  /** The light level before it became opacities. */
  lit: number;
}

/** @return a lens that is off and out of sight */
export function idleLens(): Lens {
  return { x: -1e4, y: -1e4, tx: -1e4, ty: -1e4, strength: 0, target: 0, drawnX: -1e4, drawnY: -1e4 };
}

/**
 * @param rings the live ripples
 * @param now the frame time (ms)
 * @param still true for a still frame (no rings)
 * @return each ripple's centre, radius (ease-out cubic) and fade at that time
 */
export function ringsAt(rings: Ring[], now: number, still: boolean): RingNow[] {
  if (still) {
    return [];
  }
  return rings.slice(-MAX_RINGS).map((ring) => {
    const t = Math.min(1, (now - ring.t0) / RING_MS);
    return { x: ring.x, y: ring.y, r: ring.max * (1 - Math.pow(1 - t, 3)), fade: Math.pow(1 - t, 1.5) };
  });
}

/**
 * @param now the frame time (ms)
 * @param shimmerStart when the opening shimmer began (ms)
 * @param still true for a still frame
 * @return the shimmer's progress, 1 when it is over
 */
export function shimmerAt(now: number, shimmerStart: number, still: boolean): number {
  return still ? 1 : (now - shimmerStart) / SHIMMER_MS;
}

/**
 * One glyph's state for a frame: the shimmer fades it in, the lens and rings light it (the lens
 * also pushes it away), and the calm zone scales everything down. Both renderers draw exactly
 * this (the WebGL vertex shader computes the same formulas).
 *
 * @param gx the glyph's grid x
 * @param gy the glyph's grid y
 * @param glyph its glyph index
 * @param alt its neighbour index
 * @param phase its shimmer stagger
 * @param quiet its calm value
 * @param input the frame's shimmer, lens, rings and alphas
 * @return what to draw
 */
export function glyphState(
  gx: number,
  gy: number,
  glyph: number,
  alt: number,
  phase: number,
  quiet: number,
  input: FrameInput,
): GlyphState {
  if (quiet <= 0.001) {
    return { visible: false, index: glyph, x: gx, y: gy, ink: 0, accent: 0, lit: 0 };
  }
  let alpha = input.baseAlpha;
  let lit = 0;
  let ox = 0;
  let oy = 0;
  if (input.shimmer < 1) {
    const appear = smooth(input.shimmer * 1.6 - phase * 0.6);
    alpha = input.baseAlpha * (appear + 0.9 * Math.sin(Math.PI * appear));
    if (appear > 0.2 && appear < 0.7) {
      lit = 0.25 * Math.sin(Math.PI * appear);
    }
  }
  if (input.lensOn) {
    const dx = gx - input.lensX;
    const dy = gy - input.lensY;
    const d2 = dx * dx + dy * dy;
    if (d2 < LENS_R * LENS_R) {
      const d = Math.sqrt(d2) || 1;
      const f = smooth(1 - d / LENS_R) * input.lensStrength;
      lit = Math.max(lit, f);
      ox = (dx / d) * LENS_PUSH * f;
      oy = (dy / d) * LENS_PUSH * f;
    }
  }
  for (const ring of input.rings) {
    const dx = gx - ring.x;
    const dy = gy - ring.y;
    const off = Math.abs(Math.sqrt(dx * dx + dy * dy) - ring.r);
    if (off < RING_W) {
      const g = 1 - off / RING_W;
      lit = Math.max(lit, g * g * ring.fade);
    }
  }
  lit *= quiet;
  alpha *= quiet;
  return {
    visible: true,
    index: lit > 0.35 ? alt : glyph,
    x: gx + ox * quiet,
    y: gy + oy * quiet,
    ink: Math.min(1, alpha + lit * input.baseAlpha),
    accent: lit > 0.02 ? lit * input.litAlpha : 0,
    lit,
  };
}

/**
 * Eases the lens one frame toward its target position and strength (snaps the strength when
 * within 0.01).
 *
 * @param lens the lens, changed in place
 */
export function easeLens(lens: Lens): void {
  lens.x += (lens.tx - lens.x) * 0.38;
  lens.y += (lens.ty - lens.y) * 0.38;
  lens.strength += (lens.target - lens.strength) * 0.25;
  if (Math.abs(lens.strength - lens.target) < 0.01) {
    lens.strength = lens.target;
  }
}

/**
 * @param now the current time (ms)
 * @param shimmerStart when the shimmer began (ms)
 * @param rings the live ripples
 * @param lens the lens
 * @return true while something still moves (shimmer, ripples, or a lens not yet settled)
 */
export function isBusy(now: number, shimmerStart: number, rings: Ring[], lens: Lens): boolean {
  return (
    now - shimmerStart < SHIMMER_MS ||
    rings.length > 0 ||
    Math.abs(lens.strength - lens.target) > 0.01 ||
    Math.abs(lens.x - lens.tx) > 0.4 ||
    Math.abs(lens.y - lens.ty) > 0.4
  );
}

/**
 * @param x click x on the canvas
 * @param y click y on the canvas
 * @param w canvas width
 * @param h canvas height
 * @return how far a ripple from there grows: to the farthest corner, at most 900 px
 */
export function ringReach(x: number, y: number, w: number, h: number): number {
  const far = Math.max(Math.hypot(x, y), Math.hypot(w - x, y), Math.hypot(x, h - y), Math.hypot(w - x, h - y));
  return Math.min(far, 900);
}
