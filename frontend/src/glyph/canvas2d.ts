import { readAlphas, drawAtlas, token, type FieldState, type Renderer } from "./atlas";
import { LENS_PUSH, LENS_R, QUAD } from "./constants";
import { glyphState, ringsAt, shimmerAt, type FrameInput } from "./frame";

/**
 * The Canvas 2D renderer (the fallback): stamps glyphs from a two-row atlas (ink, accent).
 * Its output matches the WebGL renderer. When only the lens moved it redraws just the box
 * around the old and new lens positions.
 *
 * @param target the canvas to draw on
 * @param state the field state
 * @return the renderer, or null when the canvas has no 2D context
 */
export function make2d(target: HTMLCanvasElement, state: FieldState): Renderer | null {
  let ctx: CanvasRenderingContext2D | null = null;
  try {
    ctx = target.getContext("2d");
  } catch {
    ctx = null;
  }
  if (!ctx) {
    return null;
  }
  const g = ctx;
  let atlas: HTMLCanvasElement | null = null;
  let cellPx = 0;

  /**
   * Draws the glyphs in columns c0..c1 and rows r0..r1.
   *
   * @param now the frame time (ms)
   * @param c0 first column
   * @param c1 last column
   * @param r0 first row
   * @param r1 last row
   * @param still true for a still frame
   */
  function drawRange(now: number, c0: number, c1: number, r0: number, r1: number, still: boolean): void {
    const grid = state.grid;
    if (!grid || !atlas) {
      return;
    }
    const input: FrameInput = {
      shimmer: shimmerAt(now, state.shimmerStart, still),
      lensOn: !still && state.lens.strength > 0.002,
      lensX: state.lens.x,
      lensY: state.lens.y,
      lensStrength: state.lens.strength,
      rings: ringsAt(state.rings, now, still),
      baseAlpha: state.baseAlpha,
      litAlpha: state.litAlpha,
    };
    const half = QUAD / 2;
    for (let r = r0; r <= r1; r += 1) {
      for (let c = c0; c <= c1; c += 1) {
        const i = r * grid.cols + c;
        const s = glyphState(grid.gx[i], grid.gy[i], grid.glyph[i], grid.alt[i], grid.phase[i], grid.calm[i], input);
        if (!s.visible) {
          continue;
        }
        g.globalAlpha = s.ink;
        g.drawImage(atlas, s.index * cellPx, 0, cellPx, cellPx, s.x - half, s.y - half, QUAD, QUAD);
        if (s.accent > 0) {
          g.globalAlpha = s.accent;
          g.drawImage(atlas, s.index * cellPx, cellPx, cellPx, cellPx, s.x - half, s.y - half, QUAD, QUAD);
        }
      }
    }
    g.globalAlpha = 1;
  }

  /**
   * Only the lens moved: redraws the box around where it was and where it is.
   *
   * @param now the frame time (ms)
   */
  function drawLensBox(now: number): void {
    const grid = state.grid;
    if (!grid) {
      return;
    }
    const { lens, w, h } = state;
    const pad = LENS_R + LENS_PUSH + grid.spacing;
    const left = Math.max(0, Math.min(lens.x, lens.drawnX) - pad);
    const top = Math.max(0, Math.min(lens.y, lens.drawnY) - pad);
    const right = Math.min(w, Math.max(lens.x, lens.drawnX) + pad);
    const bottom = Math.min(h, Math.max(lens.y, lens.drawnY) + pad);
    if (right <= left || bottom <= top) {
      return;
    }
    g.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
    g.save();
    g.beginPath();
    g.rect(left, top, right - left, bottom - top);
    g.clip();
    g.clearRect(left, top, right - left, bottom - top);
    const c0 = Math.max(0, Math.floor((left - grid.x0) / grid.spacing) - 1);
    const c1 = Math.min(grid.cols - 1, Math.ceil((right - grid.x0) / grid.spacing) + 1);
    const r0 = Math.max(0, Math.floor((top - grid.y0) / grid.spacing) - 1);
    const r1 = Math.min(grid.rows - 1, Math.ceil((bottom - grid.y0) / grid.spacing) + 1);
    drawRange(now, c0, c1, r0, r1, false);
    g.restore();
    state.stats.partial += 1;
  }

  const renderer: Renderer = {
    kind: "2d",
    grid() {
      if (cellPx !== Math.ceil(QUAD * state.dpr) || !atlas) {
        renderer.recolour();
      }
    },
    recolour() {
      cellPx = Math.ceil(QUAD * state.dpr);
      atlas = drawAtlas(cellPx, [token("--ink", "#1F1D1A"), token("--accent", "#B4532F")]);
      readAlphas(state);
    },
    draw(now, still, full) {
      if (!full && !still) {
        drawLensBox(now);
        return;
      }
      const grid = state.grid;
      g.setTransform(state.dpr, 0, 0, state.dpr, 0, 0);
      g.clearRect(0, 0, state.w, state.h);
      if (grid) {
        drawRange(now, 0, grid.cols - 1, 0, grid.rows - 1, still);
      }
      state.needsFull = false;
    },
    context() {
      return g;
    },
  };
  return renderer;
}
