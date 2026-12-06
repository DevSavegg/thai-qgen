import { describe, expect, it } from "vitest";
import { calmAt, calmBox, fillCalm, NO_CALM, smooth } from "./calm";
import { CALM_PAD, CELL, GLYPHS, LENS_R, MARKS, MAX_GLYPHS, MAX_RINGS, RING_MS, SHIMMER_MS } from "./constants";
import { easeLens, glyphState, idleLens, isBusy, ringReach, ringsAt, shimmerAt, type FrameInput } from "./frame";
import { forcedRenderer } from "./GlyphBackground";
import { gridSpacing, layoutGrid, seededRandom } from "./layout";

/** A frame with nothing moving. */
const STILL: FrameInput = {
  shimmer: 1,
  lensOn: false,
  lensX: 0,
  lensY: 0,
  lensStrength: 0,
  rings: [],
  baseAlpha: 0.07,
  litAlpha: 0.42,
};

describe("glyph constants", () => {
  it("has the 44 Thai consonants, then A-D, ? and a check", () => {
    expect(MARKS).toBe(44);
    expect(GLYPHS.slice(MARKS)).toEqual(["A", "B", "C", "D", "?", "✓"]);
  });
});

describe("layout", () => {
  it("keeps the smallest spacing on small screens", () => {
    expect(gridSpacing(375, 812)).toBe(CELL);
  });

  it("never holds more than MAX_GLYPHS glyphs", () => {
    for (const [w, h] of [
      [1440, 900],
      [1920, 1080],
      [2560, 1440],
      [3840, 2160],
    ]) {
      const grid = layoutGrid(w, h, seededRandom(1));
      expect(grid.gx.length).toBeLessThanOrEqual(MAX_GLYPHS);
      expect(grid.spacing).toBeGreaterThanOrEqual(CELL);
    }
  });

  it("centres the grid and starts every calm value at 1", () => {
    const grid = layoutGrid(1000, 600, seededRandom(7));
    const last = grid.gx.length - 1;
    expect(grid.gx[0] + grid.gx[last]).toBeCloseTo(1000, 3);
    expect(grid.gy[0] + grid.gy[last]).toBeCloseTo(600, 3);
    expect(Array.from(grid.calm).every((value) => value === 1)).toBe(true);
  });

  it("is deterministic for a seed, mostly Thai, with each neighbour the next glyph", () => {
    const one = layoutGrid(800, 600, seededRandom(42));
    const two = layoutGrid(800, 600, seededRandom(42));
    expect(Array.from(one.glyph)).toEqual(Array.from(two.glyph));
    const thai = Array.from(one.glyph).filter((g) => g < MARKS).length / one.glyph.length;
    expect(thai).toBeGreaterThan(0.75);
    expect(thai).toBeLessThan(0.9);
    one.glyph.forEach((g, i) => expect(one.alt[i]).toBe((g + 1) % GLYPHS.length));
  });
});

describe("calm zone", () => {
  const block = { left: 100, top: 100, width: 400, height: 200 };
  const field = { left: 0, top: 0, width: 1000, height: 800 };
  const box = calmBox(block, field);

  it("smoothstep is clamped and symmetric", () => {
    expect(smooth(-1)).toBe(0);
    expect(smooth(2)).toBe(1);
    expect(smooth(0.5)).toBe(0.5);
  });

  it("puts the block's centre and corners inside the zone", () => {
    expect(box.cx).toBe(300);
    expect(box.cy).toBe(200);
    expect(calmAt(300, 200, box)).toBe(0);
    expect(calmAt(100, 100, box)).toBe(0);
    expect(calmAt(500, 300, box)).toBe(0);
  });

  it("is fully visible well outside the padded zone and fades in between", () => {
    expect(calmAt(300, 200 + box.b + 200, box)).toBe(1);
    const edge = calmAt(300 + box.a + 10, 200, box);
    expect(edge).toBeGreaterThan(0);
    expect(edge).toBeLessThan(1);
    expect(box.a).toBeGreaterThan(200 + CALM_PAD);
  });

  it("without a calm block every glyph is visible", () => {
    const calm = new Float32Array(3);
    fillCalm(new Float32Array(3), new Float32Array(3), calm, NO_CALM);
    expect(Array.from(calm)).toEqual([1, 1, 1]);
  });
});

describe("frame state", () => {
  it("a still frame draws every glyph at the base alpha and hides calm ones", () => {
    const s = glyphState(10, 10, 3, 4, 0.5, 1, STILL);
    expect(s).toMatchObject({ visible: true, index: 3, x: 10, y: 10, accent: 0 });
    expect(s.ink).toBeCloseTo(0.07, 6);
    expect(glyphState(10, 10, 3, 4, 0.5, 0, STILL).visible).toBe(false);
  });

  it("the lens lights, swaps to the neighbour and pushes glyphs away", () => {
    const input = { ...STILL, lensOn: true, lensX: 0, lensY: 0, lensStrength: 1 };
    const near = glyphState(10, 0, 3, 4, 0, 1, input);
    expect(near.index).toBe(4);
    expect(near.x).toBeGreaterThan(10);
    expect(near.accent).toBeGreaterThan(0);
    const far = glyphState(LENS_R + 1, 0, 3, 4, 0, 1, input);
    expect(far.index).toBe(3);
    expect(far.accent).toBe(0);
  });

  it("rings grow with an ease-out cubic and fade, newest MAX_RINGS only", () => {
    const rings = Array.from({ length: MAX_RINGS + 2 }, (_, i) => ({ x: i, y: 0, t0: 0, max: 100 }));
    const now = ringsAt(rings, RING_MS / 2, false);
    expect(now).toHaveLength(MAX_RINGS);
    expect(now[0].x).toBe(2);
    expect(now[0].r).toBeCloseTo(87.5, 6);
    expect(ringsAt(rings, 0, true)).toEqual([]);
    expect(ringReach(0, 0, 3000, 3000)).toBe(900);
  });

  it("the shimmer runs SHIMMER_MS and a still frame skips it", () => {
    expect(shimmerAt(SHIMMER_MS / 2, 0, false)).toBe(0.5);
    expect(shimmerAt(0, 0, true)).toBe(1);
  });

  it("is busy only while something moves, and the lens settles", () => {
    const lens = idleLens();
    expect(isBusy(SHIMMER_MS + 1, 0, [], lens)).toBe(false);
    expect(isBusy(10, 0, [], lens)).toBe(true);
    lens.tx = 50;
    lens.ty = 50;
    lens.target = 1;
    lens.x = 0;
    lens.y = 0;
    expect(isBusy(SHIMMER_MS + 1, 0, [], lens)).toBe(true);
    for (let i = 0; i < 60; i += 1) {
      easeLens(lens);
    }
    expect(lens.strength).toBe(1);
    expect(isBusy(SHIMMER_MS + 1, 0, [], lens)).toBe(false);
  });

  it("?glyph=2d forces the Canvas 2D renderer", () => {
    expect(forcedRenderer("?glyph=2d")).toBe("2d");
    expect(forcedRenderer("?glyph=webgl")).toBeNull();
    expect(forcedRenderer("")).toBeNull();
  });
});
