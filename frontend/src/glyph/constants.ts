/**
 * Constants of the glyph field behind every page: faint Thai consonants, the option letters
 * A-D, "?" and a check on a grid that covers the viewport. The budget they enforce: at most 30
 * frames a second, at most 1,500 glyphs, device pixel ratio capped at 1.5, no work while still.
 */

/** Smallest grid spacing in CSS px (larger screens space out further). */
export const CELL = 22;
/** The spacing grows so the field never holds more glyphs than this. */
export const MAX_GLYPHS = 1500;
/** Glyph font size at QUAD 24. */
export const FONT_PX = 13;
/** Each glyph is drawn in a QUAD x QUAD CSS px square. */
export const QUAD = 24;
/** Glyphs this close to the pointer brighten and move away (px). */
export const LENS_R = 120;
/** How far a glyph moves away from the pointer, at most (px). */
export const LENS_PUSH = 5;
/** One ripple's life (ms). */
export const RING_MS = 1200;
/** Half-width of a ripple's lit band (px). */
export const RING_W = 44;
/** Ripples alive at once. */
export const MAX_RINGS = 4;
/** The opening shimmer is over by then (ms). */
export const SHIMMER_MS = 1500;
/** Calm zone: the calm block's outline plus this (px). */
export const CALM_PAD = 48;
/** Glyphs fade back in over this distance outside the calm zone (px). */
export const CALM_FADE = 64;
/** Superellipse exponent: 2 is an ellipse, higher hugs the box closer. */
export const CALM_SQUARENESS = 8;
/** Shortest time between frames (ms), so at most 30 frames a second. */
export const FRAME_MS = 1000 / 30;
/** Highest device pixel ratio drawn. */
export const MAX_DPR = 1.5;
/** localStorage key of the Motion switch ("on" or "off"; absent means on). */
export const STORE_KEY = "qgen-motion";
/** Delay after the last resize before the grid is laid out again (ms). */
export const RESIZE_MS = 120;
/** Longest wait for the glyph font before starting anyway (ms). */
export const FONT_WAIT_MS = 800;

/** The 44 Thai consonants. */
export const THAI = "กขฃคฅฆงจฉชซฌญฎฏฐฑฒณดตถทธนบปผฝพฟภมยรลวศษสหฬอฮ";
/** Every glyph: the consonants, then A, B, C, D, "?" and a check. */
export const GLYPHS: readonly string[] = [...Array.from(THAI), "A", "B", "C", "D", "?", "✓"];
/** Index of "A": the non-Thai glyphs follow. */
export const MARKS = Array.from(THAI).length;
/** Font stack the atlas is drawn in (weight 500). */
export const GLYPH_FONT = '"IBM Plex Sans Thai", "Segoe UI", "Leelawadee UI", sans-serif';

/** Rings never start from these: controls, panels, cards and menus. */
export const QUIET_TARGETS =
  "a, button, input, label, select, textarea, summary, dialog, .sidebar, .topbar, .panel, .glass, " +
  ".menu-panel, .toast, [data-quiet]";
