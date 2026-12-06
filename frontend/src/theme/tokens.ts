/**
 * Design tokens as data, for code that needs real values (the MUI theme needs concrete colours
 * for alpha()). The source of truth for the browser is src/styles/tokens.css; tokens.test.ts
 * parses that file and asserts every value here equals it, for both schemes.
 *
 * Keys are the CSS custom property names without the leading "--".
 */

/** The colour scheme a token set belongs to. */
export type Scheme = "light" | "dark";

/** Light colours (the :root block). */
export const light = {
  canvas: "#F6F3EC",
  surface: "#FFFDF9",
  "surface-2": "#EFEAE0",
  ink: "#1F1D1A",
  muted: "#5F5A52",
  line: "#E2DCD0",
  "field-border": "#8A8377",
  accent: "#B4532F",
  ok: "#2F6B3F",
  warn: "#8A5A00",
  bad: "#A33A2B",
  "ok-bg": "#EAEEE6",
  "warn-bg": "#F3EDE0",
  "bad-bg": "#F6EAE4",
  mark: "#F4DAC2",
  sidebar: "#EFEAE0",
  "sidebar-hover": "#E6E0D4",
  "sidebar-active": "#FFFDF9",
  "primary-bg": "var(--ink)",
  "primary-fg": "var(--canvas)",
  "primary-hover": "#3D3B37",
  "on-accent": "#FFFFFF",
  "toast-bg": "var(--ink)",
  "toast-fg": "var(--canvas)",
  scrim: "rgb(31 29 26 / 0.45)",
  "shadow-pop": "0 1px 2px rgb(31 29 26 / 0.08), 0 10px 28px rgb(31 29 26 / 0.16)",
  "glyph-alpha": "0.07",
  "glyph-lit-alpha": "0.42",
  glass: "rgb(255 253 249 / 0.9)",
  "glass-menu": "rgb(255 253 249 / 0.94)",
  "glass-sidebar": "rgb(239 234 224 / 0.8)",
  "glass-bar": "rgb(246 243 236 / 0.82)",
  "glass-blur": "blur(16px)",
} as const;

/** The token names every scheme defines. */
export type TokenName = keyof typeof light;

/** Dark overrides (both dark blocks in tokens.css). Tokens not listed keep their light value. */
export const dark = {
  canvas: "#1B1A18",
  surface: "#24221F",
  "surface-2": "#2D2A26",
  ink: "#EDE8DF",
  muted: "#A8A196",
  line: "#3A3631",
  "field-border": "#827B71",
  accent: "#E08458",
  ok: "#7CC08F",
  warn: "#E3B45A",
  bad: "#F08A7A",
  "ok-bg": "#2D322A",
  "warn-bg": "#373125",
  "bad-bg": "#382C28",
  mark: "#553A28",
  sidebar: "#161513",
  "sidebar-hover": "#24221F",
  "sidebar-active": "#2D2A26",
  "primary-bg": "var(--accent)",
  "primary-fg": "#1B1A18",
  "primary-hover": "#E4956F",
  "on-accent": "#1B1A18",
  scrim: "rgb(0 0 0 / 0.55)",
  "shadow-pop": "0 1px 2px rgb(0 0 0 / 0.3), 0 10px 28px rgb(0 0 0 / 0.45)",
  "glyph-alpha": "0.10",
  "glyph-lit-alpha": "0.5",
  glass: "rgb(36 34 31 / 0.8)",
  "glass-menu": "rgb(36 34 31 / 0.9)",
  "glass-sidebar": "rgb(22 21 19 / 0.8)",
  "glass-bar": "rgb(27 26 24 / 0.82)",
} as const satisfies Partial<Record<TokenName, string>>;

/** Tokens that do not change with the scheme (type, sizes, spacing, easing). */
export const shared = {
  "font-sans": '"IBM Plex Sans Thai", "Segoe UI", "Leelawadee UI", "Noto Sans Thai", sans-serif',
  "font-serif": '"Source Serif 4", "Noto Serif Thai", Georgia, "Leelawadee UI", serif',
  "font-mono": '"IBM Plex Mono", "IBM Plex Sans Thai", Consolas, "Leelawadee UI", monospace',
  radius: "10px",
  "radius-sm": "8px",
  pill: "999px",
  "sidebar-w": "264px",
  measure: "56rem",
  target: "32px",
  "target-default": "40px",
  "target-primary": "44px",
  "space-1": "4px",
  "space-2": "8px",
  "space-3": "12px",
  "space-4": "16px",
  "space-5": "24px",
  "space-6": "32px",
  "space-7": "48px",
  ease: "cubic-bezier(0.2, 0.7, 0.2, 1)",
} as const;

/** Solid fills used without backdrop blur or under prefers-reduced-transparency. */
export const glassFallback = {
  glass: "var(--surface)",
  "glass-menu": "var(--surface)",
  "glass-sidebar": "var(--sidebar)",
  "glass-bar": "var(--canvas)",
  "glass-blur": "none",
} as const;

/** Both schemes, as tokens.css defines them. */
export const tokens = { light, dark } as const;

/**
 * @param scheme the colour scheme
 * @return every token of that scheme as written in tokens.css (dark falls back to light)
 */
export function schemeTokens(scheme: Scheme): Record<TokenName, string> {
  return scheme === "light" ? { ...light } : { ...light, ...dark };
}

/**
 * @param scheme the colour scheme
 * @param name a token name
 * @return its concrete value, following var(--x) references
 * @throws Error when the name or a reference names no token, or the references loop
 */
export function resolveToken(scheme: Scheme, name: TokenName): string {
  const set = schemeTokens(scheme);
  if (!(name in set)) {
    throw new Error(`There is no token --${name}.`);
  }
  let value: string = set[name];
  for (let depth = 0; depth < 8; depth += 1) {
    const match = /^var\(--([a-z0-9-]+)\)$/.exec(value);
    if (!match) {
      return value;
    }
    const next = match[1] as TokenName;
    if (!(next in set)) {
      throw new Error(`Token --${name} refers to an unknown token --${next}.`);
    }
    value = set[next];
  }
  throw new Error(`Token --${name} refers to itself.`);
}
