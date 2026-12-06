import { describe, expect, it } from "vitest";
import css from "../styles/tokens.css?raw";
import { dark, glassFallback, light, resolveToken, schemeTokens, shared } from "./tokens";

/**
 * @param block the text between a rule's braces
 * @return its custom properties, name (without --) to value
 */
function declarations(block: string): Record<string, string> {
  const found: Record<string, string> = {};
  for (const match of block.matchAll(/--([\w-]+)\s*:\s*([^;]+);/g)) {
    found[match[1]] = match[2].replace(/\s+/g, " ").trim();
  }
  return found;
}

/**
 * @param selector a selector that opens a block in tokens.css
 * @param from where to start looking
 * @return the declarations of the first block with that selector after `from`
 */
function blockAfter(selector: string, from = 0): Record<string, string> {
  const start = css.indexOf(`${selector} {`, from);
  expect(start, `tokens.css has "${selector} {"`).toBeGreaterThanOrEqual(0);
  const open = css.indexOf("{", start);
  const close = css.indexOf("}", open);
  return declarations(css.slice(open + 1, close));
}

/**
 * @param record token values
 * @return the same values with whitespace normalised, for comparison with the CSS
 */
function normalised(record: Record<string, string>): Record<string, string> {
  return Object.fromEntries(Object.entries(record).map(([key, value]) => [key, value.replace(/\s+/g, " ").trim()]));
}

describe("tokens.ts mirrors tokens.css", () => {
  it("light :root holds every light and shared token with the same values", () => {
    expect(blockAfter(":root")).toEqual(normalised({ ...light, ...shared }));
  });

  it("both dark blocks (system dark and data-theme=dark) hold the same dark tokens", () => {
    const media = blockAfter(':root:not([data-theme="light"])');
    const chosen = blockAfter(':root[data-theme="dark"]');
    expect(media).toEqual(normalised(dark));
    expect(chosen).toEqual(normalised(dark));
  });

  it("both glass fallbacks (no backdrop-filter, reduced transparency) turn glass solid", () => {
    const first = css.indexOf("@supports not");
    const second = css.indexOf("@media (prefers-reduced-transparency: reduce)");
    expect(blockAfter(":root:root:root", first)).toEqual(normalised(glassFallback));
    expect(blockAfter(":root:root:root", second)).toEqual(normalised(glassFallback));
  });

  it("resolves var() references and falls back to light for tokens dark does not change", () => {
    expect(resolveToken("light", "primary-bg")).toBe(light.ink);
    expect(schemeTokens("dark").ink).toBe(dark.ink ?? light.ink);
    expect(() => resolveToken("light", "no-such-token" as never)).toThrow();
  });
});
