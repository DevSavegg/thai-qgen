import { expect, test, type Page } from "@playwright/test";

/** What qgenGlyphField.stats() returns (the fields this smoke test reads). */
interface GlyphStats {
  renderer: "webgl" | "2d" | "none";
  glyphs: number;
  dpr: number;
}

/**
 * @param page the page
 * @return the glyph field's stats once it has started
 */
async function glyphStats(page: Page): Promise<GlyphStats> {
  await page.waitForFunction(() => {
    const field = (window as unknown as { qgenGlyphField?: { stats(): GlyphStats } }).qgenGlyphField;
    return field !== undefined && field.stats().renderer !== "none";
  });
  return page.evaluate(
    () => (window as unknown as { qgenGlyphField: { stats(): GlyphStats } }).qgenGlyphField.stats(),
  );
}

test.describe("shell smoke (no API needed)", () => {
  test("sign-in page: skip link first, then the form in order", async ({ page }) => {
    await page.goto("/login");
    await expect(page.getByRole("heading", { level: 1, name: "Sign in" })).toBeVisible();
    await expect(page).toHaveTitle("Sign in · Thai-QGen");
    await page.keyboard.press("Tab");
    await expect(page.getByRole("link", { name: "Skip to content" })).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(page.locator("#main")).toBeFocused();
    const order: string[] = [];
    for (let i = 0; i < 5; i += 1) {
      await page.keyboard.press("Tab");
      order.push(await page.evaluate(() => document.activeElement?.getAttribute("name") ?? document.activeElement?.textContent ?? ""));
    }
    expect(order.indexOf("username")).toBeGreaterThanOrEqual(0);
    expect(order.indexOf("password")).toBeGreaterThan(order.indexOf("username"));
  });

  test("the glyph field starts and the Motion switch shows", async ({ page }) => {
    await page.goto("/login");
    const stats = await glyphStats(page);
    expect(["webgl", "2d"]).toContain(stats.renderer);
    expect(stats.glyphs).toBeGreaterThan(0);
    expect(stats.glyphs).toBeLessThanOrEqual(1500);
    expect(stats.dpr).toBeLessThanOrEqual(1.5);
    const motion = page.getByRole("switch", { name: "Motion" });
    await expect(motion).toBeVisible();
    await expect(motion).toHaveAttribute("aria-checked", "true");
  });

  test("?glyph=2d forces the Canvas 2D fallback", async ({ page }) => {
    await page.goto("/login?glyph=2d");
    const stats = await glyphStats(page);
    expect(stats.renderer).toBe("2d");
  });

  test("reduced motion turns the switch off and says why", async ({ browser }) => {
    const context = await browser.newContext({ reducedMotion: "reduce" });
    const page = await context.newPage();
    await page.goto("/login");
    await glyphStats(page);
    const motion = page.getByRole("switch", { name: "Motion" });
    await expect(motion).toHaveAttribute("aria-checked", "false");
    await expect(motion).toHaveAttribute("aria-disabled", "true");
    await expect(motion).toHaveAttribute("title", "Motion is off because your system asks for reduced motion");
    await context.close();
  });

  test("an unusable link shows the invalid-link card", async ({ page }) => {
    await page.goto("/setup");
    await expect(page.getByRole("heading", { level: 1, name: "This link doesn't work" })).toBeVisible();
    await expect(page.getByRole("link", { name: "Go to sign in" })).toHaveAttribute("href", "/login");
  });
});

test.describe("against the API", () => {
  test.skip(!process.env.E2E_API, "Set E2E_API=1 with `uv run qgen serve` running to include these.");

  test("a signed-out browser is sent to sign in with next", async ({ page }) => {
    await page.goto("/account");
    await expect(page).toHaveURL(/\/login\?next=%2Faccount$/);
  });
});
