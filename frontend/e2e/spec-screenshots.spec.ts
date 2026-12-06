import { mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, test, type Browser, type BrowserContext, type Page } from "@playwright/test";

/**
 * Screenshots for the Thai specification (docs/spec/figures/fig-07-NN-screen-*.png) and the
 * README (docs/images/). They are taken against a running server whose library is the demo
 * library built from the two sample lessons, never a library with private material:
 *
 *   uv run qgen serve --library-dir runs/spec-demo --port 8011
 *
 * Environment:
 * - SPEC_SCREENSHOTS=1 turns this file on; without it every test is skipped, so `npx playwright
 *   test` never overwrites the committed images.
 * - E2E_BASE_URL is the running server (for example http://127.0.0.1:8011).
 * - E2E_USERNAME and E2E_PASSWORD sign in as the demo library's owner.
 *
 * Every page is captured at 1440 x 900 with the Motion switch off, so the glyph background is a
 * still frame and the images do not depend on timing. All pages are light except the practice
 * page, which shows the dark theme.
 */
const enabled = Boolean(process.env.SPEC_SCREENSHOTS);
const username = process.env.E2E_USERNAME ?? "";
const password = process.env.E2E_PASSWORD ?? "";

const here = dirname(fileURLToPath(import.meta.url));
const FIGURES = resolve(here, "../../docs/spec/figures");
const IMAGES = resolve(here, "../../docs/images");
const VIEWPORT = { width: 1440, height: 900 };

/** One row of GET /api/jobs (the fields this file reads). */
interface JobRow {
  id: number;
  status: string;
  lang: string | null;
}

/** One row of GET /api/lessons (the fields this file reads). */
interface LessonRow {
  id: string;
  lang: string;
}

/**
 * Opens a signed-in browser context with the theme and the Motion switch fixed before any page
 * script runs.
 *
 * @param browser the browser
 * @param theme "light" or "dark"
 * @param signedIn true to sign in as the demo owner
 * @return the context
 */
async function openContext(browser: Browser, theme: "light" | "dark", signedIn: boolean): Promise<BrowserContext> {
  const context = await browser.newContext({ viewport: VIEWPORT, colorScheme: theme, deviceScaleFactor: 1 });
  await context.addInitScript((choice) => {
    window.localStorage.setItem("qgen-theme", choice);
    window.localStorage.setItem("qgen-motion", "off");
  }, theme);
  if (signedIn) {
    const page = await context.newPage();
    await page.goto("/login");
    await page.getByLabel("Username").fill(username);
    await page.getByLabel("Password", { exact: true }).fill(password);
    await page.getByRole("button", { name: "Sign in" }).click();
    await expect(page).not.toHaveURL(/\/login/);
    await page.close();
  }
  return context;
}

/**
 * Waits until the page has settled (no requests in flight, web fonts loaded, no spinner), then
 * saves a viewport-sized PNG.
 *
 * @param page the page
 * @param file where to write the image
 */
async function capture(page: Page, file: string): Promise<void> {
  await page.waitForLoadState("networkidle");
  await page.evaluate(() => document.fonts.ready);
  await page.mouse.move(0, 0);
  await page.waitForTimeout(400);
  mkdirSync(dirname(file), { recursive: true });
  await page.screenshot({ path: file, fullPage: false, animations: "disabled", caret: "hide" });
}

/**
 * @param context a signed-in context
 * @return the finished sets, Thai first
 */
async function finishedJobs(context: BrowserContext): Promise<JobRow[]> {
  const response = await context.request.get("/api/jobs");
  expect(response.ok()).toBeTruthy();
  const rows = ((await response.json()) as { items: JobRow[] }).items.filter((j) => j.status === "done");
  return rows.sort((a, b) => (a.lang === "th" ? 0 : 1) - (b.lang === "th" ? 0 : 1) || a.id - b.id);
}

test.describe("specification screenshots", () => {
  test.skip(!enabled, "Set SPEC_SCREENSHOTS=1 with the demo library's server running to take these.");
  test.skip(!username || !password, "Set E2E_USERNAME and E2E_PASSWORD for the demo library's owner.");
  test.setTimeout(120_000);

  test("light pages of the signed-in app", async ({ browser }) => {
    const context = await openContext(browser, "light", true);
    const jobs = await finishedJobs(context);
    expect(jobs.length).toBeGreaterThan(0);
    const thai = jobs[0];
    const english = jobs.find((j) => j.lang === "en") ?? thai;
    const lessons = ((await (await context.request.get("/api/lessons")).json()) as { items: LessonRow[] }).items;
    const thaiLesson = lessons.find((l) => l.lang === "th") ?? lessons[0];
    const page = await context.newPage();

    await page.goto(`/?lesson=${encodeURIComponent(thaiLesson.id)}`);
    await expect(page.locator(".step-go")).toBeVisible();
    await capture(page, `${FIGURES}/fig-07-02-screen-composer.png`);

    await page.goto("/lessons");
    await expect(page.getByRole("heading", { level: 1, name: "Lessons" })).toBeVisible();
    await capture(page, `${FIGURES}/fig-07-03-screen-lessons.png`);

    await page.goto(`/jobs/${thai.id}`);
    await expect(page.locator(".q-card").first()).toBeVisible();
    await capture(page, `${FIGURES}/fig-07-04-screen-set.png`);

    await page.goto(`/jobs/${thai.id}/inspector`);
    await expect(page.getByRole("navigation", { name: "On this page" })).toBeVisible();
    await capture(page, `${FIGURES}/fig-07-05-screen-inspector.png`);

    await page.goto("/admin");
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    await capture(page, `${FIGURES}/fig-07-07-screen-admin.png`);

    await page.goto(`/jobs/${english.id}`);
    await expect(page.locator(".q-card").first()).toBeVisible();
    await capture(page, `${IMAGES}/question-set.png`);
    await context.close();
  });

  test("the public practice page in the dark theme", async ({ browser }) => {
    const owner = await openContext(browser, "light", true);
    const [thai] = await finishedJobs(owner);
    const origin = new URL(process.env.E2E_BASE_URL ?? "http://localhost:5173").origin;
    const shared = await owner.request.put(`/api/jobs/${thai.id}/share`, { headers: { Origin: origin } });
    expect(shared.ok()).toBeTruthy();
    const { url } = (await shared.json()) as { url: string | null };
    expect(url).toBeTruthy();
    await owner.close();

    const student = await openContext(browser, "dark", false);
    const page = await student.newPage();
    await page.goto(new URL(url ?? "").pathname);
    await expect(page.locator(".practice-q").first()).toBeVisible();
    // Answer the first question so the figure shows the feedback a learner sees.
    const first = page.locator(".practice-q").first();
    await first.locator("label.practice-option").first().click();
    await first.locator(".practice-actions button.button:not(.quiet)").click();
    await expect(first.locator(".practice-feedback")).toHaveAttribute("data-result", /right|wrong/);
    await capture(page, `${FIGURES}/fig-07-06-screen-practice.png`);
    await student.close();
  });
});
