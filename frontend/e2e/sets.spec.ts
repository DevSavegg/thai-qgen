import { expect, test, type Page } from "@playwright/test";

/**
 * The question set page, its practice link and the public practice page, against a running
 * server (`uv run qgen serve`, with E2E_BASE_URL pointing at it or the Vite proxy in front).
 *
 * Environment:
 * - E2E_API=1 turns these tests on.
 * - E2E_USERNAME and E2E_PASSWORD sign in as an existing account of that server.
 * - E2E_JOB_ID names a finished set with at least one question in that account.
 * - E2E_MODELS=1 also runs the steps that make a new set, which need the models to answer.
 */
const username = process.env.E2E_USERNAME ?? "";
const password = process.env.E2E_PASSWORD ?? "";
const jobId = process.env.E2E_JOB_ID ?? "";

/**
 * @param page the page
 * @param next where to land after signing in
 */
async function signIn(page: Page, next: string): Promise<void> {
  await page.goto(`/login?next=${encodeURIComponent(next)}`);
  await page.getByLabel("Username").fill(username);
  await page.getByLabel("Password", { exact: true }).fill(password);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page).toHaveURL(new RegExp(`${next.replace(/[?]/g, "\\?")}$`));
}

test.describe("question set page against the API", () => {
  test.skip(!process.env.E2E_API, "Set E2E_API=1 with `uv run qgen serve` running to include these.");
  test.skip(!username || !password, "Set E2E_USERNAME and E2E_PASSWORD for an account on that server.");

  test("a signed-out browser is sent to sign in, then back to the set", async ({ page }) => {
    test.skip(!jobId, "Set E2E_JOB_ID to a finished set.");
    await page.goto(`/jobs/${jobId}`);
    await expect(page).toHaveURL(new RegExp(`/login\\?next=%2Fjobs%2F${jobId}$`));
    await page.getByLabel("Username").fill(username);
    await page.getByLabel("Password", { exact: true }).fill(password);
    await page.getByRole("button", { name: "Sign in" }).click();
    await expect(page).toHaveURL(new RegExp(`/jobs/${jobId}$`));
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
  });

  test("a finished set: filters, a card's checks, export and the practice link", async ({ page, browser }) => {
    test.skip(!jobId, "Set E2E_JOB_ID to a finished set.");
    await signIn(page, `/jobs/${jobId}`);
    const tabs = page.getByRole("navigation", { name: "Show" });
    await expect(tabs.getByRole("link", { name: /^All / })).toHaveAttribute("aria-current", "page");
    await tabs.getByRole("link", { name: /^Needs review / }).click();
    await expect(page).toHaveURL(new RegExp(`/jobs/${jobId}\\?show=failed$`));
    await tabs.getByRole("link", { name: /^All / }).click();

    const firstCard = page.locator(".q-card").first();
    await expect(firstCard).toBeVisible();
    const chip = firstCard.locator(".chip-button");
    const expanded = await chip.getAttribute("aria-expanded");
    await chip.click();
    await expect(chip).toHaveAttribute("aria-expanded", expanded === "true" ? "false" : "true");

    await page.getByRole("button", { name: "Export" }).click();
    const csv = page.getByRole("link", { name: /Export as Spreadsheet/ });
    const href = await csv.getAttribute("href");
    expect(href).toBe(`/api/jobs/${jobId}/exports/csv`);
    const download = await page.request.get(href ?? "");
    expect(download.status()).toBe(200);
    expect(download.headers()["content-disposition"]).toContain(`qgen-job-${jobId}.csv`);
    await page.keyboard.press("Escape");

    const panel = page.getByRole("region", { name: "Practice link" });
    const make = panel.getByRole("button", { name: "Make a practice link" });
    if (await make.isVisible()) {
      await make.click();
    }
    const link = await panel.getByRole("textbox", { name: "Practice link" }).inputValue();
    expect(link).toMatch(/\/p\/[A-Za-z0-9_-]+$/);

    // A browser without an account opens the link and answers the first question.
    const student = await browser.newContext();
    const practice = await student.newPage();
    await practice.goto(new URL(link).pathname);
    await expect(practice.getByText("Practice", { exact: true })).toBeVisible();
    const question = practice.locator(".practice-q").first();
    await expect(question.locator(".is-key")).toHaveCount(0);
    await question.locator("input").first().check();
    await question.getByRole("button", { name: "Check" }).click();
    await expect(question.locator(".practice-verdict")).toHaveText(/^(Right\.|Not quite\.)$/);
    await expect(question.locator(".is-key").first()).toBeVisible();
    await student.close();

    await panel.getByRole("button", { name: "Stop sharing" }).click();
    await page.getByRole("dialog").getByRole("button", { name: "Stop sharing" }).click();
    await expect(panel.getByRole("button", { name: "Make a practice link" })).toBeVisible();
  });

  test("a new set from a sample lesson runs to the end", async ({ page }) => {
    test.skip(!process.env.E2E_MODELS, "Set E2E_MODELS=1 when the models answer; this step makes a real set.");
    test.setTimeout(15 * 60_000);
    await signIn(page, "/jobs");
    const samples = await page.request.post("/api/lessons/samples", { data: { lang: "en" } });
    expect(samples.ok()).toBeTruthy();
    const { lesson_id: lessonId } = (await samples.json()) as { lesson_id: string };
    const created = await page.request.post("/api/jobs", { data: { mode: "lesson", lesson_id: lessonId, n_items: 2 } });
    expect(created.status()).toBe(201);
    const { job_id: newId } = (await created.json()) as { job_id: number };
    await page.goto(`/jobs/${newId}`);
    await expect(page.getByRole("heading", { level: 2, name: "Making the questions" })).toBeVisible();
    await expect(page.getByRole("navigation", { name: "Show" })).toBeVisible({ timeout: 14 * 60_000 });
  });
});
