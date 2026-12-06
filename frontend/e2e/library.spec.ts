import { expect, test, type Page } from "@playwright/test";

/**
 * The composer, the lessons pages, the set list and How it works, against a running server
 * (`uv run qgen serve`, with E2E_BASE_URL pointing at it or the Vite proxy in front).
 *
 * Environment:
 * - E2E_API=1 turns these tests on.
 * - E2E_USERNAME and E2E_PASSWORD sign in as an existing account of that server.
 * - E2E_JOB_ID names a finished set in that account (for its How it works page).
 * - E2E_MODELS=1 also runs the steps that need the models: adding a lesson starts its topic
 *   index (the embedder), and starting a set calls the generator.
 */
const username = process.env.E2E_USERNAME ?? "";
const password = process.env.E2E_PASSWORD ?? "";
const jobId = process.env.E2E_JOB_ID ?? "";
const models = Boolean(process.env.E2E_MODELS);

/** A short lesson the server reads as plain text. */
const LESSON_TEXT = [
  "# Plant cells",
  "",
  "## Cell wall",
  "",
  "The cell wall is a rigid layer outside the cell membrane. It is made mostly of cellulose and keeps the cell's shape.",
  "",
  "## Chloroplasts",
  "",
  "Chloroplasts hold chlorophyll, which absorbs light. Photosynthesis in the chloroplast makes sugar from carbon dioxide and water.",
  "",
].join("\n");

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

test.describe("library pages against the API", () => {
  test.skip(!process.env.E2E_API, "Set E2E_API=1 with `uv run qgen serve` running to include these.");
  test.skip(!username || !password, "Set E2E_USERNAME and E2E_PASSWORD for an account on that server.");

  test("a signed-out browser is sent to sign in, then back to the lessons", async ({ page }) => {
    await page.goto("/lessons");
    await expect(page).toHaveURL(/\/login\?next=%2Flessons$/);
    await page.getByLabel("Username").fill(username);
    await page.getByLabel("Password", { exact: true }).fill(password);
    await page.getByRole("button", { name: "Sign in" }).click();
    await expect(page).toHaveURL(/\/lessons$/);
    await expect(page.getByRole("heading", { level: 1, name: "Lessons" })).toBeVisible();
  });

  test("the composer shows where the models run and asks for a lesson", async ({ page }) => {
    await signIn(page, "/");
    await expect(page.locator(".step-go")).toBeVisible();
    // Servers that report where the models run show it next to the button.
    const status = page.getByText(/^Models: /);
    if ((await status.count()) > 0) {
      await expect(status).toHaveText(/^Models: (local|remote|unreachable)$/);
    }
    const lessons = page.locator("label.lesson-chip");
    if ((await lessons.count()) === 0) {
      await expect(page.getByRole("button", { name: "Add a lesson to start" })).toBeDisabled();
      return;
    }
    const askAbout = page.getByRole("group", { name: "Ask about" });
    await askAbout.getByRole("radio", { name: "A topic" }).check();
    await expect(page.getByLabel("Topic (optional)")).toBeVisible();
    await askAbout.getByRole("radio", { name: "The whole lesson" }).check();
    await expect(page.getByRole("button", { name: /^Generate \d+ questions/ })).toBeEnabled();
  });

  test("the set list and How it works open each set's inspector", async ({ page }) => {
    await signIn(page, "/jobs");
    await expect(page.getByRole("heading", { level: 1, name: "Question sets" })).toBeVisible();
    await page.goto("/how-it-works");
    await expect(page.getByRole("region", { name: /^The \d+ stages$/ })).toBeVisible();
    test.skip(!jobId, "Set E2E_JOB_ID to a finished set.");
    await page.goto(`/jobs/${jobId}/inspector`);
    const toc = page.getByRole("navigation", { name: "On this page" });
    await expect(toc.getByRole("link", { name: "Summary" })).toBeVisible();
    await toc.getByRole("link", { name: "Item history" }).click();
    await expect(page).toHaveURL(new RegExp(`/jobs/${jobId}/inspector#history$`));
    await expect(page.getByRole("link", { name: "Full result as JSON" })).toHaveAttribute("href", `/api/jobs/${jobId}/result`);
  });

  test("add a lesson, open it, start a set from it, then delete it", async ({ page }) => {
    test.skip(!models, "Set E2E_MODELS=1: adding a lesson indexes it and a set calls the generator.");
    test.setTimeout(240_000);
    await signIn(page, "/lessons");
    const name = `e2e-plant-cells-${Date.now()}.md`;
    await page.locator("input[type=file]").setInputFiles({ name, mimeType: "text/markdown", buffer: Buffer.from(LESSON_TEXT) });
    await page.getByRole("button", { name: "Add to lessons" }).click();
    const report = page.getByRole("list", { name: "What happened to each file" });
    await expect(report).toContainText(`Added ${name}`);
    await report.getByRole("link").first().click();
    await expect(page.getByRole("heading", { level: 1, name: "Plant cells" })).toBeVisible();
    await expect(page.getByRole("region", { name: /^Sections \(\d+\)$/ })).toBeVisible();
    const lessonUrl = page.url();

    await page.getByRole("link", { name: "Make questions from it" }).click();
    await expect(page).toHaveURL(/\/\?lesson=/);
    await page.getByRole("button", { name: /^Generate \d+ questions/ }).click();
    await expect(page).toHaveURL(/\/jobs\/\d+$/);

    await page.goto(lessonUrl);
    await page.getByRole("button", { name: "Delete lesson" }).click();
    await page.getByRole("dialog").getByRole("button", { name: "Delete" }).click();
    await expect(page).toHaveURL(/\/lessons$/);
    await expect(page.getByText(/^Deleted the lesson /)).toBeVisible();
  });
});
