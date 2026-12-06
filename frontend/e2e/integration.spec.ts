import { expect, test, type Browser, type BrowserContext, type Page } from "@playwright/test";

/**
 * The integration pass against a running server (`uv run qgen serve`, with E2E_BASE_URL pointing
 * at it): every route in light and dark at desktop and phone widths, keyboard-only use of the
 * shell and the sign-in pages, reduced motion inside the app, a practice link opened by a fresh
 * browser, an invite link from Admin through sign-up, and a tester kept out of the owner's space.
 *
 * Environment:
 * - E2E_API=1 turns these tests on.
 * - E2E_USERNAME and E2E_PASSWORD sign in as the server's owner account.
 * - E2E_JOB_ID names a finished set of that owner with at least one question.
 * - E2E_LESSON_ID names a lesson of that owner (the default is the English sample lesson).
 *
 * The invite test makes a new tester account each run (a unique name, a random password that is
 * never printed).
 */
const username = process.env.E2E_USERNAME ?? "";
const password = process.env.E2E_PASSWORD ?? "";
const jobId = process.env.E2E_JOB_ID ?? "";
const lessonId = process.env.E2E_LESSON_ID ?? "en-photosynthesis";

/** Viewports of the route pass: the desktop width and a phone width. */
const VIEWPORTS = [
  { width: 1440, height: 900 },
  { width: 390, height: 844 },
] as const;

/** Colour schemes of the route pass (the theme choice is Auto, so the media query decides). */
const SCHEMES = ["light", "dark"] as const;

/** What one page load left in the console. */
interface ConsoleRecord {
  /** Console errors other than failed resource loads, and uncaught page errors. */
  errors: string[];
  /** "Failed to load resource" lines (the browser logs every 4xx and 5xx answer this way). */
  resources: string[];
}

/**
 * Starts recording console errors and uncaught exceptions of a page.
 *
 * @param page the page
 * @return the record, filled as the page runs
 */
function recordConsole(page: Page): ConsoleRecord {
  const record: ConsoleRecord = { errors: [], resources: [] };
  page.on("console", (message) => {
    if (message.type() !== "error") {
      return;
    }
    const text = message.text();
    if (text.startsWith("Failed to load resource")) {
      record.resources.push(text);
    } else {
      record.errors.push(text);
    }
  });
  page.on("pageerror", (error) => record.errors.push(`pageerror: ${error.message}`));
  return record;
}

/**
 * Signs a browser context in through the API, so its pages share the session cookie.
 *
 * @param context the browser context
 * @param name the username
 * @param secret the password
 */
async function signInContext(context: BrowserContext, name: string, secret: string): Promise<void> {
  const base = test.info().project.use.baseURL ?? "";
  const answer = await context.request.post("/api/auth/session", {
    data: { username: name, password: secret },
    headers: { Origin: new URL(base).origin },
  });
  expect(answer.status(), "sign-in through the API").toBe(201);
}

/**
 * Opens a path and waits until the page has its heading and the network is quiet.
 *
 * @param page the page
 * @param path the path to open
 */
async function openRoute(page: Page, path: string): Promise<void> {
  await page.goto(path);
  await expect(page.locator("h1").first()).toBeVisible();
  await page.waitForLoadState("networkidle");
}

/**
 * @param page the page
 * @return how many CSS pixels the document is wider than the window (0 when it fits)
 */
async function horizontalOverflow(page: Page): Promise<number> {
  return page.evaluate(() => Math.max(0, document.documentElement.scrollWidth - window.innerWidth));
}

/**
 * Makes (or reuses) the set's practice link as the owner.
 *
 * @param browser the browser
 * @return the link's token
 */
async function practiceToken(browser: Browser): Promise<string> {
  const context = await browser.newContext();
  await signInContext(context, username, password);
  const base = test.info().project.use.baseURL ?? "";
  const answer = await context.request.put(`/api/jobs/${jobId}/share`, { headers: { Origin: new URL(base).origin } });
  expect(answer.ok(), "making the practice link").toBeTruthy();
  const share = (await answer.json()) as { token: string | null; url: string | null };
  await context.close();
  expect(share.token, "the share answer carries the token").toBeTruthy();
  expect(share.url ?? "").toMatch(new RegExp(`/p/${share.token}$`));
  return share.token ?? "";
}

test.describe("integration pass against the API", () => {
  test.skip(!process.env.E2E_API, "Set E2E_API=1 with `uv run qgen serve` running to include these.");
  test.skip(!username || !password || !jobId, "Set E2E_USERNAME, E2E_PASSWORD and E2E_JOB_ID for the owner's account.");

  for (const scheme of SCHEMES) {
    for (const viewport of VIEWPORTS) {
      test(`every route renders without console errors (${scheme}, ${viewport.width} px)`, async ({ browser }) => {
        test.setTimeout(180_000);
        const token = await practiceToken(browser);

        const signedIn = await browser.newContext({ colorScheme: scheme, viewport });
        await signInContext(signedIn, username, password);
        const itemsAnswer = await signedIn.request.get(`/api/jobs/${jobId}/items`);
        const { items } = (await itemsAnswer.json()) as { items: { item_id: number }[] };
        expect(items.length).toBeGreaterThan(0);
        const appRoutes = [
          "/",
          "/jobs/new",
          "/lessons",
          `/lessons/${lessonId}`,
          "/jobs",
          `/jobs/${jobId}`,
          `/jobs/${jobId}/items/${items[0].item_id}/edit`,
          `/jobs/${jobId}/inspector`,
          "/how-it-works",
          `/jobs/${jobId}/practice`,
          "/account",
          "/admin",
          "/no-such-page",
        ];
        const signedOut = await browser.newContext({ colorScheme: scheme, viewport });
        const publicRoutes = ["/login", "/setup", "/signup", "/reset", "/signup?code=not-a-code", `/p/${token}`];

        const problems: string[] = [];
        const notes: string[] = [];
        for (const [context, routes] of [
          [signedIn, appRoutes],
          [signedOut, publicRoutes],
        ] as const) {
          for (const route of routes) {
            const page = await context.newPage();
            const record = recordConsole(page);
            await openRoute(page, route);
            const scheme_ = await page.evaluate(() => window.matchMedia("(prefers-color-scheme: dark)").matches);
            expect(scheme_, `${route}: the emulated scheme`).toBe(scheme === "dark");
            const overflow = await horizontalOverflow(page);
            if (overflow > 0) {
              notes.push(`${route}: ${overflow} px wider than the window`);
            }
            for (const line of record.errors) {
              problems.push(`${route}: ${line}`);
            }
            for (const line of record.resources) {
              notes.push(`${route}: ${line}`);
            }
            await page.close();
          }
        }
        for (const note of notes) {
          test.info().annotations.push({ type: "note", description: note });
        }
        await signedIn.close();
        await signedOut.close();
        expect(problems, "console errors and page errors").toEqual([]);
      });
    }
  }

  test("keyboard only: the shell's skip link, sidebar and account menu", async ({ browser }) => {
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    await signInContext(context, username, password);
    const page = await context.newPage();
    await openRoute(page, "/jobs");

    await page.keyboard.press("Tab");
    await expect(page.getByRole("link", { name: "Skip to content" })).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(page.locator("#main")).toBeFocused();

    // From the top of the page, Tab reaches the sidebar's Lessons link; Enter follows it and focus
    // moves to the new page's heading.
    await page.goto("/jobs");
    await expect(page.locator("h1").first()).toBeVisible();
    const lessons = page.getByRole("navigation", { name: "Sections" }).getByRole("link", { name: "Lessons" });
    let reached = false;
    const unmarked: string[] = [];
    for (let i = 0; i < 25 && !reached; i += 1) {
      await page.keyboard.press("Tab");
      const focus = await page.evaluate(() => {
        const element = document.activeElement as HTMLElement | null;
        if (!element || element === document.body) {
          return null;
        }
        const style = window.getComputedStyle(element);
        return {
          label: (element.getAttribute("aria-label") ?? element.textContent ?? element.tagName).trim().slice(0, 40),
          marked: style.outlineStyle !== "none" || style.boxShadow !== "none",
        };
      });
      if (focus && !focus.marked) {
        unmarked.push(focus.label);
      }
      reached = await lessons.evaluate((element) => element === document.activeElement);
    }
    expect(reached, "Tab reaches the sidebar's Lessons link").toBeTruthy();
    expect(unmarked, "every Tab stop on the way shows a focus mark").toEqual([]);
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL(/\/lessons$/);
    await expect(page.getByRole("heading", { level: 1, name: "Lessons" })).toBeFocused();

    // The account menu opens with Enter, its Admin item is reachable with Tab, Escape closes it.
    const account = page.getByRole("button", { name: /^Account: / });
    await account.focus();
    await page.keyboard.press("Enter");
    await expect(account).toHaveAttribute("aria-expanded", "true");
    await page.keyboard.press("Escape");
    await expect(account).toHaveAttribute("aria-expanded", "false");
    await expect(account).toBeFocused();
    await page.keyboard.press("Enter");
    const admin = page.getByRole("link", { name: /^Admin/ });
    for (let i = 0; i < 6; i += 1) {
      if (await admin.evaluate((element) => element === document.activeElement)) {
        break;
      }
      await page.keyboard.press("Tab");
    }
    await expect(admin).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL(/\/admin$/);
    await context.close();
  });

  test("keyboard only: sign in with Tab, typing and Enter", async ({ browser }) => {
    const context = await browser.newContext();
    const page = await context.newPage();
    await page.goto("/login?next=%2Flessons");
    await expect(page.getByRole("heading", { level: 1, name: "Sign in" })).toBeVisible();
    const field = page.getByLabel("Username");
    for (let i = 0; i < 10; i += 1) {
      if (await field.evaluate((element) => element === document.activeElement)) {
        break;
      }
      await page.keyboard.press("Tab");
    }
    await expect(field).toBeFocused();
    await page.keyboard.type(username);
    await page.keyboard.press("Tab");
    await expect(page.getByLabel("Password", { exact: true })).toBeFocused();
    await page.keyboard.type(password);
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL(/\/lessons$/);
    await context.close();
  });

  test("reduced motion inside the app: the Motion switch is off and disabled", async ({ browser }) => {
    const context = await browser.newContext({ reducedMotion: "reduce" });
    await signInContext(context, username, password);
    const page = await context.newPage();
    await openRoute(page, "/jobs");
    const motion = page.getByRole("switch", { name: "Motion" });
    await expect(motion).toHaveAttribute("aria-checked", "false");
    await expect(motion).toHaveAttribute("aria-disabled", "true");
    await context.close();
  });

  test("a practice link opens in a browser without an account", async ({ browser, request }) => {
    const token = await practiceToken(browser);
    // The server answers the path itself (a link pasted into a new tab), marked not for indexing.
    const raw = await request.get(`/p/${token}`);
    expect(raw.status()).toBe(200);
    expect(raw.headers()["x-robots-tag"]).toBe("noindex, nofollow");
    const student = await browser.newContext();
    const page = await student.newPage();
    const record = recordConsole(page);
    await page.goto(`/p/${token}`);
    await expect(page.getByText("Practice", { exact: true })).toBeVisible();
    await expect(page.locator(".practice-q").first()).toBeVisible();
    expect(record.errors).toEqual([]);
    await student.close();
  });

  test("an invite link from Admin makes a tester who cannot see the owner's lessons", async ({ browser }) => {
    test.setTimeout(90_000);
    const owner = await browser.newContext();
    await signInContext(owner, username, password);
    const admin = await owner.newPage();
    await openRoute(admin, "/admin");
    await admin.getByLabel(/^Who it's for/).fill("integration pass");
    await admin.getByRole("button", { name: "Create invite link" }).click();
    const link = await admin.getByRole("textbox", { name: "The new invite link" }).inputValue();
    expect(link).toMatch(/\/signup\?code=[A-Za-z0-9_-]+$/);
    await owner.close();

    const testerName = `e2e-tester-${Date.now()}`;
    const testerSecret = `pw-${crypto.randomUUID()}`;
    const tester = await browser.newContext();
    const page = await tester.newPage();
    const invite = new URL(link);
    await page.goto(`${invite.pathname}${invite.search}`);
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    await page.getByLabel("Username").fill(testerName);
    await page.getByLabel("Password", { exact: true }).fill(testerSecret);
    await page.getByLabel("Password again").fill(testerSecret);
    await page.getByRole("button", { name: "Create account" }).click();
    await expect(page).not.toHaveURL(/\/signup/);
    await expect(page.getByRole("button", { name: /^Account: / })).toContainText(testerName);

    // The same invite works once.
    const again = await browser.newContext();
    const second = await again.newPage();
    await second.goto(`${invite.pathname}${invite.search}`);
    await expect(second.getByRole("heading", { level: 1, name: "This link doesn't work" })).toBeVisible();
    await again.close();

    // The owner's lesson, set and practice preview answer 404 to the tester, in the API and in the app.
    for (const path of [`/api/lessons/${lessonId}`, `/api/jobs/${jobId}`, `/api/jobs/${jobId}/items`, `/api/jobs/${jobId}/practice`]) {
      const answer = await tester.request.get(path);
      expect(answer.status(), path).toBe(404);
    }
    const listed = (await (await tester.request.get("/api/lessons")).json()) as { items: { id: string }[] };
    expect(listed.items.map((item) => item.id)).not.toContain(lessonId);
    await page.goto(`/lessons/${lessonId}`);
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    await expect(page.getByRole("heading", { level: 1 })).not.toHaveText(/photosynthesis/i);
    await page.goto("/admin");
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    expect((await tester.request.get("/api/admin/users")).status()).toBe(403);
    await tester.close();
  });
});
