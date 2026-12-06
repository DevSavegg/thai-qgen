import { defineConfig } from "@playwright/test";

/**
 * End-to-end tests run in the installed Microsoft Edge (channel "msedge"), so no browser is
 * downloaded. By default they start the Vite dev server; set E2E_BASE_URL to test a running
 * server instead (for example http://127.0.0.1:8000 after `uv run qgen serve`). Tests that need
 * the API and the models are skipped unless E2E_API is set.
 */
const baseURL = process.env.E2E_BASE_URL ?? "http://localhost:5173";

export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  expect: { timeout: 10_000 },
  fullyParallel: false,
  // Tests against a running server share its state (a set's practice link is made and stopped by
  // more than one file), so they run one at a time.
  workers: process.env.E2E_API ? 1 : undefined,
  retries: 0,
  reporter: [["list"]],
  use: {
    baseURL,
    channel: "msedge",
    viewport: { width: 1280, height: 800 },
    trace: "retain-on-failure",
  },
  projects: [{ name: "edge", use: { channel: "msedge" } }],
  webServer: process.env.E2E_BASE_URL
    ? undefined
    : {
        command: "npm run dev",
        url: baseURL,
        reuseExistingServer: true,
        timeout: 120_000,
      },
});
