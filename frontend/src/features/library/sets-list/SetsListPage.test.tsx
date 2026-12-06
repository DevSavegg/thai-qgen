import { screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { beforeAll, describe, expect, it } from "vitest";
import { problem, unauthorized } from "../../../test/msw/handlers";
import { server } from "../../../test/msw/server";
import { renderApp } from "../../../test/render";
import { jobRow } from "../test/fixtures";
import { serveLibrary } from "../test/handlers";

describe("Question sets", () => {
  // The route loads this page as a lazy chunk; load it once up front so the first test's
  // findBy* timeout covers rendering, not a cold module import under a busy parallel run.
  beforeAll(async () => {
    await import("./SetsListPage");
  }, 30_000);

  it("lists every set with its counts, setup, status and inspector link", async () => {
    serveLibrary({
      jobs: {
        items: [
          jobRow({ id: 12, status: "running", progress: 0.4, n_items: 0, n_passed: 0, n_asked: 10 }),
          jobRow({ id: 11, kind: "topic", name: "light reactions", title: "Topic: light reactions" }),
          jobRow({ id: 10, kind: "topic", name: "Whole lessons", title: "Whole lessons" }),
        ],
      },
    });
    renderApp("/jobs");
    expect(await screen.findByRole("heading", { level: 1, name: "Question sets" })).toBeInTheDocument();
    await waitFor(() => expect(document.title).toBe("Question sets · Thai-QGen"));
    const list = await screen.findByRole("list", { name: "Question sets" });
    const rows = within(list).getAllByRole("listitem");
    expect(rows).toHaveLength(3);

    expect(within(rows[0]).getByRole("link", { name: "Photosynthesis" })).toHaveAttribute("href", "/jobs/12");
    expect(rows[0]).toHaveTextContent("Whole lesson · 10 questions asked for · Typhoon, full prompt · 19 Nov 2026");
    expect(rows[0]).toHaveTextContent("Running 40%");
    expect(within(rows[0]).getByRole("link", { name: "How it works" })).toHaveAttribute("href", "/jobs/12/inspector");

    expect(within(rows[1]).getByRole("link", { name: "Topic: light reactions" })).toHaveAttribute("href", "/jobs/11");
    expect(rows[1]).toHaveTextContent("Topic · 8 questions, 7 passed");
    expect(rows[1]).toHaveTextContent("Done");
    expect(within(rows[2]).getByRole("link", { name: "Whole lessons" })).toBeInTheDocument();

    expect(within(screen.getByRole("main")).getByRole("link", { name: "New question set" })).toHaveAttribute("href", "/");
  });

  it("refreshes while a set runs", async () => {
    let calls = 0;
    serveLibrary();
    server.use(
      http.get("*/api/jobs", ({ request }) => {
        if (new URL(request.url).searchParams.has("limit")) {
          return HttpResponse.json({ items: [] });
        }
        calls += 1;
        const done = calls > 1;
        return HttpResponse.json({
          items: [jobRow({ id: 12, status: done ? "done" : "running", progress: done ? 1 : 0.4 })],
        });
      }),
    );
    renderApp("/jobs");
    const list = await screen.findByRole("list", { name: "Question sets" });
    expect(list).toHaveTextContent("Running 40%");
    await waitFor(() => expect(list).toHaveTextContent("8 questions, 7 passed"), { timeout: 4000 });
  });

  it("invites the first set when there are none", async () => {
    serveLibrary({ jobs: { items: [] } });
    renderApp("/jobs");
    expect(await screen.findByText("No question sets yet")).toBeInTheDocument();
    expect(screen.getByText("Pick a lesson and a number of questions; the set appears here.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Make your first set" })).toHaveAttribute("href", "/");
    expect(within(screen.getByRole("main")).queryByRole("link", { name: "New question set" })).not.toBeInTheDocument();
  });

  it("shows the server's sentence when the list fails", async () => {
    serveLibrary();
    server.use(http.get("*/api/jobs", () => problem(429, "rate_limited", "Too many requests. Wait a minute, then try again.")));
    renderApp("/jobs");
    const main = await screen.findByRole("main");
    expect(await within(main).findByText("Too many requests. Wait a minute, then try again.")).toBeInTheDocument();
  });

  it("sends a signed-out browser to sign in", async () => {
    serveLibrary();
    server.use(http.get("*/api/jobs", () => unauthorized()));
    const { router } = renderApp("/jobs");
    await waitFor(() => expect(router.state.location.pathname).toBe("/login"));
    expect(router.state.location.search).toBe("?next=%2Fjobs");
  });
});
