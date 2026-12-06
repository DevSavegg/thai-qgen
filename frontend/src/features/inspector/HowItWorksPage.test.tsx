import { screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { beforeAll, describe, expect, it } from "vitest";
import type { JobList } from "../../api/types";
import { problem } from "../../test/msw/handlers";
import { server } from "../../test/msw/server";
import { renderApp } from "../../test/render";
import { jobRow } from "../library/test/fixtures";
import { howItWorks } from "./test/fixtures";

/**
 * Answers How it works and the finished-set list; the sidebar's Recent list gets no rows.
 *
 * @param finished the finished sets
 * @return the query strings the page sent for finished sets
 */
function serveHow(finished: JobList): string[] {
  const queries: string[] = [];
  server.use(
    http.get("*/api/how-it-works", () => HttpResponse.json(howItWorks)),
    http.get("*/api/jobs", ({ request }) => {
      const url = new URL(request.url);
      if (!url.searchParams.has("status")) {
        return HttpResponse.json({ items: [] });
      }
      queries.push(url.search);
      return HttpResponse.json(finished);
    }),
  );
  return queries;
}

describe("How it works", () => {
  // The route loads this page as a lazy chunk; load it once up front so the first test's
  // findBy* timeout covers rendering, not a cold module import under a busy parallel run.
  beforeAll(async () => {
    await import("./HowItWorksPage");
  }, 30_000);

  it("links the finished sets to their own pages and lists the stages", async () => {
    const queries = serveHow({
      items: [jobRow({ id: 11 }), jobRow({ id: 10, kind: "topic", name: "light reactions", status: "failed", progress: 0.6 })],
    });
    renderApp("/how-it-works");
    expect(await screen.findByRole("heading", { level: 1, name: "How it works" })).toBeInTheDocument();
    await waitFor(() => expect(document.title).toBe("How it works · Thai-QGen"));
    expect(screen.getByText("The engineer's view")).toBeInTheDocument();

    const sets = await screen.findByRole("list", { name: "Question sets to open" });
    const rows = within(sets).getAllByRole("listitem");
    expect(within(rows[0]).getByRole("link", { name: "Photosynthesis" })).toHaveAttribute("href", "/jobs/11/inspector");
    expect(rows[0]).toHaveTextContent("Typhoon, full prompt · 19 Nov 2026");
    expect(within(rows[1]).getByRole("link", { name: "Topic: light reactions" })).toHaveAttribute("href", "/jobs/10/inspector");
    expect(rows[1]).toHaveTextContent("Failed");
    expect(queries[0]).toContain("limit=20");
    expect(queries[0]).toContain("status=done");
    expect(queries[0]).toContain("status=failed");

    const stages = await screen.findByRole("region", { name: "The 9 stages" });
    const cards = within(stages).getAllByRole("listitem");
    expect(cards).toHaveLength(9);
    expect(within(cards[4]).getByRole("heading", { level: 3 })).toHaveTextContent("5Retrieve");
    expect(cards[4]).toHaveTextContent("Measured byrecall@5");
    expect(cards[4]).toHaveTextContent("If it's wrong, tuneRRF k");
    expect(cards[4]).toHaveTextContent("If it's slow, tunefusion depth");
  });

  it("says there is nothing to open before the first finished set", async () => {
    serveHow({ items: [] });
    renderApp("/how-it-works");
    expect(await screen.findByText("No finished question sets yet")).toBeInTheDocument();
    expect(within(screen.getByRole("main")).getByRole("link", { name: "New question set" })).toHaveAttribute("href", "/");
    expect(await screen.findByRole("region", { name: "The 9 stages" })).toBeInTheDocument();
  });

  it("shows the server's sentence when a list fails", async () => {
    serveHow({ items: [] });
    server.use(http.get("*/api/how-it-works", () => problem(429, "rate_limited", "Too many requests. Wait a minute, then try again.")));
    renderApp("/how-it-works");
    expect(await screen.findByText("Too many requests. Wait a minute, then try again.")).toBeInTheDocument();
  });
});
