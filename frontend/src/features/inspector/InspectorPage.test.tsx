import { screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { beforeAll, describe, expect, it } from "vitest";
import type { HowItWorks } from "../../api/types";
import { jobStatus } from "../../test/fixtures/jobs";
import { problem, unauthorized } from "../../test/msw/handlers";
import { server } from "../../test/msw/server";
import { renderApp } from "../../test/render";
import type { Inspector } from "./api";
import { howItWorks, inspector } from "./test/fixtures";

/**
 * Answers the inspector and How it works endpoints.
 *
 * @param document the set's inspector document (404 for any other id)
 * @param how the stages and where-to-tune hints
 */
function serveInspector(document: Inspector = inspector(), how: HowItWorks = howItWorks): void {
  server.use(
    http.get("*/api/how-it-works", () => HttpResponse.json(how)),
    http.get("*/api/jobs/:id/inspector", ({ params }) =>
      Number(params.id) === document.job.id ? HttpResponse.json(document) : problem(404, "not_found", "There is no such question set."),
    ),
  );
}

/**
 * @param name the section heading
 * @return the section it names
 */
function section(name: string): HTMLElement {
  return screen.getByRole("region", { name });
}

describe("How it works for one set", () => {
  // The route loads this page as a lazy chunk; load it once up front so the first test's
  // findBy* timeout covers rendering, not a cold module import under a busy parallel run.
  beforeAll(async () => {
    await import("./InspectorPage");
  }, 30_000);

  it("renders a recorded set: summary, stages, checks, calls, attempts and history", async () => {
    serveInspector();
    const { user } = renderApp("/jobs/11/inspector");
    expect(await screen.findByRole("heading", { level: 1, name: "Photosynthesis" }, { timeout: 5000 })).toBeInTheDocument();
    await waitFor(() => expect(document.title).toBe("How it works, question set 11 · Thai-QGen"));
    expect(screen.getByText("How it works · question set 11")).toBeInTheDocument();
    expect(document.querySelector(".back-link")).toHaveAttribute("href", "/jobs/11");
    expect(screen.getByRole("link", { name: "Full result as JSON" })).toHaveAttribute("href", "/api/jobs/11/result");

    const toc = screen.getByRole("navigation", { name: "On this page" });
    expect(within(toc).getAllByRole("link").map((link) => link.getAttribute("href"))).toEqual([
      "#summary",
      "#stages",
      "#checks",
      "#lesson-en-photosynthesis",
      "#history",
    ]);

    const summary = section("Summary");
    expect(summary).toHaveTextContent("lesson job 11, done");
    expect(summary).toHaveTextContent("Typhoon 4B, full prompt; verifier typhoon");
    expect(summary).toHaveTextContent("0, 1, on");
    expect(summary).toHaveTextContent("generation v7, verifier v3");
    expect(summary).toHaveTextContent("6 requested, 6 planned, 5 with an item");
    expect(summary).toHaveTextContent("4 of 6 at the end of the job (3 after the first round); 5 of 6 now");
    expect(summary).toHaveTextContent("1 kept items (the verifier failed)");
    expect(within(summary).getByText("Call 1: the reply was not JSON.")).toBeInTheDocument();
    expect(summary).not.toHaveTextContent("The job has not finished yet.");

    const stages = section("Stages");
    expect(within(stages).getByRole("list", { name: "Time per stage" })).toBeInTheDocument();
    expect(stages).toHaveTextContent("6 items from 3 chunks");
    expect(stages).toHaveTextContent("a shorter prompt");

    const checks = section("Checks and where to tune");
    const answerable = checks.querySelector("#tune-answerable");
    expect(answerable).toHaveTextContent("3/5");
    expect(answerable).toHaveTextContent("The checker model picked another option than the key.");
    expect(within(answerable as HTMLElement).getByText("qgen.checks.VERIFIER_MODEL")).toBeInTheDocument();
    expect(checks.querySelector("#tune-evidence")).toHaveTextContent("no failures");
    const language = checks.querySelector<HTMLTableRowElement>("#tune-language");
    expect(Array.from(language?.cells ?? [], (cell) => cell.textContent)).toEqual(["language", "reject", "-", "-", "-", "no failures"]);
    expect(checks.querySelector("#tune-no_item")).toHaveTextContent("1 attempt");
    expect(within(checks).getByRole("link", { name: "Item 4" })).toHaveAttribute("href", "/jobs/11#item-105");
    expect(within(checks).getByRole("link", { name: "answerable" })).toHaveAttribute("href", "#tune-answerable");

    const lesson = section("Plan, calls and attempts");
    expect(lesson).toHaveTextContent("Strategy spread: 6 slots on 2 of 2 chunks");
    expect(within(lesson).getByRole("heading", { name: "Generation calls (2)" })).toBeInTheDocument();
    const first = within(lesson).getByRole("button", { name: /^Call 1 · first try · chunk en-photosynthesis#0/ });
    expect(first).toHaveTextContent("typhoon · 900 + 320 tokens");
    expect(first).toHaveTextContent("failed");
    expect(within(lesson).getByRole("button", { name: /^Call 2 · round 1 · chunk en-photosynthesis#1 · slots 1 · no reply/ })).toBeInTheDocument();
    await user.click(first);
    const system = within(lesson).getByRole("button", { name: "system message (32 characters)" });
    await user.click(system);
    expect(within(lesson).getByText("Write multiple-choice questions.")).toBeVisible();

    const attempts = within(lesson).getByRole("table", { name: "Attempts" });
    const rows = within(attempts).getAllByRole("row").slice(1) as HTMLTableRowElement[];
    expect(rows.map((row) => row.cells[0].textContent + " " + row.cells[1].textContent)).toEqual([
      "0 first try",
      "1 first try",
      "1 repair 1",
    ]);
    expect(rows[0]).toHaveTextContent("no item");
    expect(rows[0]).toHaveTextContent("The reply was not JSON.");
    expect(rows[1]).toHaveTextContent("answerable · warnings: length_cue");
    expect(rows[2]).toHaveTextContent("kept");

    const history = section("Item history");
    const entry = within(history).getByRole("button", { name: /^Regenerate of item 4/ });
    expect(entry).toHaveTextContent("round 1, seed 7 · fails some checks · 12.5 s");
    await user.click(entry);
    expect(history).toHaveTextContent("Before: Which pigment is green?");
    expect(within(history).getByRole("link", { name: "answerable" })).toHaveAttribute("href", "#tune-answerable");
  });

  it("shows the library search of a topic set and one section per lesson", async () => {
    const base = inspector();
    serveInspector(
      inspector({
        summary: { ...base.summary, kind: "topic", embedder: "bge-m3" },
        retrieval: {
          query: "light reactions",
          mode: "hybrid",
          mode_used: "hybrid",
          rrf_k: 60,
          embedder: "bge-m3",
          lesson_ids: [],
          timings: { bm25: 0.01, dense: 0.2 },
          errors: [],
          hits: [
            {
              rank: 1,
              chunk_id: "en-photosynthesis#0",
              heading: "Light reactions",
              preview: "Light is absorbed by chlorophyll.",
              score: 0.0325,
              bm25_rank: 1,
              bm25_score: 7.31,
              dense_rank: 2,
              dense_score: 0.812,
              from_bm25: 0.0164,
              from_dense: 0.0161,
              slots: 4,
            },
          ],
          allocation: { "en-photosynthesis": 6 },
          whole_lessons: null,
        },
      }),
    );
    renderApp("/jobs/11/inspector");
    await screen.findByRole("heading", { level: 1, name: "Photosynthesis" });
    const retrieval = section("Retrieval");
    expect(retrieval).toHaveTextContent("light reactions");
    expect(retrieval).toHaveTextContent("hybrid, RRF k 60");
    expect(retrieval).toHaveTextContent("all lessons, embedder bge-m3");
    expect(retrieval).toHaveTextContent("en-photosynthesis 6");
    expect(retrieval).toHaveTextContent("1 (7.31)");
    expect(retrieval).toHaveTextContent("Fused score = 1/(60 + BM25 rank) + 1/(60 + dense rank)");
    const lesson = section("Lesson en-photosynthesis");
    expect(lesson).toHaveTextContent("Photosynthesis · 2 chunks, 6 slots, job seed 0");
  });

  it("shows only the summary and history while the set runs", async () => {
    serveInspector(
      inspector({
        job: jobStatus({ id: 11 }),
        finished: false,
        summary: { ...inspector().summary, status: "running", finished_at: null },
        history: [],
      }),
    );
    renderApp("/jobs/11/inspector");
    await screen.findByRole("heading", { level: 1, name: "Photosynthesis" });
    expect(section("Summary")).toHaveTextContent("The job has not finished yet. The stages appear here when it is done.");
    expect(screen.queryByRole("region", { name: "Stages" })).not.toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Checks and where to tune" })).not.toBeInTheDocument();
    expect(section("Item history")).toHaveTextContent("No item has been regenerated or re-checked yet.");
  });

  it("says when the set is gone", async () => {
    serveInspector();
    renderApp("/jobs/99/inspector");
    expect(await screen.findByText("There is no question set 99.")).toBeInTheDocument();
  });

  it("says when the address is not a set", async () => {
    serveInspector();
    renderApp("/jobs/abc/inspector");
    expect(await screen.findByText("There is no question set abc.")).toBeInTheDocument();
  });

  it("shows the server's sentence when the document fails", async () => {
    serveInspector();
    server.use(http.get("*/api/jobs/:id/inspector", () => problem(429, "rate_limited", "Too many requests. Wait a minute, then try again.")));
    renderApp("/jobs/11/inspector");
    expect(await screen.findByText("Too many requests. Wait a minute, then try again.")).toBeInTheDocument();
  });

  it("sends a signed-out browser to sign in", async () => {
    serveInspector();
    server.use(http.get("*/api/jobs/:id/inspector", () => unauthorized()));
    const { router } = renderApp("/jobs/11/inspector");
    await waitFor(() => expect(router.state.location.pathname).toBe("/login"));
    expect(router.state.location.search).toBe("?next=%2Fjobs%2F11%2Finspector");
  });
});
