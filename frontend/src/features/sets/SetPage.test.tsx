import { act, screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { beforeAll, afterEach, describe, expect, it, vi } from "vitest";
import type { Item, JobStatus, Task } from "../../api/types";
import { jobStatus } from "../../test/fixtures/jobs";
import { problem } from "../../test/msw/handlers";
import { server } from "../../test/msw/server";
import { renderApp } from "../../test/render";
import { failingItem, item, linkShare, noShare, reroll, scenario, setView, task } from "./test/fixtures";
import { answer, serveSet } from "./test/handlers";

/** A stand-in EventSource the test drives by hand. */
class FakeEventSource {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSED = 2;
  static instances: FakeEventSource[] = [];
  readonly url: string;
  readyState = FakeEventSource.OPEN;
  onmessage: ((event: MessageEvent<string>) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;

  /** @param url the stream URL */
  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }

  /** Named events are not used by these tests. */
  addEventListener(): void {}

  close(): void {
    this.readyState = FakeEventSource.CLOSED;
  }

  /** @param job a status the server sends */
  send(job: JobStatus): void {
    this.onmessage?.(new MessageEvent("message", { data: JSON.stringify(job) }));
  }
}

/** @return a promise and the function that settles it */
function deferred() {
  let release: () => void = () => undefined;
  const promise = new Promise<void>((resolve) => {
    release = resolve;
  });
  return { promise, release };
}

/**
 * @param id the item id
 * @return the question card with that id
 */
async function card(id: number): Promise<HTMLElement> {
  return waitFor(() => {
    const element = document.getElementById(`item-${id}`);
    if (!element) {
      throw new Error(`no card item-${id}`);
    }
    return element;
  });
}

/**
 * @param fields a task result
 * @return it as the generated type has it (the contract leaves the result's members open)
 */
function taskResult(fields: Record<string, unknown>): Task["result"] {
  return fields as unknown as Task["result"];
}

/** Actions while a task runs: none. */
const noActions: Item["actions"] = {
  edit: false,
  regenerate: false,
  delete: false,
  restore: false,
  revert: false,
  keep: false,
  unkeep: false,
  reroll: false,
};

afterEach(() => {
  vi.unstubAllGlobals();
  FakeEventSource.instances = [];
});

describe("Set page", () => {
  // Load the page chunk once up front so the first test does not race a cold lazy import
  // while the whole suite runs in parallel.
  beforeAll(async () => {
    await import("./SetPage");
  }, 30_000);

  it("follows a running set live and closes the stream once it is done", async () => {
    vi.stubGlobal("EventSource", FakeEventSource);
    const running = setView({
      job: jobStatus(),
      items: [],
      counts: { all: 0, passed: 0, failed: 0, deleted: 0 },
      result_line: null,
      can_reroll: false,
      progress: {
        status: "running",
        percent: 40,
        stage: "Writing question 4 of 10",
        started_at: "2026-11-20T09:00:02+00:00",
        busy_text: null,
      },
      practice: { ...noShare, available: false },
    });
    const store = serveSet(running);
    renderApp("/jobs/12");

    expect(await screen.findByRole("heading", { level: 2, name: "Making the questions" })).toBeInTheDocument();
    expect(screen.getByText("40%")).toBeInTheDocument();
    expect(screen.getByText("Writing question 4 of 10")).toBeInTheDocument();
    expect(screen.queryByRole("navigation", { name: "Show" })).not.toBeInTheDocument();

    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const source = FakeEventSource.instances[0];
    expect(source.url).toBe("/api/jobs/12/events");

    act(() => source.send(jobStatus({ progress: 0.8, stage_text: "Checking question 2 of 10" })));
    expect(await screen.findByText("80%")).toBeInTheDocument();
    expect(screen.getByText("Checking question 2 of 10")).toBeInTheDocument();

    store.view = setView();
    act(() => source.send(store.view.job));
    expect(source.readyState).toBe(FakeEventSource.CLOSED);
    expect(await screen.findByText("1 of 2 questions")).toBeInTheDocument();
    expect(screen.queryByText("Making the questions")).not.toBeInTheDocument();
  });

  it("shows a finished set: head, notes, filters, export links and cards", async () => {
    serveSet(setView());
    const { user } = renderApp("/jobs/12");

    expect(await screen.findByRole("heading", { level: 1, name: "Photosynthesis" })).toBeInTheDocument();
    expect(screen.getByText("Question set · Whole lesson")).toBeInTheDocument();
    expect(screen.getByText("2 questions asked for")).toBeInTheDocument();
    expect(screen.getByText("Single answer, 4 options")).toBeInTheDocument();
    expect(screen.getByText("Keys: A 1 · B 1 · C 0 · D 0.")).toBeInTheDocument();
    expect(screen.getByText(/passed every check, 1 min 35 s\./)).toBeInTheDocument();
    await waitFor(() => expect(document.title).toBe("Photosynthesis · Thai-QGen"));

    const tabs = screen.getByRole("navigation", { name: "Show" });
    expect(within(tabs).getByRole("link", { name: "All 2" })).toHaveAttribute("aria-current", "page");
    expect(within(tabs).getByRole("link", { name: "Needs review 1" })).toHaveAttribute("href", "/jobs/12?show=failed");

    await user.click(screen.getByRole("button", { name: "Export" }));
    const word = await screen.findByRole("link", { name: /Export to Word document/ });
    expect(word).toHaveAttribute("href", "/api/jobs/12/exports/docx");
    expect(screen.getByRole("link", { name: /Export as Wayground \(Quizizz\) spreadsheet/ })).toHaveAttribute(
      "href",
      "/api/jobs/12/exports/wayground",
    );
    expect(screen.getAllByRole("link", { name: /^Export (to|as) / })).toHaveLength(7);
    expect(screen.getByText("Holds the 2 questions shown.")).toBeInTheDocument();

    const passing = await card(101);
    expect(within(passing).getByRole("img", { name: "the answer" })).toBeInTheDocument();
    expect(within(passing).getByRole("button", { name: "Passed" })).toHaveAttribute("aria-expanded", "false");
    expect(passing.querySelector("mark")).toHaveTextContent("Plants take in carbon dioxide through their leaves.");

    const failing = await card(102);
    expect(within(failing).getByRole("button", { name: "Needs review" })).toHaveAttribute("aria-expanded", "true");
    const rows = within(failing).getAllByRole("listitem").filter((row) => row.hasAttribute("data-check"));
    expect(rows.map((row) => row.getAttribute("data-check"))).toEqual(["answerable", "length_cue", "evidence"]);
    expect(within(failing).getByText("The second model chose B.")).toBeInTheDocument();
    expect(within(failing).getByRole("button", { name: "Keep anyway" })).toBeEnabled();
  });

  it("keeps the filter in the export links and says when nothing matches", async () => {
    serveSet(setView({ show: "failed", items: [], counts: { all: 2, passed: 2, failed: 0, deleted: 0 } }));
    const { user } = renderApp("/jobs/12?show=failed");
    expect(await screen.findByText("No questions here")).toBeInTheDocument();
    expect(screen.getByText("None of them needs review.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Needs review 0" })).toHaveAttribute("aria-current", "page");
    await user.click(screen.getByRole("button", { name: "Export" }));
    expect(await screen.findByRole("link", { name: /Export as JSON/ })).toHaveAttribute(
      "href",
      "/api/jobs/12/exports/json?show=failed",
    );
    expect(screen.getByText("Holds the 0 questions shown (Needs review).")).toBeInTheDocument();
  });

  it("shows a question busy at once on Regenerate, then the result as a toast", async () => {
    const store = serveSet(setView());
    const gate = deferred();
    const queued = task();
    answer(store, "post", "/api/items/:id/regenerations", async () => {
      await gate.promise;
      return HttpResponse.json({ item: failingItem({ task: queued, actions: noActions }), task: queued }, { status: 202 });
    });
    server.use(
      http.get("*/api/tasks/40", () =>
        HttpResponse.json(
          task({ status: "done", active: false, result: taskResult({ changed: true, passed: true }), finished_at: "2026-11-20T10:01:00+00:00" }),
        ),
      ),
    );
    const { user } = renderApp("/jobs/12");
    const target = await card(102);
    await user.click(within(target).getByRole("button", { name: "Regenerate" }));

    expect(within(target).getByRole("status")).toHaveTextContent("Writing a new version of question 2…");
    expect(target).toHaveAttribute("aria-busy", "true");
    expect(within(target).getByRole("button", { name: "Delete" })).toBeDisabled();

    store.view = setView({ items: [item(), failingItem({ task: queued, actions: noActions })] });
    gate.release();
    expect(await within(target).findByText(/Writing a new version of question 2 \(waiting for the app\)…/)).toBeInTheDocument();

    store.view = setView({ items: [item(), failingItem({ passed: true, verdict: "passed", actions: { ...noActions, edit: true } })] });
    expect(
      await screen.findByText("Question 2 rewritten. It passes every check.", undefined, { timeout: 5000 }),
    ).toBeInTheDocument();
    expect(store.log).toEqual([{ method: "POST", path: "/api/items/102/regenerations", body: null }]);
  });

  it("deletes a question at once, then Undo restores it", async () => {
    const store = serveSet(setView());
    const gate = deferred();
    const deletedItem = item({ deleted: true, actions: { ...noActions, restore: true } });
    answer(store, "delete", "/api/items/:id", async () => {
      await gate.promise;
      return HttpResponse.json({ item: deletedItem, task: null });
    });
    answer(store, "post", "/api/items/:id/restore", () => HttpResponse.json({ item: item(), task: null }));
    const { user } = renderApp("/jobs/12");
    await user.click(within(await card(101)).getByRole("button", { name: "Delete" }));

    // Before the server answers, the card has left the list for the deleted questions.
    const deletedToggle = await screen.findByRole("button", { name: "Deleted questions (1)" });
    expect(deletedToggle).toHaveAttribute("aria-expanded", "false");
    expect(document.getElementById("item-101")).not.toBeVisible();
    await waitFor(() => expect(document.activeElement?.id).toBe("item-102"));

    store.view = setView({
      items: [failingItem()],
      deleted: [deletedItem],
      counts: { all: 1, passed: 0, failed: 1, deleted: 1 },
      result_line: { passed: 0, all: 2, seconds: 95, deleted: 1 },
    });
    gate.release();
    const toast = await screen.findByText("Question 1 deleted.");
    store.view = setView();
    await user.click(within(toast.closest(".toast") as HTMLElement).getByRole("button", { name: "Undo" }));
    expect(await screen.findByText("Question 1 is back.")).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByRole("button", { name: /Deleted questions/ })).not.toBeInTheDocument());
    expect(store.log.map((entry) => `${entry.method} ${entry.path}`)).toEqual([
      "DELETE /api/items/101",
      "POST /api/items/101/restore",
    ]);
  });

  it("keeps a failing question, and Undo keep reverses it", async () => {
    const store = serveSet(setView());
    const kept = failingItem({ kept: true, passed: true, verdict: "passed", actions: { ...noActions, unkeep: true, edit: true } });
    answer(store, "put", "/api/items/:id/keep", () => {
      store.view = setView({ items: [item(), kept] });
      return HttpResponse.json({ item: kept, task: null });
    });
    answer(store, "delete", "/api/items/:id/keep", () => {
      store.view = setView();
      return HttpResponse.json({ item: failingItem(), task: null });
    });
    const { user } = renderApp("/jobs/12");
    await user.click(within(await card(102)).getByRole("button", { name: "Keep anyway" }));

    // The returned question replaces the card at once.
    expect(await within(await card(102)).findByText("Kept by you.")).toBeInTheDocument();
    const toast = await screen.findByText("Question 2 kept: it counts as passed.");
    await user.click(within(toast.closest(".toast") as HTMLElement).getByRole("button", { name: "Undo" }));
    expect(await screen.findByText("Question 2 is no longer kept.")).toBeInTheDocument();
    expect(store.log.map((entry) => `${entry.method} ${entry.path}`)).toEqual([
      "PUT /api/items/102/keep",
      "DELETE /api/items/102/keep",
    ]);
  });

  it("reverts an edit, and Undo sends the edited version back", async () => {
    const edited = item({
      edited: true,
      stem: "Which gas do leaves take in?",
      original: { stem: "What gas do plants take in for photosynthesis?", options: item().options, answer_indices: [1], rationale: item().rationale },
      actions: { ...passingActionsWithRevert() },
    });
    const store = serveSet(setView({ items: [edited, failingItem()] }));
    answer(store, "post", "/api/items/:id/revert", () => HttpResponse.json({ item: item(), task: null }));
    answer(store, "patch", "/api/items/:id", () =>
      HttpResponse.json({ item: { ...edited, task: task({ kind: "recheck", target: "101" }) }, task: task({ kind: "recheck", target: "101" }) }),
    );
    server.use(http.get("*/api/tasks/40", () => HttpResponse.json(task({ kind: "recheck", target: "101" }))));
    const { user } = renderApp("/jobs/12");
    const target = await card(101);
    expect(within(target).getByRole("button", { name: "The generated original" })).toBeInTheDocument();
    await user.click(within(target).getByRole("button", { name: "Revert to original" }));
    const toast = await screen.findByText("Question 1 is back to the generated original.");
    await user.click(within(toast.closest(".toast") as HTMLElement).getByRole("button", { name: "Undo" }));
    expect(await screen.findByText("Your edit of question 1 is back. Checking it again.")).toBeInTheDocument();
    expect(store.log[1]).toEqual({
      method: "PATCH",
      path: "/api/items/101",
      body: { stem: "Which gas do leaves take in?", rationale: item().rationale, options: item().options, answer_index: 1 },
    });
  });

  it("starts a reroll for one question or for every failing one", async () => {
    const store = serveSet(setView());
    answer(store, "post", "/api/jobs/:id/reroll", () => HttpResponse.json({ reroll: null }, { status: 202 }));
    const { user } = renderApp("/jobs/12");
    await user.click(within(await card(102)).getByRole("button", { name: "Reroll until it passes" }));
    await waitFor(() => expect(store.log).toHaveLength(1));
    await user.click(await screen.findByRole("button", { name: "Reroll failed questions until they pass" }));
    await waitFor(() => expect(store.log).toHaveLength(2));
    expect(store.log).toEqual([
      { method: "POST", path: "/api/jobs/12/reroll", body: { items: [102] } },
      { method: "POST", path: "/api/jobs/12/reroll", body: null },
    ]);
  });

  it("says why a reroll could not start", async () => {
    const store = serveSet(setView());
    answer(store, "post", "/api/jobs/:id/reroll", () =>
      problem(409, "conflict", "Wait for the set to finish before rerolling its questions."),
    );
    const { user } = renderApp("/jobs/12");
    await user.click(await screen.findByRole("button", { name: "Reroll failed questions until they pass" }));
    expect(
      await screen.findByText("Couldn't start the reroll: Wait for the set to finish before rerolling its questions."),
    ).toBeInTheDocument();
  });

  it("shows the reroll panel while a reroll runs, and Stop asks the server", async () => {
    const running = reroll();
    const store = serveSet(setView({ reroll: running, job: { ...setView().job, reroll: running } }));
    answer(store, "delete", "/api/jobs/:id/reroll", () => HttpResponse.json({ reroll: reroll({ stopped: true }) }));
    const { user } = renderApp("/jobs/12");
    const panel = await screen.findByRole("region", { name: "Reroll" });
    expect(within(panel).getByRole("status")).toHaveTextContent("Rerolling · try 3 · 2 of 4 still failing");
    expect(panel).toHaveTextContent("Up to 20 tries each.");
    expect(screen.queryByRole("button", { name: "Reroll failed questions until they pass" })).not.toBeInTheDocument();
    await user.click(within(panel).getByRole("button", { name: "Stop" }));
    expect(await within(panel).findByText("Stopping · the try that is running finishes first")).toBeInTheDocument();
    expect(within(panel).queryByRole("button", { name: "Stop" })).not.toBeInTheDocument();
    expect(store.log).toEqual([{ method: "DELETE", path: "/api/jobs/12/reroll", body: null }]);
  });

  it("groups a scenario set's questions under their scenario", async () => {
    const view = setView({
      question_style: "scenario",
      scenarios: [scenario()],
      items: [item({ scenario_id: 7, evidence_scenario: "its leaves turn pale" }), failingItem({ scenario_id: 7 })],
    });
    const store = serveSet(view);
    const scenarioTask = task({ kind: "scenario-regenerate", target: "7" });
    answer(store, "post", "/api/scenarios/:id/regenerations", () => {
      store.view = { ...view, scenarios: [scenario({ task: scenarioTask })] };
      return HttpResponse.json({ scenario: scenario({ task: scenarioTask }), task: scenarioTask }, { status: 202 });
    });
    server.use(http.get("*/api/tasks/40", () => HttpResponse.json(task({ kind: "scenario-regenerate", target: "7" }))));
    const { user } = renderApp("/jobs/12");
    const group = await screen.findByRole("region", { name: "A plant on the windowsill" });
    expect(within(group).getByText("Scenario 1")).toBeInTheDocument();
    expect(within(group).getByText("After a week in a dark cupboard its leaves turn pale.")).toBeInTheDocument();
    expect(within(group).getByText("Questions 1–2 refer to this scenario.")).toBeInTheDocument();
    expect(within(group).getByText("The text names the answer.")).toBeVisible();
    expect(group.querySelectorAll(".q-card")).toHaveLength(2);
    expect(within(group).getByText("its leaves turn pale")).toBeInTheDocument();
    expect(within(group).getByRole("link", { name: "Edit scenario" })).toHaveAttribute("href", "/jobs/12/scenarios/7/edit");

    await user.click(within(group).getByRole("button", { name: "Regenerate scenario" }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent("Write this scenario and its 2 questions again?");
    await user.click(within(dialog).getByRole("button", { name: "Write it again" }));
    expect(await within(group).findByText("Writing this scenario and its questions again (waiting for the app)…")).toBeInTheDocument();
    expect(store.log).toEqual([{ method: "POST", path: "/api/scenarios/7/regenerations", body: null }]);
  });

  it("makes a practice link, then stops it after confirming", async () => {
    const store = serveSet(setView());
    answer(store, "put", "/api/jobs/:id/share", linkShare);
    answer(store, "delete", "/api/jobs/:id/share", noShare);
    const { user } = renderApp("/jobs/12");
    const panel = await screen.findByRole("region", { name: "Practice link" });
    expect(panel).toHaveTextContent(
      "Students see the 2 questions of this set that are not deleted, including 1 that need review, with their answers",
    );
    expect(within(panel).getByRole("link", { name: "Preview" })).toHaveAttribute("href", "/jobs/12/practice");
    await user.click(within(panel).getByRole("button", { name: "Make a practice link" }));
    expect(await within(panel).findByRole("textbox", { name: "Practice link" })).toHaveValue(linkShare.url);

    await user.click(within(panel).getByRole("button", { name: "Stop sharing" }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent("Stop this practice link? It stops working at once.");
    await user.click(within(dialog).getByRole("button", { name: "Stop sharing" }));
    expect(await within(panel).findByRole("button", { name: "Make a practice link" })).toBeInTheDocument();
    expect(store.log.map((entry) => `${entry.method} ${entry.path}`)).toEqual([
      "PUT /api/jobs/12/share",
      "DELETE /api/jobs/12/share",
    ]);
  });

  it("focuses the card the address names", async () => {
    serveSet(setView());
    renderApp("/jobs/12#item-102");
    await card(102);
    await waitFor(() => expect(document.activeElement?.id).toBe("item-102"));
  });

  it("says when the set does not exist", async () => {
    server.use(
      http.get("*/api/jobs/:id/view", () => problem(404, "not_found", "There is no question set 99.")),
      http.get("*/api/jobs/:id", () => problem(404, "not_found", "There is no question set 99.")),
    );
    renderApp("/jobs/99");
    expect(await screen.findByText("There is no question set 99.")).toBeInTheDocument();
  });
});

/** @return the actions of an edited question: revert as well */
function passingActionsWithRevert(): Item["actions"] {
  return { ...noActions, edit: true, regenerate: true, delete: true, revert: true };
}
