import { screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { beforeAll, describe, expect, it } from "vitest";
import { problem } from "../../../test/msw/handlers";
import { server } from "../../../test/msw/server";
import { renderApp } from "../../../test/render";
import { failingItem, item, scenario, setView, task } from "../test/fixtures";
import { answer, serveSet } from "../test/handlers";

/**
 * Serves one question for its edit page.
 *
 * @param question the question
 */
function serveItem(question: ReturnType<typeof item>) {
  server.use(
    http.get("*/api/items/:id", () =>
      HttpResponse.json({ item: question, job_id: 12, set_name: "Photosynthesis", set_lang: "en" }),
    ),
  );
}

describe("Edit question", () => {
  // Load the page chunk once up front so the first test does not race a cold lazy import
  // while the whole suite runs in parallel.
  beforeAll(async () => {
    await import("./EditItemPage");
    await import("./EditScenarioPage");
  }, 30_000);

  it("fills the form, saves the edit and goes back to the card with a toast", async () => {
    const store = serveSet(setView());
    serveItem(failingItem());
    const recheck = task({ kind: "recheck", target: "102" });
    answer(store, "patch", "/api/items/:id", () => HttpResponse.json({ item: failingItem({ edited: true }), task: recheck }));
    server.use(http.get("*/api/tasks/40", () => HttpResponse.json(recheck)));
    const { user, router } = renderApp("/jobs/12/items/102/edit");

    expect(await screen.findByRole("heading", { level: 1, name: "Edit question 2" })).toBeInTheDocument();
    expect(screen.getByText("Question set 12")).toBeInTheDocument();
    await waitFor(() => expect(document.title).toBe("Edit question 2 · Thai-QGen"));
    expect(screen.getByRole("link", { name: "Back to the question set" })).toHaveAttribute("href", "/jobs/12#item-102");
    expect(screen.getByLabelText("Question")).toHaveValue("Why do leaves look green?");
    expect(screen.getByLabelText("Option A")).toHaveValue("They reflect green light");
    expect(screen.getByRole("radio", { name: "A is the answer" })).toBeChecked();
    const aside = screen.getByRole("complementary", { name: "Source sentence" });
    expect(aside).toHaveTextContent("Plants take in carbon dioxide through their leaves.");

    const stem = screen.getByLabelText("Question");
    await user.clear(stem);
    await user.type(stem, "Why are most leaves green?");
    await user.click(screen.getByRole("radio", { name: "C is the answer" }));
    await user.click(screen.getByRole("button", { name: "Save and check again" }));

    expect(await screen.findByText("Question 2 saved. Checking it again.")).toBeInTheDocument();
    await waitFor(() => expect(router.state.location.pathname).toBe("/jobs/12"));
    expect(router.state.location.hash).toBe("#item-102");
    expect(store.log).toEqual([
      {
        method: "PATCH",
        path: "/api/items/102",
        body: {
          stem: "Why are most leaves green?",
          rationale: "Chlorophyll reflects green light and absorbs red and blue.",
          options: failingItem().options,
          answer_index: 2,
        },
      },
    ]);
  });

  it("puts the server's validation message next to the field it names", async () => {
    const store = serveSet(setView());
    serveItem(item());
    answer(store, "patch", "/api/items/:id", () =>
      problem(400, "invalid_request", "The rationale can't be empty.", "rationale"),
    );
    const { user } = renderApp("/jobs/12/items/101/edit");
    const rationale = await screen.findByLabelText("Why it is right");
    await user.clear(rationale);
    await user.click(screen.getByRole("button", { name: "Save and check again" }));
    const message = await screen.findByText("The rationale can't be empty.");
    expect(rationale).toHaveAttribute("aria-invalid", "true");
    expect(rationale.getAttribute("aria-describedby")).toBe(message.id);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("shows an option problem inside the options and a field-less one above the form", async () => {
    const store = serveSet(setView());
    serveItem(item());
    let calls = 0;
    answer(store, "patch", "/api/items/:id", () => {
      calls += 1;
      return calls === 1
        ? problem(400, "invalid_request", "The four options must all be different.", "options")
        : problem(403, "cross_site", "Refused: this request came from another site.");
    });
    const { user } = renderApp("/jobs/12/items/101/edit");
    await user.click(await screen.findByRole("button", { name: "Save and check again" }));
    const group = screen.getByRole("group", { name: "Options" });
    expect(await within(group).findByText("The four options must all be different.")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Save and check again" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Refused: this request came from another site.");
  });

  it("edits a select-all question with checkboxes", async () => {
    const store = serveSet(setView());
    serveItem(
      item({ type: "multi", answer_index: null, answer_indices: [0, 1], answers: ["A", "B"], tags: "Select all · What" }),
    );
    answer(store, "patch", "/api/items/:id", () => HttpResponse.json({ item: item(), task: null }));
    const { user } = renderApp("/jobs/12/items/101/edit");
    expect(
      await screen.findByText("Tick the letter of every right answer, and leave at least one wrong."),
    ).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: "A is a right answer" })).toBeChecked();
    await user.click(screen.getByRole("checkbox", { name: "A is a right answer" }));
    await user.click(screen.getByRole("checkbox", { name: "D is a right answer" }));
    await user.click(screen.getByRole("button", { name: "Save and check again" }));
    await waitFor(() => expect(store.log).toHaveLength(1));
    expect(store.log[0].body).toMatchObject({ answer_indices: [1, 3] });
    expect(await screen.findByText("Question 1 saved.")).toBeInTheDocument();
  });

  it("edits a true-or-false statement with its own two options", async () => {
    const store = serveSet(setView());
    serveItem(
      item({ type: "true_false", options: ["True", "False"], answer_index: 0, answer_indices: [0], stem: "Leaves take in oxygen only." }),
    );
    answer(store, "patch", "/api/items/:id", () => HttpResponse.json({ item: item(), task: null }));
    const { user } = renderApp("/jobs/12/items/101/edit");
    expect(await screen.findByLabelText("Statement")).toHaveValue("Leaves take in oxygen only.");
    const group = screen.getByRole("group", { name: "Is the statement true?" });
    await user.click(within(group).getByRole("radio", { name: "False" }));
    await user.click(screen.getByRole("button", { name: "Save and check again" }));
    await waitFor(() => expect(store.log).toHaveLength(1));
    expect(store.log[0].body).toEqual({
      stem: "Leaves take in oxygen only.",
      rationale: item().rationale,
      answer_index: 1,
    });
  });

  it("says when the question does not exist", async () => {
    server.use(http.get("*/api/items/:id", () => problem(404, "not_found", "There is no question 5.")));
    renderApp("/jobs/12/items/5/edit");
    expect(await screen.findByText("There is no question 5.")).toBeInTheDocument();
  });
});

describe("Edit scenario", () => {
  it("lists its questions, saves the edit and goes back to the scenario", async () => {
    const store = serveSet(setView({ question_style: "scenario", scenarios: [scenario()] }));
    server.use(
      http.get("*/api/scenarios/:id", () =>
        HttpResponse.json({
          scenario: scenario(),
          items: [
            { item_id: 101, number: 1, stem: "What gas do plants take in for photosynthesis?", lang: "en" },
            { item_id: 102, number: 2, stem: "Why do leaves look green?", lang: "en" },
          ],
          job_id: 12,
          set_name: "Photosynthesis",
          set_lang: "en",
        }),
      ),
    );
    answer(store, "patch", "/api/scenarios/:id", () =>
      HttpResponse.json({ scenario: scenario({ edited: true }), task: task({ kind: "scenario-recheck", target: "7" }) }),
    );
    server.use(http.get("*/api/tasks/40", () => HttpResponse.json(task({ kind: "scenario-recheck", target: "7" }))));
    const { user, router } = renderApp("/jobs/12/scenarios/7/edit");

    expect(await screen.findByRole("heading", { level: 1, name: "Edit scenario 1" })).toBeInTheDocument();
    const aside = screen.getByRole("complementary", { name: "Its questions" });
    expect(within(aside).getByText("Questions 1–2")).toBeInTheDocument();
    expect(within(aside).getAllByRole("listitem")).toHaveLength(2);
    expect(
      screen.getByText(/checks the scenario and its 2 questions again, so their status describes what you wrote\./),
    ).toBeInTheDocument();

    const title = screen.getByLabelText("Title");
    await user.clear(title);
    await user.type(title, "A plant in the dark");
    await user.click(screen.getByRole("button", { name: "Save and check again" }));
    expect(await screen.findByText("Scenario 1 saved. Checking it again.")).toBeInTheDocument();
    await waitFor(() => expect(router.state.location.hash).toBe("#scenario-7"));
    expect(store.log[0]).toEqual({
      method: "PATCH",
      path: "/api/scenarios/7",
      body: { title: "A plant in the dark", text: scenario().text },
    });
  });

  it("puts an empty-title message next to the title", async () => {
    const store = serveSet(setView());
    server.use(
      http.get("*/api/scenarios/:id", () =>
        HttpResponse.json({ scenario: scenario(), items: [], job_id: 12, set_name: "Photosynthesis", set_lang: "en" }),
      ),
    );
    answer(store, "patch", "/api/scenarios/:id", () => problem(400, "invalid_request", "The title can't be empty.", "title"));
    const { user } = renderApp("/jobs/12/scenarios/7/edit");
    const title = await screen.findByLabelText("Title");
    expect(screen.getByRole("heading", { level: 2, name: "Questions 1–2" })).toBeInTheDocument();
    await user.clear(title);
    await user.click(screen.getByRole("button", { name: "Save and check again" }));
    const message = await screen.findByText("The title can't be empty.");
    expect(title.getAttribute("aria-describedby")).toContain(message.id);
  });
});
