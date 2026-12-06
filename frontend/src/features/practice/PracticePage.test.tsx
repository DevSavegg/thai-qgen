import { screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { beforeAll, describe, expect, expectTypeOf, it } from "vitest";
import type { Practice, paths } from "../../api/types";
import { problem } from "../../test/msw/handlers";
import { server } from "../../test/msw/server";
import { renderApp } from "../../test/render";
import { groupQuestions, isRight } from "./practice";

/** A shared set: a scenario with two questions, then one select-all question. */
const practice = {
  name: "Photosynthesis",
  lang: "en",
  preview: false,
  job_id: null,
  scenarios: [
    {
      id: 7,
      number: 1,
      title: "A plant on the windowsill",
      text: "A student keeps a plant on a sunny windowsill.\nAfter a week in a dark cupboard its leaves turn pale.",
      lang: "en",
    },
  ],
  questions: [
    {
      number: 1,
      type: "single",
      stem: "What does the plant lack in the cupboard?",
      options: ["Water", "Light", "Soil", "Air"],
      hint: "Choose one answer.",
      answers: [1],
      keys: ["Light"],
      rationale: "Without light the leaves cannot make chlorophyll.",
      source: "Leaves need light to make chlorophyll.",
      lang: "en",
      scenario_id: 7,
    },
    {
      number: 2,
      type: "true_false",
      stem: "The pale leaves are a sign of too much water.",
      options: ["True", "False"],
      hint: "True or false?",
      answers: [1],
      keys: ["False"],
      rationale: "The cause is the missing light.",
      source: null,
      lang: "en",
      scenario_id: 7,
    },
    {
      number: 3,
      type: "multi",
      stem: "Which of these does photosynthesis need?",
      options: ["Light", "Carbon dioxide", "Salt", "Water"],
      hint: "Choose every answer that is right.",
      answers: [0, 1, 3],
      keys: ["Light", "Carbon dioxide", "Water"],
      rationale: "Light, carbon dioxide and water go in; sugar and oxygen come out.",
      source: "Plants use light, carbon dioxide and water.",
      lang: "en",
      scenario_id: null,
    },
  ],
} satisfies Practice;

/**
 * @param n a question number
 * @return its practice card
 */
function question(n: number): HTMLElement {
  const element = document.getElementById(`question-${n}`);
  if (!element) {
    throw new Error(`no question ${n}`);
  }
  return element;
}

describe("practice logic", () => {
  // Load the page chunk once up front so the first test does not race a cold lazy import
  // while the whole suite runs in parallel.
  beforeAll(async () => {
    await import("./PracticePage");
  }, 30_000);

  it("groups questions under their scenario and checks exact key sets", () => {
    const groups = groupQuestions(practice.questions, practice.scenarios);
    expect(groups.map((group) => [group.scenario?.id ?? null, group.indices])).toEqual([
      [7, [0, 1]],
      [null, [2]],
    ]);
    expect(isRight([1], [1])).toBe(true);
    expect(isRight([0, 1], [0, 1, 3])).toBe(false);
    expect(isRight([3, 1, 0], [0, 1, 3])).toBe(true);
  });

  it("follows the contract: no server-side check operation, so checking happens in the page", () => {
    // openapi.yaml defines GET /api/practice/{token} only; a check operation would be a path
    // under it. Should one be added, this fails to compile and the page must stop reading keys.
    type PracticePaths = Extract<keyof paths, `/api/practice/${string}`>;
    expectTypeOf<PracticePaths>().toEqualTypeOf<"/api/practice/{token}">();
    expectTypeOf<paths["/api/practice/{token}"]["post"]>().toEqualTypeOf<undefined>();
    expectTypeOf<paths["/api/practice/{token}"]["put"]>().toEqualTypeOf<undefined>();
  });
});

describe("Practice page", () => {
  it("runs one question at a time and never shows an answer before Check", async () => {
    server.use(http.get("*/api/practice/:token", () => HttpResponse.json(practice)));
    const { user } = renderApp("/p/token-1");

    expect(await screen.findByRole("heading", { level: 1, name: "Photosynthesis" })).toBeInTheDocument();
    expect(screen.getByText(/^3 questions\. Answer, then check/)).toBeInTheDocument();
    await waitFor(() => expect(document.title).toBe("Practice: Photosynthesis · Thai-QGen"));
    expect(screen.getByRole("radio", { name: "One at a time" })).toBeChecked();

    // Only the first question and its scenario show, and nothing reveals the key yet.
    expect(question(1)).toBeVisible();
    expect(question(2)).not.toBeVisible();
    expect(question(3)).not.toBeVisible();
    expect(screen.getByRole("heading", { level: 2, name: "A plant on the windowsill" })).toBeVisible();
    expect(document.querySelector(".is-key, .is-wrong")).toBeNull();
    expect(screen.queryByText(/^The answers?: /)).not.toBeInTheDocument();
    expect(screen.queryByText(practice.questions[0].rationale)).not.toBeInTheDocument();

    const first = within(question(1));
    await user.click(first.getByRole("button", { name: "Check" }));
    expect(first.getByText("Choose an answer first.")).toBeInTheDocument();
    expect(screen.queryByText(/^The answers?: /)).not.toBeInTheDocument();

    await user.click(first.getByRole("radio", { name: "Water" }));
    await user.click(first.getByRole("button", { name: "Check" }));
    expect(first.getByText("Not quite.")).toBeInTheDocument();
    expect(first.getByText("The answer:").parentElement).toHaveTextContent("The answer: Light");
    expect(first.getByText("Leaves need light to make chlorophyll.")).toBeInTheDocument();
    expect(first.getByRole("radio", { name: "Water" })).toBeDisabled();
    expect(first.getByRole("radio", { name: "Light" }).closest("label")).toHaveClass("is-key");
    expect(first.getByRole("radio", { name: "Water" }).closest("label")).toHaveClass("is-wrong");
    expect(screen.getByText("0 of 1 right so far.")).toBeInTheDocument();

    await user.click(first.getByRole("button", { name: "Next question" }));
    expect(question(1)).not.toBeVisible();
    const second = within(question(2));
    await waitFor(() => expect(second.getByRole("radio", { name: "True" })).toHaveFocus());
    await user.click(second.getByRole("radio", { name: "False" }));
    await user.click(second.getByRole("button", { name: "Check" }));
    expect(second.getByText("Right.")).toBeInTheDocument();

    await user.click(second.getByRole("button", { name: "Next question" }));
    expect(screen.getByRole("heading", { level: 2, name: "A plant on the windowsill", hidden: true })).not.toBeVisible();
    const third = within(question(3));
    for (const name of ["Light", "Carbon dioxide", "Water"]) {
      await user.click(third.getByRole("checkbox", { name }));
    }
    await user.click(third.getByRole("button", { name: "Check" }));
    expect(third.getByText("The answers:")).toBeInTheDocument();
    expect(third.getByText("Light; Carbon dioxide; Water")).toBeInTheDocument();
    expect(third.queryByRole("button", { name: "Next question" })).not.toBeInTheDocument();
    expect(screen.getByText("2 of 3 right. That's every question.")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Start again" }));
    expect(question(1)).toBeVisible();
    expect(within(question(1)).getByRole("radio", { name: "Water" })).not.toBeChecked();
    expect(document.querySelector(".practice-score")).toBeEmptyDOMElement();
    expect(document.querySelector(".is-key, .is-wrong")).toBeNull();
  });

  it("checks every answer at once and counts the unanswered ones", async () => {
    server.use(http.get("*/api/practice/:token", () => HttpResponse.json(practice)));
    const { user } = renderApp("/p/token-1");
    await user.click(await screen.findByRole("radio", { name: "All at once" }));
    expect(question(1)).toBeVisible();
    expect(question(2)).toBeVisible();
    expect(question(3)).toBeVisible();
    expect(screen.queryByText(/^The answers?: /)).not.toBeInTheDocument();

    await user.click(within(question(1)).getByRole("radio", { name: "Light" }));
    await user.click(within(question(3)).getByRole("checkbox", { name: "Salt" }));
    await user.click(screen.getByRole("button", { name: "Check all answers" }));
    expect(within(question(1)).getByText("Right.")).toBeInTheDocument();
    expect(within(question(3)).getByText("Not quite.")).toBeInTheDocument();
    expect(within(question(2)).getByRole("button", { name: "Check" })).toBeInTheDocument();
    expect(screen.getByText("1 of 2 right so far. 1 not answered yet.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Next question" })).not.toBeInTheDocument();
  });

  it("says when a practice link does not work", async () => {
    server.use(http.get("*/api/practice/:token", () => problem(404, "not_found", "This practice link doesn't work")));
    renderApp("/p/gone");
    expect(await screen.findByText("This practice link doesn't work")).toBeInTheDocument();
    expect(screen.getByText("The teacher may have stopped it. Ask them for a new one.")).toBeInTheDocument();
  });

  it("says when a practice link was opened too often", async () => {
    server.use(http.get("*/api/practice/:token", () => problem(429, "rate_limited", "Too many requests.")));
    renderApp("/p/busy");
    expect(await screen.findByText("Too many requests")).toBeInTheDocument();
    expect(screen.getByText("Wait a few minutes, then open the link again.")).toBeInTheDocument();
  });

  it("shows the owner a preview with a way back to the set", async () => {
    server.use(
      http.get("*/api/jobs/:id/practice", () => HttpResponse.json({ ...practice, preview: true, job_id: 12 })),
    );
    renderApp("/jobs/12/practice");
    expect(await screen.findByText(/This is what students see with the practice link\./)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Back to the set" })).toHaveAttribute("href", "/jobs/12");
    expect(screen.getByRole("heading", { level: 1, name: "Photosynthesis" })).toBeInTheDocument();
  });

  it("tells the owner when there is nothing to practise", async () => {
    server.use(http.get("*/api/jobs/:id/practice", () => problem(404, "not_found", "Nothing to practise")));
    renderApp("/jobs/12/practice");
    expect(await screen.findByText("Nothing to practise")).toBeInTheDocument();
    expect(screen.getByText("This set isn't finished, has no questions, or isn't yours.")).toBeInTheDocument();
  });
});
