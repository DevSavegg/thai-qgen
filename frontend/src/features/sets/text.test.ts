import { describe, expect, it } from "vitest";
import { en } from "../../i18n";
import { checkRows, editBodyOf, eyebrowText, itemBusyText, paragraphs } from "./text";
import { failingItem, item, task } from "./test/fixtures";

describe("set page text", () => {
  it("lists failures first, reject before warn, then passed checks; unknown names stay raw", () => {
    const rows = checkRows(
      [
        { name: "evidence", passed: true, severity: "reject", detail: null, score: null },
        { name: "length_cue", passed: false, severity: "warn", detail: "long key", score: null },
        { name: "brand_new", passed: false, severity: "reject", detail: null, score: null },
        { name: "answerable", passed: false, severity: "reject", detail: null, score: null },
      ],
      { evidence: "Source sentence is in the lesson", answerable: "A second model finds the same answer" },
      ["evidence", "length_cue", "answerable"],
    );
    expect(rows.map((row) => [row.label, row.kind])).toEqual([
      ["A second model finds the same answer", "bad"],
      ["brand_new", "bad"],
      ["length_cue", "warn"],
      ["Source sentence is in the lesson", "ok"],
    ]);
  });

  it("words the busy row by task kind and queue state", () => {
    expect(itemBusyText(en.sets, failingItem(), task())).toBe("Writing a new version of question 2 (waiting for the app)");
    expect(itemBusyText(en.sets, failingItem(), task({ kind: "recheck", status: "running" }))).toBe(
      "Checking the edited question 2",
    );
    expect(itemBusyText(en.sets, failingItem(), task({ reroll: true, status: "running" }))).toBe(
      "Rerolling question 2 until it passes (up to 20 tries)",
    );
  });

  it("builds the edit that puts a version back, by question type", () => {
    expect(editBodyOf(item())).toEqual({
      stem: item().stem,
      rationale: item().rationale,
      options: item().options,
      answer_index: 1,
    });
    expect(editBodyOf(item({ type: "multi", answer_index: null, answer_indices: [0, 2] }))).toMatchObject({
      answer_indices: [0, 2],
    });
    expect(editBodyOf(item({ type: "true_false", options: ["True", "False"], answer_index: 1 }))).toEqual({
      stem: item().stem,
      rationale: item().rationale,
      answer_index: 1,
    });
  });

  it("splits scenario text on blank lines and words the eyebrow", () => {
    expect(paragraphs("One.\n\nTwo\nlines.\n\n\n")).toEqual(["One.", "Two\nlines."]);
    expect(eyebrowText(en.sets, { eyebrow: { kind: "topic", n_lessons: 3 } })).toBe("Question set · Topic across 3 lessons");
    expect(eyebrowText(en.sets, { eyebrow: { kind: "topic_all", n_lessons: 0 } })).toBe(
      "Question set · Topic across every lesson",
    );
  });
});
