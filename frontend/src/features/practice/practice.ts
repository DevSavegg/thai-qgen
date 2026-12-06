import type { components } from "../../api/types";

type PracticeQuestion = components["schemas"]["PracticeQuestion"];
type PracticeScenario = components["schemas"]["PracticeScenario"];

/** A run of questions shown together: under one scenario, or standalone. */
export interface PracticeGroup {
  scenario: PracticeScenario | null;
  /** Indices into the question list, in order. */
  indices: number[];
}

/**
 * Groups the questions as the practice page shows them: each run of questions on the same
 * scenario under that scenario, and each run of standalone questions on its own.
 *
 * @param questions the questions in set order
 * @param scenarios the set's scenarios
 * @return the groups in order
 */
export function groupQuestions(
  questions: readonly PracticeQuestion[],
  scenarios: readonly PracticeScenario[],
): PracticeGroup[] {
  const groups: PracticeGroup[] = [];
  let key: number | null | undefined;
  questions.forEach((question, index) => {
    const id = question.scenario_id ?? null;
    const last = groups[groups.length - 1];
    if (last && id === key) {
      last.indices.push(index);
      return;
    }
    key = id;
    groups.push({ scenario: id === null ? null : (scenarios.find((entry) => entry.id === id) ?? null), indices: [index] });
  });
  return groups;
}

/**
 * @param chosen the option indices the student picked
 * @param answers the key indices
 * @return true when the picked set is exactly the key set
 */
export function isRight(chosen: readonly number[], answers: readonly number[]): boolean {
  const picked = new Set(chosen);
  const keys = new Set(answers);
  return picked.size === keys.size && [...keys].every((key) => picked.has(key));
}

/**
 * @param text a scenario's text
 * @return its lines as paragraphs, without empty ones
 */
export function lines(text: string): string[] {
  return text
    .split(/\n+/)
    .map((line) => line.trim())
    .filter(Boolean);
}
