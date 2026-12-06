import type { components } from "../../api/types";
import type { Item, Meta, Scenario, SetView, Task } from "../../api/types";
import type { Catalog } from "../../i18n";

type Check = components["schemas"]["Check"];
type ItemEdit = components["schemas"]["ItemEdit"];

/** Option letters, A to F. */
export const LETTERS = ["A", "B", "C", "D", "E", "F"] as const;

/**
 * @param index a 0-based option index
 * @return its letter
 */
export function letter(index: number): string {
  return LETTERS[index] ?? String(index + 1);
}

/** How a check row looks: passed, failed (a reject check) or a note (a warn check). */
export type CheckKind = "ok" | "bad" | "warn";

/** One row of a checks list. */
export interface CheckRow {
  name: string;
  label: string;
  kind: CheckKind;
  detail: string | null;
}

/**
 * Orders and labels checks as the set page lists them: failures first (reject before warn),
 * passed checks last, each group in the order /api/meta gives; unknown names keep their raw
 * name as the label.
 *
 * @param checks the checks of a question or scenario
 * @param labels check name to words, from meta
 * @param order the preferred order of names, from meta
 * @return the rows to show
 */
export function checkRows(checks: readonly Check[], labels: Record<string, string>, order: readonly string[]): CheckRow[] {
  const rank = (check: Check) => (check.passed ? 2 : check.severity === "reject" ? 0 : 1);
  const position = (name: string) => {
    const at = order.indexOf(name);
    return at < 0 ? order.length : at;
  };
  return [...checks]
    .map((check, index) => ({ check, index }))
    .sort(
      (a, b) =>
        rank(a.check) - rank(b.check) || position(a.check.name) - position(b.check.name) || a.index - b.index,
    )
    .map(({ check }) => ({
      name: check.name,
      label: labels[check.name] ?? check.name,
      kind: check.passed ? "ok" : check.severity === "reject" ? "bad" : "warn",
      detail: check.detail,
    }));
}

/**
 * @param t the sets catalog
 * @param item the question
 * @param task the task running on it, or null
 * @return the busy row's words without the trailing ellipsis
 */
export function itemBusyText(t: Catalog["sets"], item: Item, task: Task | null): string {
  const what =
    task?.reroll === true
      ? t.card.busyReroll(item.number)
      : task?.kind === "recheck"
        ? t.card.busyRecheck(item.number)
        : t.card.busyRegenerate(item.number);
  return `${what}${task?.status === "queued" ? t.card.waiting : ""}`;
}

/**
 * @param t the sets catalog
 * @param task the task running on the scenario, or null while a request is on its way
 * @return the busy row's words without the trailing ellipsis
 */
export function scenarioBusyText(t: Catalog["sets"], task: Task | null): string {
  const what = task?.kind === "scenario-recheck" ? t.scenario.busyRecheck : t.scenario.busyRegenerate;
  return `${what}${task?.status === "queued" ? t.card.waiting : ""}`;
}

/**
 * @param text a scenario's text
 * @return its paragraphs (split on blank lines), without empty ones
 */
export function paragraphs(text: string): string[] {
  return text
    .split(/\n\s*\n/)
    .map((part) => part.trim())
    .filter(Boolean);
}

/**
 * @param t the sets catalog
 * @param view the set view
 * @return the eyebrow above the set's name
 */
export function eyebrowText(t: Catalog["sets"], view: Pick<SetView, "eyebrow">): string {
  switch (view.eyebrow.kind) {
    case "lesson":
      return t.set.eyebrowLesson;
    case "topic":
      return t.set.eyebrowTopic(view.eyebrow.n_lessons);
    default:
      return t.set.eyebrowTopicAll;
  }
}

/**
 * @param item a question
 * @return the edit request that puts this version back (used by Undo after a revert)
 */
export function editBodyOf(item: Pick<Item, "type" | "stem" | "options" | "answer_index" | "answer_indices" | "rationale">): ItemEdit {
  const base: ItemEdit = { stem: item.stem, rationale: item.rationale };
  if (item.type === "true_false") {
    return { ...base, answer_index: item.answer_index ?? item.answer_indices[0] ?? 0 };
  }
  if (item.type === "multi") {
    return { ...base, options: [...item.options], answer_indices: [...item.answer_indices] };
  }
  return { ...base, options: [...item.options], answer_index: item.answer_index ?? item.answer_indices[0] ?? 0 };
}

/**
 * @param view the set view
 * @param scenario a scenario of the set
 * @return the questions shown under the filter that refer to it
 */
export function itemsOf(view: Pick<SetView, "items">, scenario: Pick<Scenario, "id">): Item[] {
  return view.items.filter((item) => item.scenario_id === scenario.id);
}

/**
 * @param meta the meta document, or undefined while loading
 * @return the labels the cards need, with empty fallbacks
 */
export function cardLabels(meta: Meta | undefined) {
  return {
    checkLabels: meta?.check_labels ?? {},
    checkOrder: meta?.check_order ?? [],
    scenarioCheckOrder: meta?.scenario_check_order ?? [],
    verdicts: meta?.verdicts ?? [],
  };
}

/** The labels a card needs from /api/meta. */
export type CardLabels = ReturnType<typeof cardLabels>;
