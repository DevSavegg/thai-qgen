import type { JobCreate, LessonSummary, Meta } from "../../../api/types";

/** The composer's values. Numbers are NaN while a field is being typed over. */
export interface ComposerValues {
  mode: JobCreate["mode"];
  lesson_id: string | null;
  lesson_ids: string[];
  topic: string;
  n_items: number;
  preset: JobCreate["preset"];
  verifier: boolean;
  seed: number;
  repair_rounds: number;
  qtype: JobCreate["qtype"];
  mix_single: number;
  mix_multi: number;
  mix_true_false: number;
  n_options: number;
  forms: boolean;
  avoid_repeats: boolean;
  question_style: JobCreate["question_style"];
  n_scenarios: number;
  per_scenario: number;
  scenario_source: JobCreate["scenario_source"];
  question_lang: JobCreate["question_lang"];
}

/** The values inside "More settings". */
export const ADVANCED: readonly (keyof ComposerValues)[] = [
  "avoid_repeats",
  "forms",
  "verifier",
  "repair_rounds",
  "seed",
  "question_lang",
];

/**
 * @param meta the composer choices and defaults
 * @return the values a fresh composer starts with
 */
export function defaultValues(meta: Meta): ComposerValues {
  return {
    mode: "lesson",
    lesson_id: null,
    lesson_ids: [],
    topic: "",
    n_items: meta.n_items.default,
    preset: meta.default_preset as JobCreate["preset"],
    verifier: meta.toggles.verifier,
    seed: meta.seed_min,
    repair_rounds: meta.repair_rounds.default,
    qtype: meta.default_type as JobCreate["qtype"],
    mix_single: meta.default_mix.single ?? 0,
    mix_multi: meta.default_mix.multi ?? 0,
    mix_true_false: meta.default_mix.true_false ?? 0,
    n_options: meta.options.default,
    forms: meta.toggles.forms,
    avoid_repeats: meta.toggles.avoid_repeats,
    question_style: "standalone",
    n_scenarios: meta.scenarios.default,
    per_scenario: meta.per_scenario.default,
    scenario_source: "new",
    question_lang: "",
  };
}

/**
 * The start values from the address: `?lesson=` picks a known lesson (radio and checkbox),
 * `?mode=topic` switches mode, and with exactly one lesson and none picked that one is picked.
 *
 * @param meta the composer choices and defaults
 * @param lessons the library, newest first
 * @param search the address's query string
 * @return the values to start with
 */
export function startValues(meta: Meta, lessons: LessonSummary[], search: URLSearchParams): ComposerValues {
  const values = defaultValues(meta);
  const wanted = search.get("lesson");
  const known = wanted !== null && lessons.some((lesson) => lesson.id === wanted) ? wanted : null;
  const picked = known ?? (lessons.length === 1 ? lessons[0].id : null);
  if (picked) {
    values.lesson_id = picked;
    values.lesson_ids = [picked];
  }
  if (search.get("mode") === "topic") {
    values.mode = "topic";
  }
  return values;
}

/**
 * @param values the current values
 * @param defaults the start values
 * @return true when a value inside "More settings" differs from its default
 */
export function advancedChanged(values: ComposerValues, defaults: ComposerValues): boolean {
  return ADVANCED.some((key) => values[key] !== defaults[key]);
}

/**
 * @param value a typed number, possibly NaN
 * @param min the lowest allowed
 * @param max the highest allowed
 * @return it clamped to the range; an empty or unreadable value becomes min
 */
export function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  return Math.max(min, Math.min(max, Math.round(value)));
}

/**
 * Switches mode and carries the pick across: lesson to topic ticks the picked lesson when none
 * is ticked; topic to lesson picks the first ticked lesson when no lesson is picked.
 *
 * @param values the current values
 * @param mode the new mode
 * @return the new values
 */
export function switchMode(values: ComposerValues, mode: ComposerValues["mode"]): ComposerValues {
  if (mode === values.mode) {
    return values;
  }
  if (mode === "topic" && values.lesson_ids.length === 0 && values.lesson_id) {
    return { ...values, mode, lesson_ids: [values.lesson_id] };
  }
  if (mode === "lesson" && !values.lesson_id && values.lesson_ids.length > 0) {
    return { ...values, mode, lesson_id: values.lesson_ids[0] };
  }
  return { ...values, mode };
}

/**
 * After an upload or a sample: the newest added lesson becomes the pick, and the added lessons
 * join the ticked ones.
 *
 * @param values the current values
 * @param added ids of the lessons just added, in upload order
 * @return the new values
 */
export function pickAdded(values: ComposerValues, added: string[]): ComposerValues {
  if (!added.length) {
    return values;
  }
  const ticked = [...values.lesson_ids];
  for (const id of added) {
    if (!ticked.includes(id)) {
      ticked.push(id);
    }
  }
  return { ...values, lesson_id: added[added.length - 1], lesson_ids: ticked };
}

/**
 * @param values the current values
 * @return how many questions the set asks for
 */
export function totalQuestions(values: ComposerValues): number {
  if (values.question_style === "scenario") {
    return safe(values.n_scenarios) * safe(values.per_scenario);
  }
  return safe(values.n_items);
}

/**
 * @param value a typed number, possibly NaN
 * @return it, or 0 while the field is empty
 */
function safe(value: number): number {
  return Number.isFinite(value) ? value : 0;
}

/**
 * The request body. Fields the mode does not use are left out. The question and scenario
 * counts are clamped as on blur; other numbers go as typed (an emptied field goes as null), so
 * the server's sentence explains a value it refuses.
 *
 * @param values the current values
 * @param meta the composer limits
 * @return the JSON body for POST /api/jobs
 */
export function jobBody(values: ComposerValues, meta: Meta): JobCreate {
  const spec: JobCreate = {
    mode: values.mode,
    n_items: clamp(values.n_items, meta.n_items.min, meta.n_items.max),
    preset: values.preset,
    verifier: values.verifier,
    seed: values.seed,
    repair_rounds: values.repair_rounds,
    qtype: values.qtype,
    mix_single: values.mix_single,
    mix_multi: values.mix_multi,
    mix_true_false: values.mix_true_false,
    n_options: values.n_options,
    forms: values.forms,
    avoid_repeats: values.avoid_repeats,
    question_style: values.question_style,
    n_scenarios: clamp(values.n_scenarios, meta.scenarios.min, meta.scenarios.max),
    per_scenario: clamp(values.per_scenario, meta.per_scenario.min, meta.per_scenario.max),
    scenario_source: values.scenario_source,
    question_lang: values.question_lang,
  };
  if (values.mode === "lesson") {
    spec.lesson_id = values.lesson_id;
  } else {
    spec.topic = values.topic.trim();
    spec.lesson_ids = values.lesson_ids;
  }
  return spec;
}

/**
 * @param lesson a lesson
 * @param query what the finder holds
 * @return true when the lesson's "{title} {id}" contains the query, ignoring case
 */
export function matchesFinder(lesson: LessonSummary, query: string): boolean {
  const wanted = query.trim().toLowerCase();
  if (!wanted) {
    return true;
  }
  return `${lesson.title ?? lesson.id} ${lesson.id}`.toLowerCase().includes(wanted);
}
