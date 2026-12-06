import type { Item, Meta, Reroll, Scenario, SetView, Share, Task } from "../../../api/types";
import { jobStatus } from "../../../test/fixtures/jobs";

/** The meta document with the labels the set page reads. */
export const meta = {
  app: { name: "Thai-QGen", version: "1.0.0" },
  presets: [
    {
      key: "typhoon-full",
      label: "Typhoon 4B, full prompt",
      name: "Typhoon, full prompt",
      hint: "The fine-tuned-free baseline with the full prompt.",
      generator: "typhoon",
      style: "full",
      full_prompt: true,
    },
  ],
  default_preset: "typhoon-full",
  verifier: "typhoon",
  embedder: "bge-m3",
  modes: [
    { key: "lesson", label: "The whole lesson" },
    { key: "topic", label: "A topic" },
  ],
  question_types: [{ key: "single", label: "Single answer" }],
  default_type: "single",
  default_mix: { single: 50, multi: 25, true_false: 25 },
  type_words: { multi: "Select all", true_false: "True or false" },
  n_items: { min: 1, max: 50, default: 5 },
  seconds_per_item: 15,
  repair_rounds: { min: 0, max: 10, default: 1 },
  seed_min: 0,
  options: { min: 2, max: 6, default: 4, limits: { single: [2, 6], multi: [3, 6], true_false: [2, 2] } },
  question_styles: [{ key: "standalone", label: "Standalone questions" }],
  scenario_sources: [{ key: "new", label: "A new case" }],
  scenarios: { min: 1, max: 10, default: 2 },
  per_scenario: { min: 2, max: 6, default: 3 },
  question_languages: [{ key: "", label: "Same as the lesson" }],
  toggles: { avoid_repeats: true, forms: true, verifier: true },
  lesson_filter_min: 8,
  upload_accept: [".pdf", ".txt"],
  ocr_choices: [{ key: "auto", label: "Auto" }],
  default_ocr: "auto",
  default_ocr_model: "ocr-model",
  languages: { th: "Thai", en: "English" },
  check_labels: {
    evidence: "Source sentence is in the lesson",
    language: "Written in the lesson's language",
    answerable: "A second model finds the same answer",
    length_cue: "The answer's length doesn't give it away",
    uses_scenario: "Needs the scenario to answer",
    scenario_leak: "The scenario doesn't give the answer away",
    kept: "Kept anyway",
  },
  check_order: ["evidence", "language", "length_cue", "answerable"],
  scenario_check_order: ["scenario_leak", "uses_scenario"],
  hard_checks: ["evidence", "language", "banned_option"],
  verdicts: [
    { key: "passed", label: "Passed", tone: "ok" },
    { key: "review", label: "Needs review", tone: "warn" },
    { key: "failed", label: "Failed", tone: "bad" },
  ],
  form_names: { what: "What", why: "Why" },
  filter_labels: { all: "All", passed: "Passed", failed: "Needs review" },
  export_formats: [
    { key: "docx", label: "Word document", hint: "The questions, then the answer key with each source sentence.", media_type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document", suffix: ".docx" },
    { key: "csv", label: "Spreadsheet (.csv)", hint: "One row per question with its checks; opens in Excel.", media_type: "text/csv", suffix: ".csv" },
    { key: "json", label: "JSON", hint: "Everything, for other tools.", media_type: "application/json", suffix: ".json" },
    { key: "moodle", label: "Moodle XML", hint: "Into a Moodle question bank, one category per set.", media_type: "application/xml", suffix: "-moodle.xml" },
    { key: "gift", label: "GIFT", hint: "Moodle's text format, for other quiz tools too.", media_type: "text/plain", suffix: "-gift.txt" },
    { key: "kahoot", label: "Kahoot spreadsheet", hint: "Questions with 2-4 short answers; a second sheet lists the ones left out.", media_type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", suffix: "-kahoot.xlsx" },
    { key: "wayground", label: "Wayground (Quizizz) spreadsheet", hint: "Up to 5 options, with the explanations; a second sheet lists the ones left out.", media_type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", suffix: "-wayground.xlsx" },
  ],
  job_statuses: [
    { key: "queued", label: "Waiting", tone: "busy" },
    { key: "running", label: "Running", tone: "busy" },
    { key: "done", label: "Done", tone: "ok" },
    { key: "failed", label: "Failed", tone: "bad" },
  ],
  reroll_max_tries: 20,
  chunking: { max_tokens: 1200, min_tokens: 300 },
  failed_task_show_s: 600,
} satisfies Meta;

/** Every action allowed on a passing, unedited question. */
export const passingActions: Item["actions"] = {
  edit: true,
  regenerate: true,
  delete: true,
  restore: false,
  revert: false,
  keep: false,
  unkeep: false,
  reroll: false,
};

/** Every action allowed on a failing, unedited question. */
export const failingActions: Item["actions"] = { ...passingActions, keep: true, reroll: true };

/**
 * @param overrides fields to change
 * @return question 1 of set 12: a passing single-answer question
 */
export function item(overrides: Partial<Item> = {}): Item {
  return {
    number: 1,
    item_id: 101,
    type: "single",
    form: "what",
    stem: "What gas do plants take in for photosynthesis?",
    options: ["Oxygen", "Carbon dioxide", "Nitrogen", "Helium"],
    answer: "B",
    answers: ["B"],
    answer_index: 1,
    answer_indices: [1],
    key: "Carbon dioxide",
    keys: ["Carbon dioxide"],
    rationale: "Leaves take in carbon dioxide and use it to build sugar.",
    bloom: "remember",
    difficulty: "easy",
    evidence: "Plants take in carbon dioxide through their leaves.",
    source_sentence: "Plants take in carbon dioxide through their leaves.",
    page: null,
    lesson_id: "en-photosynthesis",
    chunk_id: "en-photosynthesis#0",
    passed: true,
    failed_checks: [],
    warnings: [],
    edited: false,
    checks: [
      { name: "evidence", passed: true, severity: "reject", detail: null, score: null },
      { name: "answerable", passed: true, severity: "reject", detail: null, score: null },
    ],
    scenario_id: null,
    scenario_title: null,
    scenario_text: null,
    job_id: 12,
    deleted: false,
    verdict: "passed",
    kept: false,
    lang: "en",
    tags: "What · Remember · Easy",
    heading: "How leaves work",
    chunk_index: 0,
    chunk_text: "Sunlight falls on the leaf. Plants take in carbon dioxide through their leaves. Water comes up from the roots.",
    chunk_start: 0,
    highlight: {
      before: "Sunlight falls on the leaf. ",
      evidence: "Plants take in carbon dioxide through their leaves.",
      after: " Water comes up from the roots.",
    },
    evidence_found: true,
    stale_checks: false,
    original: null,
    evidence_scenario: null,
    task: null,
    actions: passingActions,
    ...overrides,
  } satisfies Item;
}

/**
 * @param overrides fields to change
 * @return question 2 of set 12: a single-answer question that needs review
 */
export function failingItem(overrides: Partial<Item> = {}): Item {
  return item({
    number: 2,
    item_id: 102,
    form: "why",
    stem: "Why do leaves look green?",
    options: ["They reflect green light", "They absorb green light", "They hold water", "They are cold"],
    answer: "A",
    answers: ["A"],
    answer_index: 0,
    answer_indices: [0],
    key: "They reflect green light",
    keys: ["They reflect green light"],
    rationale: "Chlorophyll reflects green light and absorbs red and blue.",
    bloom: "understand",
    difficulty: "medium",
    passed: false,
    failed_checks: ["answerable"],
    warnings: ["length_cue"],
    checks: [
      { name: "evidence", passed: true, severity: "reject", detail: null, score: null },
      { name: "length_cue", passed: false, severity: "warn", detail: "The key is the longest option.", score: null },
      { name: "answerable", passed: false, severity: "reject", detail: "The second model chose B.", score: null },
    ],
    verdict: "review",
    tags: "Why · Understand · Medium",
    actions: failingActions,
    ...overrides,
  });
}

/**
 * @param overrides fields to change
 * @return an item task on set 12
 */
export function task(overrides: Partial<Task> = {}): Task {
  return {
    id: 40,
    kind: "regenerate",
    target: "102",
    job_id: 12,
    status: "queued",
    message: "waiting for the worker",
    error: null,
    result: null,
    created_at: "2026-11-20T10:00:00+00:00",
    started_at: null,
    finished_at: null,
    progress: null,
    reroll: false,
    active: true,
    ...overrides,
  } satisfies Task;
}

/** A practice link that does not exist yet. */
export const noShare = { available: true, token: null, url: null, n_questions: 2, n_review: 1 } satisfies Share;

/** A working practice link. */
export const linkShare = {
  available: true,
  token: "practice-token-1",
  url: "http://localhost:3000/p/practice-token-1",
  n_questions: 2,
  n_review: 1,
} satisfies Share;

/**
 * @param overrides fields to change
 * @return a running reroll on set 12
 */
export function reroll(overrides: Partial<Reroll> = {}): Reroll {
  return {
    running: true,
    stopped: false,
    try: 3,
    targets: 4,
    failing: 2,
    passed: 2,
    cap: 20,
    items: { "102": 3 },
    busy: [102],
    started_at: "2026-11-20T10:00:00+00:00",
    ...overrides,
  } satisfies Reroll;
}

/**
 * @param overrides fields to change
 * @return scenario 1 of a scenario set
 */
export function scenario(overrides: Partial<Scenario> = {}): Scenario {
  return {
    id: 7,
    job_id: 12,
    position: 0,
    number: 1,
    title: "A plant on the windowsill",
    text: "A student keeps a plant on a sunny windowsill.\n\nAfter a week in a dark cupboard its leaves turn pale.",
    lang: "en",
    source: "new",
    status: "needs_review",
    chunk_indexes: [0],
    lesson_evidence: [],
    checks: [{ name: "scenario_leak", passed: false, severity: "warn", detail: "The text names the answer.", score: null }],
    edited: false,
    deleted: false,
    original: null,
    item_numbers: [1, 2],
    numbers_phrase: "Questions 1–2",
    n_items: 2,
    task: null,
    ...overrides,
  } satisfies Scenario;
}

/**
 * @param overrides fields to change
 * @return the view of set 12, done, with one passing and one failing question
 */
export function setView(overrides: Partial<SetView> = {}): SetView {
  return {
    job: jobStatus({ status: "done", progress: 1, stage_text: null, finished_at: "2026-11-20T09:05:00+00:00", items: 2, passed: 1, seconds: 95 }),
    name: "Photosynthesis",
    lang: "en",
    title: "Whole lesson: Photosynthesis (en-photosynthesis)",
    eyebrow: { kind: "lesson", n_lessons: 1 },
    setup_name: "Typhoon, full prompt",
    types_label: "Single answer, 4 options",
    n_asked: 2,
    question_style: "standalone",
    counts: { all: 2, passed: 1, failed: 1, deleted: 0 },
    show: "all",
    result_line: { passed: 1, all: 2, seconds: 95, deleted: 0 },
    note: null,
    key_spread: "Keys: A 1 · B 1 · C 0 · D 0",
    key_spread_counts: { A: 1, B: 1, C: 0, D: 0 },
    question_language_note: null,
    can_reroll: true,
    reroll: null,
    job_errors: [],
    task_errors: [],
    progress: null,
    retry: {
      mode: "lesson",
      lesson_id: "en-photosynthesis",
      n_items: 2,
      preset: "typhoon-full",
      verifier: true,
      seed: 0,
      repair_rounds: 1,
      qtype: "single",
      mix_single: 50,
      mix_multi: 25,
      mix_true_false: 25,
      n_options: 4,
      forms: true,
      avoid_repeats: true,
      question_style: "standalone",
      n_scenarios: 2,
      per_scenario: 3,
      scenario_source: "new",
      question_lang: "",
    },
    scenarios: [],
    items: [item(), failingItem()],
    deleted: [],
    practice: noShare,
    ...overrides,
  } satisfies SetView;
}
