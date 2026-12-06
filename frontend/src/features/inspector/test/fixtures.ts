import type { HowItWorks } from "../../../api/types";
import { jobStatus } from "../../../test/fixtures/jobs";
import type { Call, Inspector, StageRow } from "../api";

/** The nine stages and two where-to-tune hints. */
export const howItWorks = {
  plan_stages: [
    { number: 1, name: "Extract", measured_by: "characters per page", if_wrong: "the OCR choice", if_slow: "OCR fewer pages" },
    { number: 2, name: "Normalize + segment", measured_by: "Thai repairs", if_wrong: "the repair table", if_slow: "nothing" },
    { number: 3, name: "Chunk", measured_by: "tokens per chunk", if_wrong: "CHUNK_MAX_TOKENS", if_slow: "nothing" },
    { number: 4, name: "Embed + index", measured_by: "chunks per second", if_wrong: "the embedder", if_slow: "batch size" },
    { number: 5, name: "Retrieve", measured_by: "recall@5", if_wrong: "RRF k", if_slow: "fusion depth" },
    { number: 6, name: "Plan", measured_by: "coverage", if_wrong: "the strategy", if_slow: "nothing" },
    { number: 7, name: "Generate", measured_by: "tokens per second", if_wrong: "the prompt", if_slow: "a shorter prompt" },
    { number: 8, name: "Check + repair", measured_by: "pass rate", if_wrong: "the thresholds", if_slow: "fewer repair rounds" },
    { number: 9, name: "Ground", measured_by: "evidence found", if_wrong: "EVIDENCE_MIN_SCORE", if_slow: "nothing" },
  ],
  trace_stages: { extract: 1, normalize: 2, chunk: 3, retrieve: 5, plan: 6, generate: 7, check: 8, merge: 8 },
  where_to_tune: {
    answerable: {
      stages: [7, 8],
      cause: "The checker model picked another option than the key.",
      knobs: ["qgen.prompts.SYSTEM_PROMPT", "qgen.checks.VERIFIER_MODEL"],
      levers: "more repair rounds",
    },
    no_item: {
      stages: [7],
      cause: "The model's reply could not be read as a question.",
      knobs: ["qgen.llm.NUM_PREDICT"],
      levers: null,
    },
  },
} satisfies HowItWorks;

/**
 * @param overrides fields to change
 * @return a stage row (generate unless overridden)
 */
function stage(overrides: Partial<StageRow>): StageRow {
  return {
    name: "generate",
    plan_row: 7,
    seconds: 30,
    share: 0.75,
    offset: 0.25,
    tokens_in: 1800,
    tokens_out: 640,
    speed: 21.33,
    timing: { load_s: 0.31, prompt_s: 0.62, generate_s: 29.1, total_s: 30.03 },
    describe: "6 items from 3 chunks",
    if_slow: "a shorter prompt",
    ...overrides,
  };
}

/** A generation call that failed, then one that worked. */
const calls: Call[] = [
  {
    index: 1,
    round: 0,
    chunk_index: 0,
    chunk_id: "en-photosynthesis#0",
    slots: [0, 1],
    model: "typhoon",
    prompt_tokens: 900,
    completion_tokens: 320,
    wall_s: 14.2,
    timing: { load_s: 0.3, prompt_s: 0.4, generate_s: 13.4, total_s: 14.1 },
    error: "The reply was not JSON.",
    item_errors: [],
    messages: [
      { role: "system", content: "Write multiple-choice questions." },
      { role: "user", content: "Lesson section: light reactions." },
    ],
    reply: "{\n \"items\": []\n}",
  },
  {
    index: 2,
    round: 1,
    chunk_index: 1,
    chunk_id: "en-photosynthesis#1",
    slots: [1],
    model: null,
    prompt_tokens: null,
    completion_tokens: null,
    wall_s: null,
    timing: {},
    error: null,
    item_errors: [],
    messages: [],
    reply: null,
  },
];

/**
 * @param overrides fields to change
 * @return the How it works document of a finished whole-lesson set with calls, attempts and
 *         history, unless overridden
 */
export function inspector(overrides: Partial<Inspector> = {}): Inspector {
  return {
    job: jobStatus({ id: 11, status: "done", progress: 1, stage_text: null, finished_at: "2026-11-19T09:04:00.000+00:00" }),
    name: "Photosynthesis",
    lang: "en",
    title: "Whole lesson: Photosynthesis (en-photosynthesis)",
    finished: true,
    summary: {
      kind: "lesson",
      status: "done",
      created_at: "2026-11-19T09:00:00.000+00:00",
      started_at: "2026-11-19T09:00:02.000+00:00",
      finished_at: "2026-11-19T09:04:00.000+00:00",
      setup: "Typhoon 4B, full prompt; verifier typhoon",
      embedder: null,
      seed: 0,
      repair_rounds: 1,
      closed_book: true,
      prompt_version: "v7",
      verifier_prompt_version: "v3",
      n_requested: 6,
      n_planned: 6,
      n_with_item: 5,
      n_passed: 4,
      n_passed_first_round: 3,
      now_passed: 5,
      now_all: 6,
      key_longest_share: 0.33,
      key_shortest_share: 0.17,
      seconds: 40,
      n_unverified: 1,
    },
    errors: ["Call 1: the reply was not JSON."],
    stages: {
      job: {
        lesson_id: null,
        total_s: 40,
        rows: [
          stage({ name: "plan", plan_row: 6, seconds: 10, share: 0.25, offset: 0, tokens_in: null, tokens_out: null, speed: null, timing: {}, describe: "6 slots", if_slow: "nothing" }),
          stage({}),
        ],
      },
      lessons: [],
    },
    checks: {
      rows: [
        { name: "evidence", severity: "reject", first: { passed: 5, failed: 0 }, final: { passed: 5, failed: 0 }, now: { passed: 6, failed: 0 }, hint_key: null },
        { name: "answerable", severity: "reject", first: { passed: 3, failed: 2 }, final: { passed: 4, failed: 1 }, now: { passed: 5, failed: 1 }, hint_key: "answerable" },
        { name: "language", severity: "reject", first: null, final: null, now: null, hint_key: null },
      ],
      no_item: 1,
      verifier_unusable: 0,
      failing_items: [
        {
          item_id: 105,
          number: 4,
          chunk_id: "en-photosynthesis#1",
          stem: "Which pigment absorbs most of the light used in photosynthesis?",
          failed: [{ name: "answerable", severity: "reject", detail: "The checker chose B.", hint_key: "answerable" }],
        },
      ],
    },
    retrieval: null,
    lessons: [
      {
        lesson_id: "en-photosynthesis",
        title: "Photosynthesis",
        lang: "en",
        seed: 0,
        n_chunks: 2,
        plan: {
          strategy: "spread",
          n_slots: 6,
          covered: 2,
          coverage: 1,
          heading_only: 0,
          rows: [
            { chunk_id: "en-photosynthesis#0", heading: "Light reactions", tokens: 480, slots: 3, levels: "remember/easy, apply/medium" },
            { chunk_id: "en-photosynthesis#1", heading: "Calvin cycle", tokens: 610, slots: 3, levels: "analyze/hard" },
          ],
          bloom: [{ name: "remember", planned: 2, planned_share: 0.33, requested_share: 0.3 }],
          difficulty: [{ name: "easy", planned: 2, planned_share: 0.33, requested_share: 0.3 }],
        },
        ranking: null,
        calls,
        attempts: [
          { slot: 1, round: 1, kept: true, passed: true, failures: [], warnings: [], stem: "What does the Calvin cycle make?", error: null },
          { slot: 0, round: 0, kept: false, passed: null, failures: [], warnings: [], stem: null, error: "The reply was not JSON." },
          { slot: 1, round: 0, kept: false, passed: false, failures: ["answerable"], warnings: ["length_cue"], stem: "Where does the Calvin cycle run?", error: null },
        ],
      },
    ],
    history: [
      {
        id: 3,
        item_id: 105,
        number: 4,
        kind: "regenerate",
        created_at: "2026-11-19T10:00:00.000+00:00",
        round: 1,
        seed: 7,
        changed: true,
        passed: false,
        seconds: 12.5,
        before_stem: "Which pigment is green?",
        after_stem: "Which pigment absorbs most of the light used in photosynthesis?",
        failed_checks: [{ name: "answerable", passed: false, severity: "reject", detail: "The checker chose B.", score: null }],
        errors: [],
        trace: [stage({ name: "repair-1", seconds: 12.5, share: 1, offset: 0 })],
        call: calls[0],
      },
    ],
    ...overrides,
  };
}
