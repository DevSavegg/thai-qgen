import type {
  JobRow,
  LessonDetail,
  LessonList,
  LessonSummary,
  Meta,
  Task,
  UploadOutcome,
  UploadResult,
} from "../../../api/types";

/** The meta document with every composer choice, as the server sends it. */
export const meta = {
  app: { name: "Thai-QGen", version: "1.0.0" },
  presets: [
    {
      key: "typhoon-full",
      label: "Typhoon 4B, full prompt",
      name: "Typhoon, full prompt",
      hint: "Best for Thai lessons. Typhoon 2.5 4B with every instruction.",
      generator: "typhoon",
      style: "full",
      full_prompt: true,
    },
    {
      key: "sft-short",
      label: "Fine-tuned Typhoon, short prompt",
      name: "Fine-tuned, fast",
      hint: "Typhoon fine-tuned for this app, with its short prompt: shorter calls.",
      generator: "qgen-typhoon-sft",
      style: "short",
      full_prompt: false,
    },
    {
      key: "qwen-full",
      label: "Qwen3 4B, full prompt",
      name: "Qwen baseline",
      hint: "Qwen3 4B, no Thai pretraining. For comparison.",
      generator: "qwen",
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
  question_types: [
    { key: "single", label: "Single answer", hint: "One right option" },
    { key: "multi", label: "Select all", hint: "Several right options" },
    { key: "true_false", label: "True or false", hint: "A statement to judge" },
    { key: "mixed", label: "Mixed", hint: "Some of each" },
  ],
  default_type: "single",
  default_mix: { single: 50, multi: 25, true_false: 25 },
  type_words: { multi: "Select all", true_false: "True or false" },
  n_items: { min: 1, max: 50, default: 5 },
  seconds_per_item: 15,
  repair_rounds: { min: 0, max: 10, default: 1 },
  seed_min: 0,
  options: { min: 2, max: 6, default: 4, limits: { single: [2, 6], multi: [3, 6], true_false: [2, 2] } },
  question_styles: [
    { key: "standalone", label: "Standalone questions", hint: "Each question stands on its own." },
    { key: "scenario", label: "Scenario sets", hint: "A short case, then questions about it." },
  ],
  scenario_sources: [
    { key: "new", label: "Write new scenarios", hint: "A made-up case that applies the lesson." },
    { key: "lesson", label: "Use the lesson's examples", hint: "A worked example or case from the lesson, as written." },
  ],
  scenarios: { min: 1, max: 10, default: 2 },
  per_scenario: { min: 2, max: 6, default: 3 },
  question_languages: [
    { key: "", label: "Same as the lesson" },
    { key: "th", label: "Thai" },
    { key: "en", label: "English" },
  ],
  toggles: { avoid_repeats: true, forms: true, verifier: true },
  lesson_filter_min: 8,
  upload_accept: [".pdf", ".docx", ".txt", ".md", ".html", ".htm", ".json"],
  ocr_choices: [
    {
      key: "auto",
      label: "Read pictures when a page needs it",
      hint: "Pages that are pictures with almost no text are read with OCR. Recommended.",
    },
    { key: "always", label: "Read every page from its picture", hint: "For PDFs whose text layer is garbled. Slower." },
    { key: "never", label: "Use the text layer only", hint: "Pictures are skipped; a scanned PDF gives no text." },
  ],
  default_ocr: "auto",
  default_ocr_model: "scb10x/typhoon-ocr1.5-3b",
  languages: { th: "Thai", en: "English" },
  check_labels: { evidence: "Source sentence is in the lesson" },
  check_order: ["evidence", "language", "answerable"],
  scenario_check_order: ["scenario_leak", "uses_scenario"],
  hard_checks: ["evidence", "language", "banned_option"],
  verdicts: [
    { key: "passed", label: "Passed", tone: "ok" },
    { key: "review", label: "Needs review", tone: "warn" },
    { key: "failed", label: "Failed", tone: "bad" },
  ],
  form_names: { what: "What", why: "Why" },
  filter_labels: { all: "All", passed: "Passed", failed: "Needs review" },
  export_formats: [],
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

/**
 * @param overrides fields to change
 * @return a lesson summary (an English photosynthesis lesson unless overridden)
 */
export function lessonSummary(overrides: Partial<LessonSummary> = {}): LessonSummary {
  return {
    id: "en-photosynthesis",
    title: "Photosynthesis",
    lang: "en",
    source: "photosynthesis.docx",
    sha256: "0".repeat(64),
    chars: 4304,
    n_chunks: 5,
    chunk_max_tokens: 1200,
    chunk_min_tokens: 300,
    created_at: "2026-11-08T09:19:52.000+00:00",
    how_read: "Word file",
    facts: "English · 4,304 characters · 5 sections",
    extraction_summary: null,
    ...overrides,
  };
}

/** A Thai lesson, older than the English one. */
export const thaiLesson = lessonSummary({
  id: "th-cell",
  title: "เซลล์",
  lang: "th",
  source: "cell.pdf",
  chars: 2100,
  n_chunks: 3,
  created_at: "2026-11-01T08:00:00.000+00:00",
  how_read: "PDF, 3 of 12 slides by OCR",
  facts: "Thai · 2,100 characters · 3 sections",
});

/**
 * @param overrides fields to change
 * @return an extract task (running unless overridden)
 */
export function extractTask(overrides: Partial<Task> = {}): Task {
  return {
    id: 40,
    kind: "extract",
    target: "slides.pdf",
    job_id: null,
    status: "running",
    message: "OCR page 2 of 6",
    error: null,
    result: null,
    created_at: "2026-11-20T09:00:00.000+00:00",
    started_at: "2026-11-20T09:00:01.000+00:00",
    finished_at: null,
    progress: 0.33,
    reroll: false,
    active: true,
    ...overrides,
  };
}

/**
 * @param overrides fields to change
 * @return the lesson list (two lessons, nothing being read) unless overridden
 */
export function lessonList(overrides: Partial<LessonList> = {}): LessonList {
  return {
    items: [lessonSummary(), thaiLesson],
    extracting: [],
    samples: ["th", "en"],
    max_upload_mb: 50,
    ...overrides,
  };
}

/**
 * @param overrides fields to change
 * @return one file's upload outcome (added unless overridden)
 */
export function outcome(overrides: Partial<UploadOutcome> = {}): UploadOutcome {
  return {
    file: "notes.docx",
    status: "added",
    error: null,
    warnings: [],
    lesson: { id: "en-notes", title: "Notes", lang: "en", n_chunks: 2, chars: 1234, source: "notes.docx" },
    index_task: 41,
    extract_task: null,
    ocr_pages: null,
    ...overrides,
  };
}

/** An upload with one outcome of each kind. */
export const mixedUpload = {
  items: [
    outcome(),
    outcome({
      file: "photosynthesis.docx",
      status: "exists",
      index_task: null,
      lesson: {
        id: "en-photosynthesis",
        title: "Photosynthesis",
        lang: "en",
        n_chunks: 5,
        chars: 4304,
        source: "photosynthesis.docx",
      },
      warnings: ["Two headings were empty and were dropped."],
    }),
    outcome({ file: "slides.pdf", status: "extracting", lesson: null, index_task: null, extract_task: 40, ocr_pages: 3 }),
    outcome({
      file: "photo.png",
      status: "skipped",
      lesson: null,
      index_task: null,
      error: "This file type can't be read: .png.",
    }),
  ],
} satisfies UploadResult;

/**
 * @param overrides fields to change
 * @return a set row (done unless overridden)
 */
export function jobRow(overrides: Partial<JobRow> = {}): JobRow {
  return {
    id: 11,
    kind: "lesson",
    status: "done",
    progress: 1,
    title: "Whole lesson: Photosynthesis (en-photosynthesis)",
    name: "Photosynthesis",
    lang: "en",
    n_items: 8,
    n_passed: 7,
    n_asked: 8,
    setup_name: "Typhoon, full prompt",
    setup: "Typhoon 4B, full prompt; verifier typhoon",
    created_at: "2026-11-19T09:00:00.000+00:00",
    finished_at: "2026-11-19T09:04:00.000+00:00",
    ...overrides,
  };
}

/**
 * @param overrides fields to change
 * @return a lesson page document (a PDF of slides with a page record) unless overridden
 */
export function lessonDetail(overrides: Partial<LessonDetail> = {}): LessonDetail {
  const lesson = lessonSummary({
    id: "th-cell",
    title: "เซลล์",
    lang: "th",
    source: "cell.pdf",
    chars: 2100,
    n_chunks: 2,
    how_read: "PDF, 1 of 3 slides by OCR",
    facts: "Thai · 2,100 characters · 2 sections",
  });
  return {
    lesson,
    chunks: [
      { id: "th-cell#0", index: 0, start: 0, end: 900, heading: "โครงสร้างของเซลล์", n_tokens: 480, chars: 900, text: "เซลล์เป็นหน่วยพื้นฐานของสิ่งมีชีวิต" },
      { id: "th-cell#1", index: 1, start: 900, end: 2100, heading: null, n_tokens: 610, chars: 1200, text: "ไมโทคอนเดรียสร้างพลังงาน" },
    ],
    indexed_chunks: 2,
    embedder: "bge-m3",
    index_task: null,
    index_line: "Topic search: 2 of 2 sections indexed with bge-m3.",
    extraction: {
      format: ".pdf",
      source: "cell.pdf",
      pages: 3,
      slides: true,
      ocr: "auto",
      text_pages: 2,
      ocr_pages: 1,
      empty_pages: 0,
      ocr_seconds: 19.4,
      ocr_model: "scb10x/typhoon-ocr1.5-3b",
      warnings: ["Slide 3 had no title."],
      page_info: [
        { number: 1, method: "text", chars: 800, text_chars: 800, image_share: 0.1, needs_ocr: false, ocr_seconds: null, model: null, error: null, cut_off: false },
        { number: 2, method: "ocr", chars: 700, text_chars: 12, image_share: 0.92, needs_ocr: true, ocr_seconds: 19.4, model: "scb10x/typhoon-ocr1.5-3b", error: null, cut_off: true },
        { number: 3, method: "text", chars: 600, text_chars: 600, image_share: 0.7, needs_ocr: true, ocr_seconds: null, model: null, error: null, cut_off: false },
      ],
    },
    extraction_line: "3 pages of slides: 2 from the text layer, 1 by OCR, 0 empty; OCR with scb10x/typhoon-ocr1.5-3b took 19 s (OCR: auto)",
    sets: [jobRow({ id: 9, name: "เซลล์", lang: "th", title: "Whole lesson: เซลล์ (th-cell)" })],
    ...overrides,
  };
}
