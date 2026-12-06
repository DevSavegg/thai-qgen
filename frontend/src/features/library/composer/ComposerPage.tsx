import { useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent, type ReactNode } from "react";
import { useNavigate, useSearchParams } from "react-router";
import { errorText, isApiError } from "../../../api/errors";
import { metaQuery } from "../../../api/queries";
import type { JobCreate, LessonList, Meta, Task } from "../../../api/types";
import { Disclosure } from "../../../components/Disclosure";
import { FieldError, FieldHint } from "../../../components/FieldHint";
import { Notice } from "../../../components/Notice";
import { NumberStepper } from "../../../components/NumberStepper";
import { PageHead } from "../../../components/PageHead";
import { PageLoading } from "../../../components/PageLoading";
import { SegmentedControl } from "../../../components/SegmentedControl";
import { useToast } from "../../../components/Toasts";
import { CalmBlock } from "../../../glyph/CalmBlock";
import { useT } from "../../../i18n";
import { useDocumentTitle } from "../../../lib/useDocumentTitle";
import { lessonIdOf, lessonsQuery, useCreateJob } from "../api";
import "../library.css";
import { AutoDropZone } from "../uploads/DropZone";
import { addedIds, extractIds } from "../uploads/outcomes";
import { ReadingPdfs, useExtractTasks } from "../uploads/ReadingPdfs";
import { SampleButtons } from "../uploads/SampleButtons";
import {
  ADVANCED,
  advancedChanged,
  clamp,
  jobBody,
  pickAdded,
  startValues,
  switchMode,
  totalQuestions,
  type ComposerValues,
} from "./form";
import { LessonPicker } from "./LessonPicker";
import { ModelStatus } from "./ModelStatus";

/** Request fields the form shows next to a control, so a server message can sit beside it. */
const FIELDS: readonly string[] = [
  "mode",
  "lesson_id",
  "lesson_ids",
  "topic",
  "question_style",
  "n_scenarios",
  "per_scenario",
  "scenario_source",
  "n_items",
  "qtype",
  "mix_single",
  "mix_multi",
  "mix_true_false",
  "n_options",
  "preset",
  ...ADVANCED,
];

/**
 * The composer (`/` and `/jobs/new`): pick lessons, say what to ask, generate. Choices,
 * ranges and defaults come from /api/meta; `?lesson=` and `?mode=topic` prefill it.
 *
 * @return the page
 */
export function ComposerPage() {
  const t = useT();
  const c = t.library.composer;
  useDocumentTitle(c.title);
  const meta = useQuery(metaQuery());
  const lessons = useQuery(lessonsQuery());
  const failed = meta.error ?? lessons.error;
  return (
    <CalmBlock className="home-stage">
      <PageHead title={c.heading} lede={c.lede} display className="home-head" />
      {failed ? <Notice kind="error">{errorText(failed, t.common.errors.network)}</Notice> : null}
      {meta.data && lessons.data ? <Composer meta={meta.data} library={lessons.data} /> : failed ? null : <PageLoading />}
    </CalmBlock>
  );
}

/**
 * The composer panel once meta and the lesson list are in.
 *
 * @param props.meta composer choices, defaults and labels
 * @param props.library the lesson list (lessons, PDFs being read, samples, upload limit)
 * @return the panel
 */
function Composer({ meta, library }: { meta: Meta; library: LessonList }) {
  const t = useT();
  const c = t.library.composer;
  const navigate = useNavigate();
  const [search] = useSearchParams();
  const { toast } = useToast();
  const create = useCreateJob();
  const formRef = useRef<HTMLFormElement>(null);

  const [initial] = useState(() => startValues(meta, library.items, search));
  const [values, setValues] = useState<ComposerValues>(initial);
  const [moreOpen, setMoreOpen] = useState(() => advancedChanged(initial, initial));
  const [lessonError, setLessonError] = useState<string | null>(null);
  // A request to focus a field after the next render: the field name, and a counter that
  // changes with each request so the same field can be asked for twice.
  const focusRequest = useRef<string | null>(null);
  const [focusTick, setFocusTick] = useState(0);
  const setFocusField = (field: string) => {
    focusRequest.current = field;
    setFocusTick((tick) => tick + 1);
  };
  const [started, setStarted] = useState<number[]>([]);

  const set = <Key extends keyof ComposerValues>(key: Key, value: ComposerValues[Key]) =>
    setValues((current) => ({ ...current, [key]: value }));

  const extracting = useExtractTasks(library.extracting, started, {
    onFailed: (task: Task) => toast(c.readFailed(task.target, task.error ?? task.message)),
    onFinished: (task: Task) => {
      const id = task.status === "done" ? lessonIdOf(task) : null;
      if (id) {
        setValues((current) => pickAdded(current, [id]));
      }
    },
  });

  useEffect(() => {
    const focusField = focusRequest.current;
    focusRequest.current = null;
    if (!focusField) {
      return;
    }
    const box = document.getElementById(`field-${focusField}`);
    const target =
      box?.matches("input, select, textarea") === true
        ? box
        : (box?.querySelector<HTMLElement>("input:checked, input:not([type=hidden]), select, textarea") ?? null);
    target?.focus();
  }, [focusTick]);

  const error = create.error;
  const fieldError = (field: string) => (isApiError(error) ? error.fieldMessage(field) : null);
  const placedError = isApiError(error) && FIELDS.some((field) => error.fieldMessage(field));
  const topError = error && !placedError ? errorText(error, t.common.errors.network) : null;

  const hasLessons = library.items.length > 0;
  const total = totalQuestions(values);
  const scenario = values.question_style === "scenario";
  const label = !hasLessons
    ? c.addLessonFirst
    : create.isPending || create.isSuccess
      ? c.starting
      : scenario
        ? c.generateScenarios(total, Number.isFinite(values.n_scenarios) ? values.n_scenarios : 0)
        : c.generate(total);
  const disabled = !hasLessons || create.isPending || create.isSuccess;

  const submit = (event?: FormEvent<HTMLFormElement>) => {
    event?.preventDefault();
    if (disabled) {
      return;
    }
    if (values.mode === "lesson" && !values.lesson_id) {
      setLessonError(c.chooseLesson);
      setFocusField("lesson_id");
      return;
    }
    const clamped: ComposerValues = {
      ...values,
      n_items: clamp(values.n_items, meta.n_items.min, meta.n_items.max),
    };
    setValues(clamped);
    const spec: JobCreate = jobBody(clamped, meta);
    create.mutate(spec, {
      onSuccess: (result) => navigate(`/jobs/${result.job_id}`),
      onError: (refusal) => {
        if (!isApiError(refusal)) {
          return;
        }
        const field = FIELDS.find((name) => refusal.fieldMessage(name));
        if (field) {
          if ((ADVANCED as readonly string[]).includes(field)) {
            setMoreOpen(true);
          }
          setFocusField(field);
        }
      },
    });
  };

  const onKeyDown = (event: KeyboardEvent<HTMLElement>) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      if (!disabled) {
        formRef.current?.requestSubmit();
      }
    }
  };

  const picks = useMemo(() => new Set(library.items.map((lesson) => lesson.id)), [library.items]);
  const addLessons = (ids: string[]) => {
    setLessonError(null);
    setValues((current) => pickAdded(current, ids));
  };

  const typeName = (key: string) => meta.question_types.find((choice) => choice.key === key)?.label ?? key;
  const hint = (key: string, field: string, extra?: string) =>
    [extra, fieldError(field) ? `${key}-error` : ""].filter(Boolean).join(" ") || undefined;

  return (
    <section
      className="composer panel"
      aria-label={c.panelLabel}
      data-mode={values.mode}
      onKeyDown={onKeyDown}
    >
      {topError ? <Notice kind="error">{topError}</Notice> : null}
      <div className="step" data-step="lessons">
        <h2 className="step-title">
          <span className="step-num">1</span>
          {c.stepLessons}
        </h2>
        <LessonPicker
          lessons={library.items}
          values={values}
          languages={meta.languages}
          filterMin={meta.lesson_filter_min}
          error={lessonError ?? fieldError(values.mode === "lesson" ? "lesson_id" : "lesson_ids")}
          onPick={(id) => {
            setLessonError(null);
            set("lesson_id", id);
          }}
          onTick={(ids) => set("lesson_ids", ids.filter((id) => picks.has(id)))}
        />
        <ReadingPdfs tasks={extracting} showDone={false} />
        <AutoDropZone
          accept={meta.upload_accept}
          maxMb={library.max_upload_mb}
          onUploaded={(result) => {
            addLessons(addedIds(result));
            const tasks = extractIds(result);
            if (tasks.length) {
              setStarted((current) => [...current, ...tasks]);
            }
          }}
        />
        {hasLessons ? null : (
          <SampleButtons samples={library.samples} languages={meta.languages} onAdded={(id) => addLessons([id])} />
        )}
      </div>

      <form ref={formRef} className="composer-form" id="composer" onSubmit={submit}>
        <div className="step" data-step="ask">
          <h2 className="step-title">
            <span className="step-num">2</span>
            {c.stepAsk}
          </h2>

          <Field name="mode" error={fieldError("mode")}>
            <SegmentedControl
              name="mode"
              legend={c.askAbout}
              options={meta.modes.map((choice) => ({ value: choice.key as ComposerValues["mode"], label: choice.label }))}
              value={values.mode}
              onChange={(mode) => {
                setLessonError(null);
                setValues((current) => switchMode(current, mode));
              }}
            />
          </Field>

          {values.mode === "topic" ? (
            <div className="field">
              <label className="field-label" htmlFor="field-topic">
                {c.topicLabel}
              </label>
              <input
                id="field-topic"
                type="text"
                name="topic"
                autoComplete="off"
                value={values.topic}
                aria-describedby={hint("field-topic", "topic", "field-topic-hint")}
                aria-invalid={fieldError("topic") ? true : undefined}
                onChange={(event) => set("topic", event.currentTarget.value)}
              />
              <FieldHint id="field-topic-hint">
                {c.topicHintBefore}
                <span lang="th">{c.topicHintThai}</span>
                {c.topicHintAfter}
              </FieldHint>
              <FieldError id="field-topic-error">{fieldError("topic")}</FieldError>
            </div>
          ) : null}

          <Field name="question_style" error={fieldError("question_style")}>
            <SegmentedControl
              name="question_style"
              legend={c.styleLegend}
              options={meta.question_styles.map((choice) => ({
                value: choice.key as ComposerValues["question_style"],
                label: choice.label,
                hint: choice.hint,
              }))}
              value={values.question_style}
              onChange={(style) => set("question_style", style)}
            />
          </Field>

          {scenario ? (
            <>
              <div className="field-pair">
                <NumberField
                  name="n_scenarios"
                  label={c.scenariosLabel}
                  value={values.n_scenarios}
                  min={meta.scenarios.min}
                  max={meta.scenarios.max}
                  describedBy="scenario-total"
                  error={fieldError("n_scenarios")}
                  onChange={(value) => set("n_scenarios", value)}
                  clampOnBlur
                />
                <NumberField
                  name="per_scenario"
                  label={c.perScenarioLabel}
                  value={values.per_scenario}
                  min={meta.per_scenario.min}
                  max={meta.per_scenario.max}
                  describedBy="scenario-total"
                  error={fieldError("per_scenario")}
                  onChange={(value) => set("per_scenario", value)}
                  clampOnBlur
                />
              </div>
              <p className="field-hint scenario-total" id="scenario-total" aria-live="polite">
                {c.scenarioTotal(
                  Number.isFinite(values.n_scenarios) ? values.n_scenarios : 0,
                  Number.isFinite(values.per_scenario) ? values.per_scenario : 0,
                  total,
                  meta.n_items.max,
                  meta.seconds_per_item,
                )}
              </p>
              <Field name="scenario_source" error={fieldError("scenario_source")}>
                <SegmentedControl
                  name="scenario_source"
                  legend={c.sourceLegend}
                  options={meta.scenario_sources.map((choice) => ({
                    value: choice.key as ComposerValues["scenario_source"],
                    label: choice.label,
                    hint: choice.hint,
                  }))}
                  value={values.scenario_source}
                  onChange={(source) => set("scenario_source", source)}
                />
              </Field>
              <FieldHint>{c.scenarioHint(meta.scenarios, meta.per_scenario, meta.n_items.max)}</FieldHint>
            </>
          ) : (
            <div className="field">
              <label className="field-label" htmlFor="field-n_items">
                {c.countLabel}
              </label>
              <NumberStepper
                id="field-n_items"
                name="n_items"
                value={values.n_items}
                min={meta.n_items.min}
                max={meta.n_items.max}
                lessLabel={c.countLess}
                moreLabel={c.countMore}
                describedBy={hint("field-n_items", "n_items", "n-items-hint")}
                onChange={(value) => set("n_items", value)}
              />
              <FieldHint id="n-items-hint">
                {c.countHint(meta.n_items.min, meta.n_items.max, total * meta.seconds_per_item)}
              </FieldHint>
              <FieldError id="field-n_items-error">{fieldError("n_items")}</FieldError>
            </div>
          )}

          <Field name="qtype" error={fieldError("qtype")}>
            <SegmentedControl
              name="qtype"
              legend={c.typeLegend}
              className="qtypes"
              options={meta.question_types.map((choice) => ({
                value: choice.key as ComposerValues["qtype"],
                label: choice.label,
                hint: choice.hint,
              }))}
              value={values.qtype}
              onChange={(qtype) => set("qtype", qtype)}
            />
          </Field>

          {values.qtype === "mixed" ? (
            <fieldset className="field">
              <legend className="field-label">{c.mixLegend}</legend>
              <div className="mix-row">
                {(["single", "multi", "true_false"] as const).map((type) => {
                  const key = `mix_${type}` as const;
                  return (
                    <span className="mix-share" key={type}>
                      <label htmlFor={`field-${key}`}>{typeName(type)}</label>
                      <input
                        id={`field-${key}`}
                        className="short-number"
                        type="number"
                        name={key}
                        min={0}
                        max={100}
                        inputMode="numeric"
                        value={Number.isFinite(values[key]) ? values[key] : ""}
                        aria-invalid={fieldError(key) ? true : undefined}
                        aria-describedby={hint(`field-${key}`, key, "mix-hint")}
                        onChange={(event) => set(key, numberOf(event.currentTarget.value))}
                      />
                    </span>
                  );
                })}
              </div>
              <FieldHint id="mix-hint">{c.mixHint}</FieldHint>
              {(["single", "multi", "true_false"] as const).map((type) => (
                <FieldError key={type} id={`field-mix_${type}-error`}>
                  {fieldError(`mix_${type}`)}
                </FieldError>
              ))}
            </fieldset>
          ) : null}

          {values.qtype !== "true_false" ? (
            <NumberField
              name="n_options"
              label={c.optionsLabel}
              value={values.n_options}
              min={meta.options.min}
              max={meta.options.max}
              hint={c.optionsHint(meta.options.min, meta.options.max, meta.options.limits.multi?.[0] ?? meta.options.min)}
              error={fieldError("n_options")}
              onChange={(value) => set("n_options", value)}
            />
          ) : null}

          <Field name="preset" error={fieldError("preset")}>
            <SegmentedControl
              name="preset"
              legend={c.modelLegend}
              className="presets"
              options={meta.presets.map((preset) => ({ value: preset.key, label: preset.name, hint: preset.hint }))}
              value={values.preset}
              onChange={(preset) => set("preset", preset)}
            />
          </Field>

          <Disclosure label={c.moreSettings} className="more-settings" open={moreOpen} onToggle={setMoreOpen}>
            <div className="more-grid">
              <CheckField
                name="avoid_repeats"
                label={c.avoidRepeats}
                hint={c.avoidRepeatsHint}
                checked={values.avoid_repeats}
                error={fieldError("avoid_repeats")}
                onChange={(checked) => set("avoid_repeats", checked)}
                asSwitch
              />
              <CheckField
                name="forms"
                label={c.forms}
                hint={c.formsHint}
                checked={values.forms}
                error={fieldError("forms")}
                onChange={(checked) => set("forms", checked)}
              />
              <CheckField
                name="verifier"
                label={c.verifier(meta.verifier)}
                hint={c.verifierHint}
                checked={values.verifier}
                error={fieldError("verifier")}
                onChange={(checked) => set("verifier", checked)}
              />
              <NumberField
                name="repair_rounds"
                label={c.repairLabel}
                value={values.repair_rounds}
                min={meta.repair_rounds.min}
                max={meta.repair_rounds.max}
                hint={c.repairHint}
                error={fieldError("repair_rounds")}
                onChange={(value) => set("repair_rounds", value)}
              />
              <NumberField
                name="seed"
                label={c.seedLabel}
                value={values.seed}
                min={meta.seed_min}
                hint={c.seedHint}
                error={fieldError("seed")}
                onChange={(value) => set("seed", value)}
              />
              <div className="field">
                <label className="field-label" htmlFor="field-question_lang">
                  {c.languageLabel}
                </label>
                <select
                  id="field-question_lang"
                  name="question_lang"
                  value={values.question_lang}
                  aria-describedby={hint("field-question_lang", "question_lang", "field-question_lang-hint")}
                  aria-invalid={fieldError("question_lang") ? true : undefined}
                  onChange={(event) => set("question_lang", event.currentTarget.value as ComposerValues["question_lang"])}
                >
                  {meta.question_languages.map((choice) => (
                    <option key={choice.key} value={choice.key}>
                      {choice.label}
                    </option>
                  ))}
                </select>
                <FieldHint id="field-question_lang-hint">{c.languageHint}</FieldHint>
                <FieldError id="field-question_lang-error">{fieldError("question_lang")}</FieldError>
              </div>
            </div>
          </Disclosure>
        </div>

        <div className="step step-go">
          <button type="submit" className="button primary big" disabled={disabled} data-generate="">
            {label}
          </button>
          <p className="field-hint keys">
            <kbd>Ctrl</kbd>
            {c.keysBefore}
            <kbd>Enter</kbd>
            {c.keysAfter}
          </p>
          <ModelStatus />
        </div>
      </form>
    </section>
  );
}

/**
 * @param text what a number field holds
 * @return the number, or NaN while it is empty
 */
function numberOf(text: string): number {
  return text === "" ? Number.NaN : Number(text);
}

/**
 * A wrapper with the id a server message focuses (`field-{name}`) and the message under it.
 *
 * @param props.name the request field
 * @param props.error the server's message for it, or null
 * @param props.children the control
 * @return the wrapper
 */
function Field({ name, error, children }: { name: string; error: string | null; children: ReactNode }) {
  return (
    <div id={`field-${name}`} className="field-box">
      {children}
      <FieldError id={`field-${name}-error`}>{error}</FieldError>
    </div>
  );
}

/**
 * A labelled number input with an optional hint and the server's message.
 *
 * @param props.name the request field (the input's id is `field-{name}`)
 * @param props.label the label
 * @param props.value the value, NaN while empty
 * @param props.min the lowest value
 * @param props.max the highest value, if any
 * @param props.hint a hint under the input
 * @param props.describedBy another element that describes it
 * @param props.error the server's message, or null
 * @param props.onChange called with the typed value
 * @param props.clampOnBlur true to clamp into range when the field loses focus
 * @return the field
 */
function NumberField({
  name,
  label,
  value,
  min,
  max,
  hint,
  describedBy,
  error,
  onChange,
  clampOnBlur = false,
}: {
  name: string;
  label: string;
  value: number;
  min: number;
  max?: number;
  hint?: string;
  describedBy?: string;
  error: string | null;
  onChange: (value: number) => void;
  clampOnBlur?: boolean;
}) {
  const id = `field-${name}`;
  const described = [describedBy, hint ? `${id}-hint` : "", error ? `${id}-error` : ""].filter(Boolean).join(" ");
  return (
    <div className="field">
      <label className="field-label" htmlFor={id}>
        {label}
      </label>
      <input
        id={id}
        className="short-number"
        type="number"
        name={name}
        min={min}
        max={max}
        inputMode="numeric"
        value={Number.isFinite(value) ? value : ""}
        aria-describedby={described || undefined}
        aria-invalid={error ? true : undefined}
        onChange={(event) => onChange(numberOf(event.currentTarget.value))}
        onBlur={clampOnBlur ? () => onChange(clamp(value, min, max ?? Number.MAX_SAFE_INTEGER)) : undefined}
      />
      {hint ? <FieldHint id={`${id}-hint`}>{hint}</FieldHint> : null}
      <FieldError id={`${id}-error`}>{error}</FieldError>
    </div>
  );
}

/**
 * A checkbox row (or a switch) with its name, hint and the server's message.
 *
 * @param props.name the request field (the input's id is `field-{name}`)
 * @param props.label the name
 * @param props.hint what it does
 * @param props.checked whether it is on
 * @param props.error the server's message, or null
 * @param props.onChange called with the new state
 * @param props.asSwitch true to expose it as a switch
 * @return the row
 */
function CheckField({
  name,
  label,
  hint,
  checked,
  error,
  onChange,
  asSwitch = false,
}: {
  name: string;
  label: string;
  hint: string;
  checked: boolean;
  error: string | null;
  onChange: (checked: boolean) => void;
  asSwitch?: boolean;
}) {
  const id = `field-${name}`;
  return (
    <div className="field">
      <label className="check-row" htmlFor={id}>
        <input
          id={id}
          type="checkbox"
          name={name}
          role={asSwitch ? "switch" : undefined}
          checked={checked}
          aria-describedby={[`${id}-hint`, error ? `${id}-error` : ""].filter(Boolean).join(" ")}
          onChange={(event) => onChange(event.currentTarget.checked)}
        />
        <span>
          <span className="radio-name">{label}</span>
          <span className="field-hint" id={`${id}-hint`}>
            {hint}
          </span>
        </span>
      </label>
      <FieldError id={`${id}-error`}>{error}</FieldError>
    </div>
  );
}
