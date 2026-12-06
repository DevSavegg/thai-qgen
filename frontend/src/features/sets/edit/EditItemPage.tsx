import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { api } from "../../../api/client";
import { ApiError, errorText, isApiError } from "../../../api/errors";
import { keys } from "../../../api/keys";
import type { components, Item } from "../../../api/types";
import { FieldError, FieldHint } from "../../../components/FieldHint";
import { Icon } from "../../../components/Icon";
import { Notice } from "../../../components/Notice";
import { PageHead } from "../../../components/PageHead";
import { PageLoading } from "../../../components/PageLoading";
import { useToast } from "../../../components/Toasts";
import { useT } from "../../../i18n";
import { useDocumentTitle } from "../../../lib/useDocumentTitle";
import { NotFoundPage } from "../../../pages/NotFoundPage";
import { body, itemQuery, refreshSet, writeItem } from "../api";
import { letter } from "../text";
import "../sets.css";

type ItemEdit = components["schemas"]["ItemEdit"];

/** The fields a server message can be about, and where the form shows it. */
type Spot = "stem" | "answer" | "rationale";

/**
 * @param error the refusal
 * @return where its message belongs in the form, or null for the notice above it
 */
function spotOf(error: ApiError): Spot | null {
  const field = error.field ?? "";
  if (field === "stem") {
    return "stem";
  }
  if (field === "rationale") {
    return "rationale";
  }
  if (field.startsWith("option") || field.startsWith("answer") || field === "is_true") {
    return "answer";
  }
  return null;
}

/** The values the form holds. */
interface Draft {
  stem: string;
  options: string[];
  keys: number[];
  rationale: string;
}

/**
 * @param item the question
 * @return the form's first values: the shown version, with A as the key of a single-answer
 *         question that has none
 */
function draftOf(item: Item): Draft {
  const keys = item.answer_indices.length ? [...item.answer_indices] : item.type === "multi" ? [] : [0];
  return { stem: item.stem, options: [...item.options], keys, rationale: item.rationale };
}

/**
 * @param item the question
 * @param draft the form's values
 * @return the edit request for the question's type
 */
function requestOf(item: Item, draft: Draft): ItemEdit {
  const base: ItemEdit = { stem: draft.stem, rationale: draft.rationale };
  if (item.type === "true_false") {
    return { ...base, answer_index: draft.keys[0] ?? null };
  }
  if (item.type === "multi") {
    return { ...base, options: draft.options, answer_indices: [...draft.keys].sort((a, b) => a - b) };
  }
  return { ...base, options: draft.options, answer_index: draft.keys[0] ?? null };
}

/**
 * The edit form of one question.
 *
 * @param props.item the question
 * @param props.jobId the set id
 * @param props.setName the set's name
 * @param props.setLang the set's language
 * @return the page
 */
function EditItemForm({ item, jobId, setName, setLang }: { item: Item; jobId: number; setName: string; setLang: string | null }) {
  const t = useT().sets;
  const network = useT().common.errors.network;
  const client = useQueryClient();
  const navigate = useNavigate();
  const { toast } = useToast();
  const [draft, setDraft] = useState<Draft>(() => draftOf(item));
  const [problem, setProblem] = useState<ApiError | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const back = `/jobs/${jobId}#item-${item.item_id}`;
  const trueFalse = item.type === "true_false";
  const multi = item.type === "multi";
  const spot = problem ? spotOf(problem) : null;
  const message = (where: Spot) => (problem && spot === where ? problem.detail : null);
  useDocumentTitle(t.edit.pageTitle(item.number));

  const setKey = (index: number, on: boolean) =>
    setDraft((current) => ({
      ...current,
      keys: multi
        ? on
          ? [...new Set([...current.keys, index])]
          : current.keys.filter((key) => key !== index)
        : [index],
    }));

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setSaving(true);
    setProblem(null);
    setFailure(null);
    try {
      const result = body(
        (await api.PATCH("/api/items/{item_id}", { params: { path: { item_id: item.item_id } }, body: requestOf(item, draft) }))
          .data,
      );
      writeItem(client, jobId, result.item);
      client.setQueryData(keys.item(item.item_id), (old: unknown) =>
        old && typeof old === "object" ? { ...old, item: result.item } : old,
      );
      void refreshSet(client, jobId);
      toast(t.toasts.saved(result.item.number) + (result.task ? t.toasts.checkingAgain : ""));
      void navigate(back);
    } catch (error) {
      if (isApiError(error)) {
        setProblem(error);
      } else {
        setFailure(errorText(error, network));
      }
    } finally {
      setSaving(false);
    }
  };

  const errorId = (where: Spot) => (message(where) ? `${where}-error` : undefined);

  return (
    <>
      <PageHead
        crumbs={
          <Link className="back-link" to={back}>
            <Icon name="back" />
            {t.edit.back}
          </Link>
        }
        eyebrow={t.edit.eyebrow(jobId)}
        title={t.edit.title(item.number)}
        lede={<span lang={setLang ?? undefined}>{setName}</span>}
      />
      {failure ? <Notice kind="error">{failure}</Notice> : null}
      {problem && spot === null ? <Notice kind="error">{problem.detail}</Notice> : null}
      <div className="edit-layout">
        <form className="panel edit-form" onSubmit={(event) => void submit(event)} noValidate>
          <div className="field">
            <label className="field-label" htmlFor="stem">
              {trueFalse ? t.edit.statement : t.edit.stem}
            </label>
            <textarea
              id="stem"
              name="stem"
              rows={3}
              required
              lang={item.lang}
              value={draft.stem}
              aria-invalid={message("stem") ? true : undefined}
              aria-describedby={errorId("stem")}
              onChange={(event) => setDraft({ ...draft, stem: event.target.value })}
            />
            <FieldError id={errorId("stem")}>{message("stem")}</FieldError>
          </div>

          {trueFalse ? (
            <fieldset className="field" aria-describedby={errorId("answer")}>
              <legend className="field-label">{t.edit.trueFalse}</legend>
              <div className="radio-list">
                {item.options.map((option, index) => (
                  <label className="radio-row" key={index}>
                    <input
                      type="radio"
                      name="answer_index"
                      value={index}
                      checked={draft.keys[0] === index}
                      onChange={() => setKey(index, true)}
                    />
                    <span className="radio-name" lang={item.lang}>
                      {option}
                    </span>
                  </label>
                ))}
              </div>
              <FieldError id={errorId("answer")}>{message("answer")}</FieldError>
            </fieldset>
          ) : (
            <fieldset className="field" aria-describedby={["options-hint", errorId("answer")].filter(Boolean).join(" ")}>
              <legend className="field-label">{t.edit.options}</legend>
              <FieldHint id="options-hint">{multi ? t.edit.multiHint : t.edit.singleHint}</FieldHint>
              {draft.options.map((option, index) => {
                const name = letter(index);
                const keyText = multi ? t.edit.isRightAnswer(name) : t.edit.isKey(name);
                return (
                  <div className="option-edit" key={index}>
                    <label className="key-pick" title={keyText}>
                      <input
                        type={multi ? "checkbox" : "radio"}
                        name={multi ? "answer_indices" : "answer_index"}
                        value={index}
                        checked={draft.keys.includes(index)}
                        onChange={(event) => setKey(index, event.target.checked)}
                      />
                      <span className="q-letter" aria-hidden="true">
                        {name}
                      </span>
                      <span className="visually-hidden">{keyText}</span>
                    </label>
                    <textarea
                      name={`option_${String.fromCharCode(97 + index)}`}
                      rows={2}
                      required
                      lang={item.lang}
                      aria-label={t.edit.option(name)}
                      value={option}
                      onChange={(event) =>
                        setDraft({
                          ...draft,
                          options: draft.options.map((text, at) => (at === index ? event.target.value : text)),
                        })
                      }
                    />
                  </div>
                );
              })}
              <FieldError id={errorId("answer")}>{message("answer")}</FieldError>
            </fieldset>
          )}

          <div className="field">
            <label className="field-label" htmlFor="rationale">
              {t.edit.rationale}
            </label>
            <textarea
              id="rationale"
              name="rationale"
              rows={3}
              required
              lang={item.lang}
              value={draft.rationale}
              aria-invalid={message("rationale") ? true : undefined}
              aria-describedby={errorId("rationale")}
              onChange={(event) => setDraft({ ...draft, rationale: event.target.value })}
            />
            <FieldError id={errorId("rationale")}>{message("rationale")}</FieldError>
          </div>
          <FieldHint>{t.edit.hint}</FieldHint>
          <div className="form-actions">
            <button type="submit" className="button primary" disabled={saving}>
              <Icon name="check" />
              <span>{t.edit.save}</span>
            </button>
            <Link className="button quiet" to={back}>
              {t.edit.cancel}
            </Link>
          </div>
        </form>
        <aside className="panel edit-aside" aria-label={t.edit.asideLabel}>
          <h2 className="small-title">{item.evidence_found ? t.card.source : t.card.notFound}</h2>
          <blockquote className="passage" lang={item.lang}>
            {item.source_sentence ?? item.evidence}
          </blockquote>
        </aside>
      </div>
    </>
  );
}

/**
 * The edit page of one question, `/jobs/:jobId/items/:itemId/edit`.
 *
 * @return the page
 */
export function EditItemPage() {
  const t = useT().sets.edit;
  const network = useT().common.errors.network;
  const params = useParams();
  const id = Number(params.itemId);
  const valid = Number.isInteger(id) && id > 0;
  const query = useQuery({ ...itemQuery(id), enabled: valid });
  if (!valid || (query.isError && isApiError(query.error) && query.error.status === 404)) {
    return <NotFoundPage what={t.itemNotFound(params.itemId ?? "")} />;
  }
  if (query.isPending) {
    return <PageLoading />;
  }
  if (query.isError) {
    return <Notice kind="error">{errorText(query.error, network)}</Notice>;
  }
  const context = query.data;
  return (
    <EditItemForm
      item={context.item}
      jobId={context.job_id}
      setName={context.set_name}
      setLang={context.set_lang}
    />
  );
}
