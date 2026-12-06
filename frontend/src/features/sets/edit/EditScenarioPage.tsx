import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { api } from "../../../api/client";
import { ApiError, errorText, isApiError } from "../../../api/errors";
import type { components } from "../../../api/types";
import { FieldError, FieldHint } from "../../../components/FieldHint";
import { FormField } from "../../../components/FormField";
import { Icon } from "../../../components/Icon";
import { Notice } from "../../../components/Notice";
import { PageHead } from "../../../components/PageHead";
import { PageLoading } from "../../../components/PageLoading";
import { useToast } from "../../../components/Toasts";
import { useT } from "../../../i18n";
import { useDocumentTitle } from "../../../lib/useDocumentTitle";
import { NotFoundPage } from "../../../pages/NotFoundPage";
import { body, refreshSet, scenarioQuery, writeScenario } from "../api";
import "../sets.css";

type ScenarioContext = components["schemas"]["ScenarioContext"];

/**
 * The edit form of one scenario.
 *
 * @param props.context the scenario with its questions
 * @return the page
 */
function EditScenarioForm({ context }: { context: ScenarioContext }) {
  const t = useT().sets;
  const network = useT().common.errors.network;
  const client = useQueryClient();
  const navigate = useNavigate();
  const { toast } = useToast();
  const { scenario, items, job_id: jobId } = context;
  const [title, setTitle] = useState(scenario.title);
  const [text, setText] = useState(scenario.text);
  const [problem, setProblem] = useState<ApiError | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const back = `/jobs/${jobId}#scenario-${scenario.id}`;
  const where = problem?.field === "title" ? "title" : problem?.field === "text" ? "text" : null;
  useDocumentTitle(t.editScenario.title(scenario.number));

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setSaving(true);
    setProblem(null);
    setFailure(null);
    try {
      const result = body(
        (
          await api.PATCH("/api/scenarios/{scenario_id}", {
            params: { path: { scenario_id: scenario.id } },
            body: { title, text },
          })
        ).data,
      );
      writeScenario(client, jobId, result.scenario);
      void refreshSet(client, jobId);
      toast(t.toasts.scenarioSaved(scenario.number) + (result.task ? t.toasts.checkingAgain : ""));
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
        title={t.editScenario.title(scenario.number)}
        lede={<span lang={context.set_lang ?? undefined}>{context.set_name}</span>}
      />
      {failure ? <Notice kind="error">{failure}</Notice> : null}
      {problem && where === null ? <Notice kind="error">{problem.detail}</Notice> : null}
      <div className="edit-layout">
        <form className="panel edit-form" onSubmit={(event) => void submit(event)} noValidate>
          <FormField
            id="title"
            name="title"
            label={t.editScenario.titleField}
            required
            lang={scenario.lang}
            value={title}
            error={where === "title" ? problem?.detail : null}
            onChange={(event) => setTitle(event.target.value)}
          />
          <div className="field">
            <label className="field-label" htmlFor="text">
              {t.editScenario.textField}
            </label>
            <textarea
              id="text"
              name="text"
              rows={10}
              required
              lang={scenario.lang}
              value={text}
              aria-invalid={where === "text" ? true : undefined}
              aria-describedby={where === "text" ? "text-error" : undefined}
              onChange={(event) => setText(event.target.value)}
            />
            <FieldError id="text-error">{where === "text" ? problem?.detail : null}</FieldError>
          </div>
          <FieldHint>{t.editScenario.hint(scenario.n_items)}</FieldHint>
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
        <aside className="panel edit-aside" aria-label={t.editScenario.asideLabel}>
          <h2 className="small-title">{scenario.numbers_phrase ?? t.editScenario.noQuestions}</h2>
          {items.length ? (
            <ol className="scenario-stems">
              {items.map((item) => (
                <li key={item.item_id} value={item.number} lang={item.lang}>
                  {item.stem}
                </li>
              ))}
            </ol>
          ) : null}
        </aside>
      </div>
    </>
  );
}

/**
 * The edit page of one scenario, `/jobs/:jobId/scenarios/:scenarioId/edit`.
 *
 * @return the page
 */
export function EditScenarioPage() {
  const t = useT().sets.editScenario;
  const network = useT().common.errors.network;
  const params = useParams();
  const id = Number(params.scenarioId);
  const valid = Number.isInteger(id) && id > 0;
  const query = useQuery({ ...scenarioQuery(id), enabled: valid });
  if (!valid || (query.isError && isApiError(query.error) && query.error.status === 404)) {
    return <NotFoundPage what={t.notFound(params.scenarioId ?? "")} />;
  }
  if (query.isPending) {
    return <PageLoading />;
  }
  if (query.isError) {
    return <Notice kind="error">{errorText(query.error, network)}</Notice>;
  }
  return <EditScenarioForm context={query.data} />;
}
