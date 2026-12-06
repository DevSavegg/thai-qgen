import { useQuery } from "@tanstack/react-query";
import { useId, useState, type FormEvent } from "react";
import { useNavigate, useSearchParams } from "react-router";
import { errorText, isApiError } from "../../api/errors";
import { codeCheckQuery, sessionQuery, useResetPassword } from "../../api/queries";
import { FormField } from "../../components/FormField";
import { Notice } from "../../components/Notice";
import { PageLoading } from "../../components/PageLoading";
import { useT } from "../../i18n";
import { useDocumentTitle } from "../../lib/useDocumentTitle";
import { AuthCard } from "../../shell/AuthShell";
import { InvalidLinkPage } from "./InvalidLinkPage";

/** The fields of the reset form. */
const FIELDS = ["password", "confirm"] as const;

/**
 * /reset?code=: sets a new password from a reset link. It names the account the
 * link belongs to; every browser signed in to it is signed out, and this one is signed in.
 *
 * @return the page
 */
export function ResetPage() {
  const t = useT().common;
  const a = t.auth;
  const [params] = useSearchParams();
  const code = params.get("code") ?? "";
  const check = useQuery({ ...codeCheckQuery("reset", code), enabled: code !== "" });
  const session = useQuery(sessionQuery());
  const reset = useResetPassword();
  const navigate = useNavigate();
  const id = useId();
  const [values, setValues] = useState({ password: "", confirm: "" });
  const gone =
    !code ||
    (isApiError(check.error) && check.error.status === 404) ||
    (isApiError(reset.error) && reset.error.status === 404);
  useDocumentTitle(gone ? null : a.reset.pageTitle);

  if (gone) {
    return <InvalidLinkPage />;
  }
  if (check.isPending) {
    return <PageLoading />;
  }
  if (check.isError) {
    return (
      <AuthCard title={a.reset.title}>
        <Notice kind="error">{errorText(check.error, t.errors.network)}</Notice>
      </AuthCard>
    );
  }

  const error = reset.error;
  const fieldError = (field: (typeof FIELDS)[number]) => (isApiError(error) ? error.fieldMessage(field) : null);
  const formError = error && !FIELDS.some((field) => fieldError(field)) ? errorText(error, t.errors.network) : null;
  const rules = session.data?.rules;

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    reset.mutate({ code, ...values }, { onSuccess: () => navigate("/", { replace: true }) });
  };
  const set = (field: (typeof FIELDS)[number]) => (event: { target: { value: string } }) =>
    setValues((current) => ({ ...current, [field]: event.target.value }));

  return (
    <AuthCard
      title={a.reset.title}
      lede={
        <>
          {a.reset.ledeBefore}
          <strong>{check.data.username}</strong>
          {a.reset.ledeAfter}
        </>
      }
    >
      {formError ? <Notice kind="error">{formError}</Notice> : null}
      <form className="auth-form" onSubmit={submit}>
        <FormField
          id={`${id}-password`}
          label={a.newPasswordLabel}
          hint={rules?.password}
          error={fieldError("password")}
          name="password"
          type="password"
          autoComplete="new-password"
          minLength={10}
          maxLength={128}
          required
          value={values.password}
          onChange={set("password")}
        />
        <FormField
          id={`${id}-confirm`}
          label={a.newPasswordAgainLabel}
          error={fieldError("confirm")}
          name="confirm"
          type="password"
          autoComplete="new-password"
          minLength={10}
          maxLength={128}
          required
          value={values.confirm}
          onChange={set("confirm")}
        />
        <button type="submit" className="button primary wide" disabled={reset.isPending}>
          {a.reset.submit}
        </button>
      </form>
    </AuthCard>
  );
}
