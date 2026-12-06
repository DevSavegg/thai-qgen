import { useQuery } from "@tanstack/react-query";
import { useId, useState, type FormEvent } from "react";
import { Link, useNavigate, useSearchParams } from "react-router";
import { errorText, isApiError } from "../../api/errors";
import { codeCheckQuery, sessionQuery, useCreateOwner, useSignUp } from "../../api/queries";
import { FormField } from "../../components/FormField";
import { Notice } from "../../components/Notice";
import { PageLoading } from "../../components/PageLoading";
import { useT } from "../../i18n";
import { useDocumentTitle } from "../../lib/useDocumentTitle";
import { AuthCard } from "../../shell/AuthShell";
import { InvalidLinkPage } from "./InvalidLinkPage";

/** The fields of the account form. */
const FIELDS = ["username", "password", "confirm"] as const;

/**
 * @param error what the code check or the form threw
 * @return true when the link itself is unusable (404 invalid_link or not_found)
 */
function linkGone(error: unknown): boolean {
  return isApiError(error) && error.status === 404;
}

/**
 * The owner setup page and the invite sign-up page: both check the link's code
 * first (an unusable one shows "This link doesn't work"), then ask for a username and a
 * password twice. The server's message for a field shows under that field; other refusals
 * show above the form.
 *
 * @param props.kind "setup" for the owner, "signup" for a tester
 * @return the page
 */
export function NewAccountPage({ kind }: { kind: "setup" | "signup" }) {
  const t = useT().common;
  const a = t.auth;
  const copy = kind === "setup" ? a.setup : a.signup;
  const [params] = useSearchParams();
  const code = params.get("code") ?? "";
  const check = useQuery({ ...codeCheckQuery(kind, code), enabled: code !== "" });
  const session = useQuery(sessionQuery());
  const createOwner = useCreateOwner();
  const signUp = useSignUp();
  const mutation = kind === "setup" ? createOwner : signUp;
  const navigate = useNavigate();
  const id = useId();
  const [values, setValues] = useState({ username: "", password: "", confirm: "" });
  const gone = !code || linkGone(check.error) || linkGone(mutation.error);
  useDocumentTitle(gone ? null : copy.pageTitle);

  if (gone) {
    return <InvalidLinkPage />;
  }
  if (check.isPending) {
    return <PageLoading />;
  }
  if (check.isError) {
    return (
      <AuthCard title={copy.title}>
        <Notice kind="error">{errorText(check.error, t.errors.network)}</Notice>
      </AuthCard>
    );
  }

  const error = mutation.error;
  const fieldError = (field: (typeof FIELDS)[number]) => (isApiError(error) ? error.fieldMessage(field) : null);
  const formError = error && !FIELDS.some((field) => fieldError(field)) ? errorText(error, t.errors.network) : null;
  const rules = session.data?.rules;

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    mutation.mutate({ code, ...values }, { onSuccess: () => navigate("/", { replace: true }) });
  };
  const set = (field: (typeof FIELDS)[number]) => (event: { target: { value: string } }) =>
    setValues((current) => ({ ...current, [field]: event.target.value }));

  return (
    <AuthCard
      title={copy.title}
      lede={copy.lede}
      foot={
        kind === "signup" ? (
          <>
            {a.signup.foot}
            <Link to="/login">{a.signup.footLink}</Link>
          </>
        ) : null
      }
    >
      {kind === "signup" && rules ? (
        <Notice kind="info">
          <p>
            <strong>{a.signup.beforeUpload}</strong> {rules.privacy_note}
          </p>
        </Notice>
      ) : null}
      {formError ? <Notice kind="error">{formError}</Notice> : null}
      <form className="auth-form" onSubmit={submit}>
        <FormField
          id={`${id}-username`}
          label={a.usernameLabel}
          hint={rules?.username}
          error={fieldError("username")}
          name="username"
          type="text"
          autoComplete="username"
          autoCapitalize="none"
          spellCheck={false}
          maxLength={32}
          required
          value={values.username}
          onChange={set("username")}
        />
        <FormField
          id={`${id}-password`}
          label={a.passwordLabel}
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
          label={a.passwordAgainLabel}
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
        <button type="submit" className="button primary wide" disabled={mutation.isPending}>
          {copy.submit}
        </button>
      </form>
    </AuthCard>
  );
}
