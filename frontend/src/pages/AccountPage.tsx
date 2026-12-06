import { useQuery } from "@tanstack/react-query";
import { useId, useState, type FormEvent } from "react";
import { useNavigate } from "react-router";
import { errorText, isApiError } from "../api/errors";
import { accountQuery, sessionQuery, useChangePassword, useSignOut } from "../api/queries";
import { Facts } from "../components/Facts";
import { FieldHint } from "../components/FieldHint";
import { FormField } from "../components/FormField";
import { Notice } from "../components/Notice";
import { PageHead } from "../components/PageHead";
import { PageLoading } from "../components/PageLoading";
import { Day } from "../components/Time";
import { useT } from "../i18n";
import { useDocumentTitle } from "../lib/useDocumentTitle";

/** The fields of the password form. */
const FIELDS = ["current", "password", "confirm"] as const;

/**
 * Account: who is signed in, the change-password form and Sign out.
 *
 * @return the page
 */
export function AccountPage() {
  const t = useT().common;
  const a = t.account;
  useDocumentTitle(a.title);
  const account = useQuery(accountQuery());
  const session = useQuery(sessionQuery());
  const change = useChangePassword();
  const signOut = useSignOut();
  const navigate = useNavigate();
  const id = useId();
  const [values, setValues] = useState({ current: "", password: "", confirm: "" });
  const [changed, setChanged] = useState(false);

  const error = change.error;
  const fieldError = (field: (typeof FIELDS)[number]) => (isApiError(error) ? error.fieldMessage(field) : null);
  const formError = error && !FIELDS.some((field) => fieldError(field)) ? errorText(error, t.errors.network) : null;

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setChanged(false);
    change.mutate(values, {
      onSuccess: () => {
        setValues({ current: "", password: "", confirm: "" });
        setChanged(true);
      },
    });
  };
  const set = (field: (typeof FIELDS)[number]) => (event: { target: { value: string } }) =>
    setValues((current) => ({ ...current, [field]: event.target.value }));

  const leave = () => {
    signOut.mutate(undefined, { onSuccess: () => navigate("/login", { replace: true }) });
  };

  const data = account.data;
  return (
    <>
      <PageHead title={a.title} lede={a.lede} />
      {changed ? <Notice kind="ok">{a.changed}</Notice> : null}
      {account.isPending ? <PageLoading /> : null}
      {account.isError ? <Notice kind="error">{errorText(account.error, t.errors.network)}</Notice> : null}
      {data ? (
        <>
          <Facts
            facts={[
              { term: a.username, value: data.user.username },
              { term: a.role, value: data.user.is_owner ? a.roleOwner : a.roleTester },
              { term: a.made, value: <Day value={data.user.created_at} /> },
              { term: a.signedInOn, value: a.browsers(data.sessions) },
            ]}
          />
          {data.privacy_note ? (
            <p className="muted small">
              {data.privacy_note}
              {a.privacyTail}
            </p>
          ) : null}
        </>
      ) : null}

      <section aria-labelledby={`${id}-change`}>
        <h2 className="section-title" id={`${id}-change`}>
          {a.changeTitle}
        </h2>
        {formError ? <Notice kind="error">{formError}</Notice> : null}
        <form className="narrow-form" onSubmit={submit}>
          <FormField
            id={`${id}-current`}
            label={a.current}
            error={fieldError("current")}
            name="current"
            type="password"
            autoComplete="current-password"
            maxLength={512}
            required
            value={values.current}
            onChange={set("current")}
          />
          <FormField
            id={`${id}-password`}
            label={t.auth.newPasswordLabel}
            hint={session.data?.rules.password}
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
            label={t.auth.newPasswordAgainLabel}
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
          <button type="submit" className="button primary" disabled={change.isPending}>
            {a.submit}
          </button>
          <FieldHint>{a.submitHint}</FieldHint>
        </form>
      </section>

      <section aria-labelledby={`${id}-signout`}>
        <h2 className="section-title" id={`${id}-signout`}>
          {a.signOutTitle}
        </h2>
        <p className="muted">{a.signOutText}</p>
        <button type="button" className="button" onClick={leave} disabled={signOut.isPending}>
          {a.signOut}
        </button>
      </section>
    </>
  );
}
