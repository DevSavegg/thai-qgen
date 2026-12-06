import { useQuery } from "@tanstack/react-query";
import { useId, useState, type FormEvent } from "react";
import { Navigate, useNavigate, useSearchParams } from "react-router";
import { errorText } from "../../api/errors";
import { sessionQuery, useSignIn } from "../../api/queries";
import { FieldHint } from "../../components/FieldHint";
import { FormField } from "../../components/FormField";
import { Notice } from "../../components/Notice";
import { useT } from "../../i18n";
import { safeNext } from "../../lib/safeNext";
import { useDocumentTitle } from "../../lib/useDocumentTitle";
import { AuthCard } from "../../shell/AuthShell";

/**
 * Sign in. While no owner exists it says how setup works. A refusal shows the
 * server's sentence; the lock policy comes from the session. A signed-in browser goes straight
 * on to `next` (a safe local path) or home.
 *
 * @return the sign-in card
 */
export function LoginPage() {
  const t = useT().common;
  const a = t.auth;
  useDocumentTitle(a.login.title);
  const [params] = useSearchParams();
  const next = safeNext(params.get("next")) ?? "/";
  const session = useQuery(sessionQuery());
  const signIn = useSignIn();
  const navigate = useNavigate();
  const id = useId();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");

  if (session.data?.signed_in) {
    return <Navigate to={next} replace />;
  }

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    signIn.mutate(
      { username, password },
      {
        onSuccess: () => navigate(next, { replace: true }),
        onError: () => setPassword(""),
      },
    );
  };

  const policy = session.data?.lock_policy;
  return (
    <AuthCard title={a.login.title} foot={a.login.foot}>
      {session.data?.setup_pending ? <Notice kind="info">{a.login.setupPending}</Notice> : null}
      {signIn.isError ? <Notice kind="error">{errorText(signIn.error, t.errors.network)}</Notice> : null}
      <form className="auth-form" onSubmit={submit}>
        <FormField
          id={`${id}-username`}
          label={a.usernameLabel}
          name="username"
          type="text"
          autoComplete="username"
          autoCapitalize="none"
          spellCheck={false}
          maxLength={64}
          required
          value={username}
          onChange={(event) => setUsername(event.target.value)}
        />
        <FormField
          id={`${id}-password`}
          label={a.passwordLabel}
          name="password"
          type="password"
          autoComplete="current-password"
          maxLength={512}
          required
          value={password}
          onChange={(event) => setPassword(event.target.value)}
        />
        <button type="submit" className="button primary wide" disabled={signIn.isPending}>
          {a.login.submit}
        </button>
        {policy ? (
          <FieldHint>{a.login.lockPolicy(policy.max_failures, policy.window_minutes, policy.lock_minutes)}</FieldHint>
        ) : null}
      </form>
    </AuthCard>
  );
}
