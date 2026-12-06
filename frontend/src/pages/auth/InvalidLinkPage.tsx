import { Link } from "react-router";
import { useT } from "../../i18n";
import { useDocumentTitle } from "../../lib/useDocumentTitle";
import { AuthCard } from "../../shell/AuthShell";

/**
 * Any unusable invite, reset or setup link (used, withdrawn or expired): says so and offers
 * the sign-in page.
 *
 * @return the card
 */
export function InvalidLinkPage() {
  const t = useT().common.auth.invalid;
  useDocumentTitle(t.pageTitle);
  return (
    <AuthCard title={t.title}>
      <p>{t.text}</p>
      <Link className="button primary wide" to="/login">
        {t.action}
      </Link>
    </AuthCard>
  );
}
