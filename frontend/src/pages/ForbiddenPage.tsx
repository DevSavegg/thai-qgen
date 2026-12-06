import { Link } from "react-router";
import { EmptyState } from "../components/EmptyState";
import { PageHead } from "../components/PageHead";
import { useT } from "../i18n";
import { useDocumentTitle } from "../lib/useDocumentTitle";

/**
 * An owner-only page opened by a tester.
 *
 * @return the page
 */
export function ForbiddenPage() {
  const t = useT().common.forbidden;
  useDocumentTitle(t.title);
  return (
    <>
      <PageHead title={t.title} />
      <EmptyState
        title={t.text}
        text={t.sub}
        actions={
          <Link className="button primary" to="/">
            {t.action}
          </Link>
        }
      />
    </>
  );
}
