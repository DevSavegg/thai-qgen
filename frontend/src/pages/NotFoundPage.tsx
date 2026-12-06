import { Link } from "react-router";
import { EmptyState } from "../components/EmptyState";
import { PageHead } from "../components/PageHead";
import { useT } from "../i18n";
import { useDocumentTitle } from "../lib/useDocumentTitle";

/**
 * Nothing at this address, or a deleted thing. Feature pages pass what is missing,
 * e.g. "question set 12".
 *
 * @param props.what what was not found (default: a page at this address)
 * @return the page
 */
export function NotFoundPage({ what }: { what?: string }) {
  const t = useT().common.notFound;
  useDocumentTitle(t.title);
  return (
    <>
      <PageHead title={t.title} />
      <EmptyState
        title={t.thing(what ?? t.page)}
        text={t.sub}
        actions={
          <>
            <Link className="button primary" to="/jobs">
              {t.sets}
            </Link>
            <Link className="button quiet" to="/lessons">
              {t.lessons}
            </Link>
          </>
        }
      />
    </>
  );
}
