import { useT } from "../i18n";
import { Spinner } from "./Spinner";

/**
 * @return a quiet "Loading" line with a spinner, while a page's data or code arrives
 */
export function PageLoading() {
  const t = useT().common.shell;
  return (
    <p className="page-loading muted" role="status">
      <Spinner />
      <span>{t.loading}</span>
    </p>
  );
}
