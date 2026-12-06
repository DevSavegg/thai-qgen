import { Link } from "react-router";
import { useT } from "../i18n";
import { Mark } from "./Mark";

/**
 * @param props.link true to link to the home page (the public shell shows it without a link)
 * @return the mark and the app name
 */
export function Wordmark({ link = true }: { link?: boolean }) {
  const t = useT();
  if (!link) {
    return (
      <span className="wordmark">
        <Mark />
        <span>{t.common.app.name}</span>
      </span>
    );
  }
  return (
    <Link className="wordmark" to="/">
      <Mark />
      <span>{t.common.app.name}</span>
    </Link>
  );
}
