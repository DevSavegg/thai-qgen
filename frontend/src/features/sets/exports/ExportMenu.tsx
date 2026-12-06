import type { ExportFormatInfo, ShowFilter } from "../../../api/types";
import { Icon } from "../../../components/Icon";
import { MenuButton } from "../../../components/MenuButton";
import { useT } from "../../../i18n";
import { exportHref } from "../api";

/**
 * The Export menu: one download link per format from /api/meta, for the
 * questions the current filter shows.
 *
 * @param props.jobId the set id
 * @param props.show the filter in effect
 * @param props.shown how many questions the filter shows
 * @param props.filterLabel the filter's words, shown when it is not "all"
 * @param props.formats the export formats from meta
 * @return the menu
 */
export function ExportMenu({
  jobId,
  show,
  shown,
  filterLabel,
  formats,
}: {
  jobId: number;
  show: ShowFilter;
  shown: number;
  filterLabel: string;
  formats: readonly ExportFormatInfo[];
}) {
  const t = useT().sets.exports;
  return (
    <MenuButton
      buttonClassName="button primary"
      button={
        <>
          <Icon name="download" />
          <span>{t.button}</span>
          <Icon name="down" />
        </>
      }
    >
      <p className="menu-note">
        {t.note(shown)}
        {show === "all" ? "" : t.noteFilter(filterLabel)}.
      </p>
      <ul className="menu-list">
        {formats.map((format) => (
          <li key={format.key}>
            <a className="menu-item" href={exportHref(jobId, format.key, show)} download>
              <span className="menu-name">{t.item(format.key, format.label)}</span>
              <span className="menu-hint">{format.hint}</span>
            </a>
          </li>
        ))}
      </ul>
    </MenuButton>
  );
}
