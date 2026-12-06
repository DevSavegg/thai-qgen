import type { ReactNode } from "react";
import type { components, Tone } from "../../../api/types";
import { Icon, type IconName } from "../../../components/Icon";
import { useT } from "../../../i18n";
import { checkRows, type CheckKind } from "../text";

type Check = components["schemas"]["Check"];

/** The icon each check row kind shows. */
const KIND_ICONS: Record<CheckKind, IconName> = { ok: "check", bad: "cross", warn: "alert" };

/** The icon each chip tone shows. */
const TONE_ICONS: Record<Tone, IconName | null> = { ok: "check", warn: "alert", bad: "cross", busy: "clock", plain: null };

/**
 * A status chip that opens and closes a checks panel.
 *
 * @param props.tone the chip's tone
 * @param props.label the chip's words
 * @param props.open true while the panel shows
 * @param props.controls the panel's id
 * @param props.onToggle called on press
 * @return the chip button
 */
export function ChipToggle({
  tone,
  label,
  open,
  controls,
  onToggle,
}: {
  tone: Tone;
  label: ReactNode;
  open: boolean;
  controls: string;
  onToggle: () => void;
}) {
  const icon = TONE_ICONS[tone];
  return (
    <button
      type="button"
      className={`chip ${tone} chip-button`}
      aria-expanded={open}
      aria-controls={controls}
      onClick={onToggle}
    >
      {icon ? <Icon name={icon} /> : null}
      <span>{label}</span>
      <Icon name="down" />
    </button>
  );
}

/**
 * The checks of a question or scenario, failures first.
 *
 * @param props.checks the checks
 * @param props.labels check name to words, from meta
 * @param props.order the preferred order of names, from meta
 * @param props.empty the sentence when no check ran
 * @param props.lang the language of the check details
 * @return the list, or the empty sentence
 */
export function ChecksList({
  checks,
  labels,
  order,
  empty,
  lang,
}: {
  checks: readonly Check[];
  labels: Record<string, string>;
  order: readonly string[];
  empty: string;
  lang?: string | null;
}) {
  const state = useT().sets.card.checkState;
  const rows = checkRows(checks, labels, order);
  if (!rows.length) {
    return <p className="field-hint">{empty}</p>;
  }
  return (
    <ul className="check-list">
      {rows.map((row, index) => (
        <li className={`check ${row.kind}`} key={`${row.name}-${index}`} data-check={row.name}>
          <span className="check-icon">
            <Icon name={KIND_ICONS[row.kind]} label={state[row.kind]} />
          </span>
          <span className="check-text">
            <span className="check-label">{row.label}</span>
            {row.detail ? (
              <span className="check-detail" lang={lang ?? undefined}>
                {row.detail}
              </span>
            ) : null}
          </span>
        </li>
      ))}
    </ul>
  );
}
