import type { ReactNode } from "react";
import type { Tone } from "../api/types";
import { Icon, type IconName } from "./Icon";

/** The icon each tone shows unless a chip names its own. */
const TONE_ICONS: Record<Tone, IconName | null> = {
  ok: "check",
  warn: "alert",
  bad: "cross",
  busy: "clock",
  plain: null,
};

/**
 * A status pill: an icon and words, so the state never rests on colour alone.
 *
 * @param props.tone ok, warn, bad, busy or plain
 * @param props.symbol an icon to use instead of the tone's own
 * @param props.children the words
 * @return the chip
 */
export function Chip({ tone = "plain", symbol, children }: { tone?: Tone; symbol?: IconName | null; children: ReactNode }) {
  const icon = symbol === undefined ? TONE_ICONS[tone] : symbol;
  return (
    <span className={`chip ${tone}`}>
      {icon ? <Icon name={icon} /> : null}
      <span>{children}</span>
    </span>
  );
}

/**
 * @param props.tone ok, warn, bad or plain
 * @param props.title a longer explanation shown on hover
 * @param props.children the words
 * @return a small badge without an icon
 */
export function Badge({ tone = "plain", title, children }: { tone?: Tone; title?: string; children: ReactNode }) {
  return (
    <span className={`badge ${tone}`} title={title}>
      {children}
    </span>
  );
}
