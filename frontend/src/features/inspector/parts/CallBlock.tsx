import type { Lang } from "../../../api/types";
import { Badge } from "../../../components/Chip";
import { Disclosure } from "../../../components/Disclosure";
import { useT } from "../../../i18n";
import { number, seconds } from "../../../lib/format";
import type { Call } from "../api";

/**
 * One model call, collapsed: its numbers on one line, then the server's timing, any errors,
 * every message sent and the raw reply.
 *
 * @param props.call the call
 * @param props.label its name, e.g. "Call 2"
 * @param props.lang the lesson's language (messages and reply carry it)
 * @return the disclosure
 */
export function CallBlock({ call, label, lang }: { call: Call; label: string; lang: Lang | null }) {
  const t = useT().library.inspector.call;
  const chunk = call.chunk_id ?? (call.chunk_index === null ? "-" : String(call.chunk_index));
  const errors = [call.error, ...call.item_errors].filter((error): error is string => Boolean(error));
  const summary = (
    <>
      <strong>{label}</strong>
      {` · ${t.round(call.round)} · ${t.chunk(chunk)} · ${t.slots(call.slots.join(", "))} · ${call.model ?? t.noReply} · `}
      {`${t.tokens(number(call.prompt_tokens), number(call.completion_tokens))} · ${seconds(call.wall_s)}`}
      {call.error ? (
        <>
          {" "}
          <Badge tone="bad">{t.failed}</Badge>
        </>
      ) : null}
    </>
  );
  return (
    <Disclosure label={summary} className="call">
      <p className="muted small">
        {t.serverTime(
          seconds(call.timing.load_s),
          seconds(call.timing.prompt_s),
          seconds(call.timing.generate_s),
          seconds(call.timing.total_s),
        )}
      </p>
      {errors.length ? (
        <ul className="errors">
          {errors.map((error, index) => (
            <li key={index}>{error}</li>
          ))}
        </ul>
      ) : null}
      {call.messages.map((message, index) => (
        <Disclosure key={index} label={t.message(message.role, number(message.content.length))}>
          <pre className="text" lang={lang ?? undefined}>
            {message.content}
          </pre>
        </Disclosure>
      ))}
      <Disclosure label={t.rawReply}>
        <pre className="text" lang={lang ?? undefined}>
          {call.reply ?? t.noReplyText}
        </pre>
      </Disclosure>
    </Disclosure>
  );
}
