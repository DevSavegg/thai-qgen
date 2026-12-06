import type { ReactNode } from "react";
import { Icon } from "./Icon";

/** What a notice reports: a refusal, a success, or plain information. */
export type NoticeKind = "error" | "ok" | "info";

/**
 * @param props.kind error (announced at once, role alert), ok or info
 * @param props.children the message
 * @param props.className extra classes
 * @return a message box with a leading icon
 */
export function Notice({ kind, children, className }: { kind: NoticeKind; children: ReactNode; className?: string }) {
  return (
    <div className={`notice ${kind}${className ? ` ${className}` : ""}`} role={kind === "error" ? "alert" : undefined}>
      <Icon name={kind === "ok" ? "check" : "alert"} />
      <div className="notice-body">{children}</div>
    </div>
  );
}
