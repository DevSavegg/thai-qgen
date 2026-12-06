import type { ReactNode } from "react";

/**
 * A link that leaves the single-page app: a server download, the raw JSON, another site. It is
 * a plain <a>, so the router does not catch it.
 *
 * @param props.href the address
 * @param props.children the words
 * @param props.download true (or a file name) for a download
 * @param props.className extra classes
 * @param props.newTab true to open another site in a new tab
 * @return the link
 */
export function ExternalLink({
  href,
  children,
  download,
  className,
  newTab = false,
}: {
  href: string;
  children: ReactNode;
  download?: boolean | string;
  className?: string;
  newTab?: boolean;
}) {
  return (
    <a
      href={href}
      className={className}
      download={download === true ? "" : download || undefined}
      target={newTab ? "_blank" : undefined}
      rel={newTab ? "noopener noreferrer" : undefined}
      data-discover="false"
    >
      {children}
    </a>
  );
}
