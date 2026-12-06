import type { ReactElement } from "react";

/**
 * The app's own stroke icons (24-unit grid, drawn with currentColor). Path data is fixed; no
 * icon font or third-party set is used.
 */
const PATHS = {
  plus: <path d="M12 5v14M5 12h14" />,
  check: <path d="M5 12.5l4.2 4.2L19 7" />,
  alert: (
    <>
      <path d="M12 8v5" />
      <path d="M12 16.5v.5" />
      <circle cx="12" cy="12" r="9" />
    </>
  ),
  cross: <path d="M7 7l10 10M17 7L7 17" />,
  chevron: <path d="M9 6l6 6-6 6" />,
  down: <path d="M6 9l6 6 6-6" />,
  menu: <path d="M4 7h16M4 12h16M4 17h16" />,
  close: <path d="M6 6l12 12M18 6L6 18" />,
  upload: (
    <>
      <path d="M12 16V5" />
      <path d="M7.5 9.5L12 5l4.5 4.5" />
      <path d="M5 19h14" />
    </>
  ),
  download: (
    <>
      <path d="M12 5v11" />
      <path d="M7.5 11.5L12 16l4.5-4.5" />
      <path d="M5 19h14" />
    </>
  ),
  book: (
    <>
      <path d="M5 5.5A2.5 2.5 0 017.5 3H19v15H7.5A2.5 2.5 0 005 20.5z" />
      <path d="M5 20.5A2.5 2.5 0 017.5 18H19v3H7.5" />
    </>
  ),
  stack: (
    <>
      <rect x="4" y="4" width="16" height="6" rx="1.5" />
      <rect x="4" y="14" width="16" height="6" rx="1.5" />
    </>
  ),
  compass: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M15.5 8.5l-2 5-5 2 2-5z" />
    </>
  ),
  edit: (
    <>
      <path d="M4 20h4L19 9l-4-4L4 16z" />
      <path d="M13.5 6.5l4 4" />
    </>
  ),
  refresh: (
    <>
      <path d="M19 12a7 7 0 11-2.05-4.95" />
      <path d="M19 4v4h-4" />
    </>
  ),
  trash: (
    <>
      <path d="M5 7h14" />
      <path d="M10 4h4" />
      <path d="M7 7l1 13h8l1-13" />
    </>
  ),
  undo: (
    <>
      <path d="M9 7L5 11l4 4" />
      <path d="M5 11h9a5 5 0 010 10h-2" />
    </>
  ),
  file: (
    <>
      <path d="M7 3h7l5 5v13H7z" />
      <path d="M14 3v5h5" />
    </>
  ),
  sun: (
    <>
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
    </>
  ),
  moon: <path d="M20 14.5A8 8 0 019.5 4 7 7 0 1020 14.5z" />,
  auto: (
    <>
      <circle cx="12" cy="12" r="8" />
      <path d="M12 4a8 8 0 000 16z" fill="currentColor" />
    </>
  ),
  arrow: <path d="M5 12h14M13 6l6 6-6 6" />,
  back: <path d="M19 12H5M11 6l-6 6 6 6" />,
  clock: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 7v5l3 2" />
    </>
  ),
  user: (
    <>
      <circle cx="12" cy="8.5" r="3.6" />
      <path d="M5 20a7 7 0 0114 0" />
    </>
  ),
  lock: (
    <>
      <rect x="5" y="10.5" width="14" height="9.5" rx="2" />
      <path d="M8.5 10.5V8a3.5 3.5 0 017 0v2.5" />
    </>
  ),
  copy: (
    <>
      <rect x="9" y="9" width="11" height="11" rx="2" />
      <path d="M5 15V6a2 2 0 012-2h8" />
    </>
  ),
  people: (
    <>
      <circle cx="9" cy="9" r="3.2" />
      <path d="M3.5 19a5.5 5.5 0 0111 0" />
      <path d="M15 6.2a3.2 3.2 0 010 5.6" />
      <path d="M17 13.7a5.5 5.5 0 013.5 5.3" />
    </>
  ),
} satisfies Record<string, ReactElement>;

/** Every icon name. */
export type IconName = keyof typeof PATHS;

/** All icon names, for tests and pickers. */
export const ICON_NAMES = Object.keys(PATHS) as IconName[];

/**
 * @param props.name which icon
 * @param props.label the accessible name when the icon stands alone; omit when words sit next
 *        to it (the icon is then hidden from assistive technology)
 * @param props.className extra classes
 * @return an 18 px stroke icon
 */
export function Icon({ name, label, className }: { name: IconName; label?: string; className?: string }) {
  const classes = `icon icon-${name}${className ? ` ${className}` : ""}`;
  if (label) {
    return (
      <svg className={classes} viewBox="0 0 24 24" role="img" aria-label={label}>
        {PATHS[name]}
      </svg>
    );
  }
  return (
    <svg className={classes} viewBox="0 0 24 24" aria-hidden="true" focusable="false">
      {PATHS[name]}
    </svg>
  );
}
