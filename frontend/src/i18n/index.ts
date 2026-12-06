import { common } from "./en/common";
import { library } from "./en/library";
import { sets } from "./en/sets";

/**
 * Typed message catalogs. English is the only locale; a Thai catalog later is a new folder
 * whose objects must satisfy Catalog, so a missing key is a type error. Server sentences and
 * domain labels (from /api/meta and /api/how-it-works) are not part of the catalogs.
 */
export const en = { common, library, sets };

/** The shape every locale's catalog must have. */
export type Catalog = typeof en;

/** Locales the UI can show. */
export type Locale = "en";

const catalogs: Record<Locale, Catalog> = { en };

/** The locale in effect. */
export const locale: Locale = "en";

/**
 * @return the active catalog, e.g. `useT().common.shell.newSet`
 */
export function useT(): Catalog {
  return catalogs[locale];
}
