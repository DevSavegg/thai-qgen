/** The sidebar entry a page belongs to. */
export type Section = "new" | "lessons" | "sets" | "how";

/** Where a path sits in the app shell. */
export interface Place {
  /** The sidebar entry marked current, or null for none. */
  active: Section | null;
  /** The page key (data-page on <html> and <main>). */
  page: string;
  /** The question set the page is about (Recent marks it), or null. */
  setId: number | null;
}

/**
 * @param pathname a path of the app shell, e.g. "/jobs/12/inspector"
 * @return its sidebar entry, page key and question set
 */
export function placeOf(pathname: string): Place {
  const path = pathname.length > 1 ? pathname.replace(/\/+$/, "") : pathname;
  if (path === "/" || path === "/jobs/new") {
    return { active: "new", page: "home", setId: null };
  }
  if (path === "/lessons") {
    return { active: "lessons", page: "lessons", setId: null };
  }
  if (/^\/lessons\/[^/]+$/.test(path)) {
    return { active: "lessons", page: "lesson", setId: null };
  }
  if (path === "/jobs") {
    return { active: "sets", page: "sets", setId: null };
  }
  if (path === "/how-it-works") {
    return { active: "how", page: "how", setId: null };
  }
  if (path === "/account") {
    return { active: null, page: "account", setId: null };
  }
  if (path === "/admin") {
    return { active: null, page: "admin", setId: null };
  }
  const set = /^\/jobs\/(\d+)(?:\/(inspector|items\/\d+\/edit|scenarios\/\d+\/edit))?$/.exec(path);
  if (set) {
    const setId = Number(set[1]);
    if (!set[2]) {
      return { active: "sets", page: "set", setId };
    }
    if (set[2] === "inspector") {
      return { active: "how", page: "inspector", setId };
    }
    return { active: "sets", page: "edit", setId };
  }
  return { active: null, page: "not-found", setId: null };
}
