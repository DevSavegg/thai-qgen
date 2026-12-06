/**
 * A matchMedia stand-in for jsdom (which has none): every query starts false, and tests flip
 * one with setMedia, which also fires its change listeners.
 */

type Listener = (event: MediaQueryListEvent) => void;

const state = new Map<string, boolean>();
const listeners = new Map<string, Set<Listener>>();

/**
 * @param query a media query, e.g. "(prefers-reduced-motion: reduce)"
 * @param matches whether it matches from now on
 */
export function setMedia(query: string, matches: boolean): void {
  state.set(query, matches);
  for (const listener of listeners.get(query) ?? []) {
    listener({ matches, media: query } as MediaQueryListEvent);
  }
}

/** Forgets every flipped query and listener. */
export function resetMedia(): void {
  state.clear();
  listeners.clear();
}

/**
 * @param query a media query
 * @return a MediaQueryList whose `matches` follows setMedia
 */
export function matchMedia(query: string): MediaQueryList {
  const own = listeners.get(query) ?? new Set<Listener>();
  listeners.set(query, own);
  return {
    media: query,
    get matches() {
      return state.get(query) ?? false;
    },
    onchange: null,
    addEventListener: (_type: string, listener: Listener) => own.add(listener),
    removeEventListener: (_type: string, listener: Listener) => own.delete(listener),
    addListener: (listener: Listener) => own.add(listener),
    removeListener: (listener: Listener) => own.delete(listener),
    dispatchEvent: () => true,
  } as unknown as MediaQueryList;
}
