let hidden = false;

Object.defineProperty(document, "hidden", { configurable: true, get: () => hidden });
Object.defineProperty(document, "visibilityState", { configurable: true, get: () => (hidden ? "hidden" : "visible") });

/**
 * Shows or hides the tab for code that reads document.hidden, and fires visibilitychange.
 *
 * @param value true to hide the tab
 */
export function setHidden(value: boolean): void {
  hidden = value;
  document.dispatchEvent(new Event("visibilitychange"));
}
