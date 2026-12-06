/**
 * localStorage that never throws: private windows and blocked storage simply do not keep the
 * choice, and the page keeps working.
 */

/**
 * @param key the storage key
 * @return the stored value, or null when there is none or storage is unavailable
 */
export function readStored(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

/**
 * @param key the storage key
 * @param value the value to keep
 */
export function writeStored(key: string, value: string): void {
  try {
    window.localStorage.setItem(key, value);
  } catch {
    /* not kept */
  }
}
