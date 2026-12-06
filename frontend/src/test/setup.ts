import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterAll, afterEach, beforeAll } from "vitest";
import { setSignedOutHandler } from "../api/client";
import { matchMedia, resetMedia } from "./media";
import { server } from "./msw/server";
import { setHidden } from "./visibility";

/** An in-memory Storage: Node's own localStorage global (Node 22+) shadows jsdom's in tests. */
class MemoryStorage implements Storage {
  private items = new Map<string, string>();
  get length(): number {
    return this.items.size;
  }
  clear(): void {
    this.items.clear();
  }
  getItem(key: string): string | null {
    return this.items.get(key) ?? null;
  }
  key(index: number): string | null {
    return [...this.items.keys()][index] ?? null;
  }
  removeItem(key: string): void {
    this.items.delete(key);
  }
  setItem(key: string, value: string): void {
    this.items.set(key, String(value));
  }
}

for (const name of ["localStorage", "sessionStorage"] as const) {
  Object.defineProperty(window, name, { configurable: true, value: new MemoryStorage() });
}

// jsdom has no matchMedia, no canvas contexts and no scrolling; give it quiet stand-ins.
window.matchMedia = matchMedia;
HTMLCanvasElement.prototype.getContext = (() => null) as typeof HTMLCanvasElement.prototype.getContext;
Element.prototype.scrollIntoView = function scrollIntoView() {};

beforeAll(() => server.listen({ onUnhandledRequest: "error" }));

afterEach(() => {
  cleanup();
  server.resetHandlers();
  resetMedia();
  window.localStorage.clear();
  document.documentElement.removeAttribute("data-theme");
  setSignedOutHandler(null);
  setHidden(false);
});

afterAll(() => server.close());
