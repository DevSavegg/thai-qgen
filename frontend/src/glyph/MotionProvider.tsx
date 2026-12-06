import { createContext, useCallback, useContext, useMemo, useState, useSyncExternalStore, type ReactNode } from "react";
import { readStored, writeStored } from "../lib/storage";
import { STORE_KEY } from "./constants";
import type { GlyphStats } from "./field";

/** The Motion switch's state, shared by the switch and the glyph field. */
export interface MotionApi {
  /** What the person chose (absent choice means on). */
  chosen: boolean;
  /** True when the system asks for reduced motion (watched live). */
  reduced: boolean;
  /** Motion actually runs: chosen and not reduced. */
  effective: boolean;
  /** The renderer the field started with, or null before it starts. */
  renderer: GlyphStats["renderer"] | null;
  /** True once the field draws (the switch stays hidden until then, and with no renderer). */
  started: boolean;
  /** Flips the choice and keeps it; does nothing under reduced motion. */
  toggle: () => void;
  /** The field reports its start (or null when it stops). */
  setRenderer: (renderer: GlyphStats["renderer"] | null) => void;
}

const MotionContext = createContext<MotionApi | null>(null);

const REDUCED_QUERY = "(prefers-reduced-motion: reduce)";

/**
 * @param onChange called when the media query changes
 * @return a function that stops listening
 */
function subscribeReduced(onChange: () => void): () => void {
  if (typeof window.matchMedia !== "function") {
    return () => undefined;
  }
  const query = window.matchMedia(REDUCED_QUERY);
  query.addEventListener("change", onChange);
  return () => query.removeEventListener("change", onChange);
}

/** @return true when the system asks for reduced motion */
function readReduced(): boolean {
  return typeof window.matchMedia === "function" && window.matchMedia(REDUCED_QUERY).matches;
}

/** @return the stored choice: on unless "off" was kept */
export function storedMotion(): boolean {
  return readStored(STORE_KEY) !== "off";
}

/**
 * Holds the Motion choice (localStorage "qgen-motion", "on" or "off", absent means on) and the
 * live reduced-motion setting. Effective motion is the choice unless the system asks for
 * reduced motion.
 *
 * @param props.children the app
 * @return the provider
 */
export function MotionProvider({ children }: { children: ReactNode }) {
  const [chosen, setChosen] = useState(storedMotion);
  const [renderer, setRenderer] = useState<GlyphStats["renderer"] | null>(null);
  const reduced = useSyncExternalStore(subscribeReduced, readReduced, () => false);

  const toggle = useCallback(() => {
    if (readReduced()) {
      return;
    }
    setChosen((value) => {
      writeStored(STORE_KEY, value ? "off" : "on");
      return !value;
    });
  }, []);

  const api = useMemo<MotionApi>(
    () => ({
      chosen,
      reduced,
      effective: chosen && !reduced,
      renderer,
      started: renderer !== null && renderer !== "none",
      toggle,
      setRenderer,
    }),
    [chosen, reduced, renderer, toggle],
  );

  return <MotionContext.Provider value={api}>{children}</MotionContext.Provider>;
}

/**
 * @return the Motion state
 * @throws Error outside MotionProvider
 */
export function useMotion(): MotionApi {
  const value = useContext(MotionContext);
  if (!value) {
    throw new Error("useMotion needs a MotionProvider.");
  }
  return value;
}
