import { useEffect, useRef } from "react";
import { useCalmElement } from "./CalmBlock";
import { startGlyphField, type GlyphField } from "./field";
import { storedMotion, useMotion } from "./MotionProvider";

/**
 * @param search the page's query string
 * @return "2d" when the debug query ?glyph=2d forces the Canvas 2D renderer
 */
export function forcedRenderer(search: string): "2d" | null {
  return new URLSearchParams(search).get("glyph") === "2d" ? "2d" : null;
}

/**
 * The glyph field behind every page: one fixed, full-viewport canvas (aria-hidden, no pointer
 * events, z 0), mounted once above the router. It starts the field in an effect and stops it
 * on unmount; the Motion switch and the calm block feed it.
 *
 * @return the host of the canvas
 */
export function GlyphBackground() {
  const host = useRef<HTMLDivElement>(null);
  const field = useRef<GlyphField | null>(null);
  const { chosen, setRenderer } = useMotion();
  const calm = useCalmElement();

  useEffect(() => {
    const node = host.current;
    if (!node) {
      return undefined;
    }
    const started = startGlyphField(node, {
      chosen: storedMotion(),
      force: forcedRenderer(window.location.search),
      onStart: setRenderer,
    });
    field.current = started;
    return () => {
      started.destroy();
      field.current = null;
      setRenderer(null);
    };
  }, [setRenderer]);

  useEffect(() => {
    field.current?.setChosen(chosen);
  }, [chosen]);

  useEffect(() => {
    field.current?.setCalm(calm);
  }, [calm]);

  return <div ref={host} className="glyph-host" aria-hidden="true" />;
}
