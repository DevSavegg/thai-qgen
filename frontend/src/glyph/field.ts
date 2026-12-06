import { newFieldState, type FieldState, type Renderer } from "./atlas";
import { make2d } from "./canvas2d";
import { calmBox, fillCalm, NO_CALM } from "./calm";
import { FONT_PX, FONT_WAIT_MS, FRAME_MS, MAX_DPR, MAX_RINGS, QUIET_TARGETS, RESIZE_MS, RING_MS, SHIMMER_MS } from "./constants";
import { easeLens, isBusy, ringReach } from "./frame";
import { layoutGrid } from "./layout";
import { makeGl } from "./webgl";

/** What qgenGlyphField.stats() reports, for checking the frame budget in the console. */
export interface GlyphStats {
  renderer: "webgl" | "2d" | "none";
  fallbacks: number;
  dpr: number;
  glyphs: number;
  spacing: number;
  motion: boolean;
  frames: number;
  partialFrames: number;
  meanMs: number;
  maxMs: number;
  p95Ms: number;
  running: boolean;
}

/** How the field starts. */
export interface GlyphFieldOptions {
  /** The Motion switch as the person left it (absent choice means on). */
  chosen: boolean;
  /** "2d" forces the Canvas 2D renderer (the ?glyph=2d debug query). */
  force?: "2d" | null;
  /** Called once the field has started, with the renderer it uses. */
  onStart?: (renderer: GlyphStats["renderer"]) => void;
}

/** A running glyph field. */
export interface GlyphField {
  /** The Motion switch changed: motion on (with the opening shimmer) or one still frame. */
  setChosen(chosen: boolean): void;
  /** The calm block changed (route change): measure the new calm zone, or none. */
  setCalm(element: Element | null): void;
  /** Stops drawing and removes every listener and the canvas. */
  destroy(): void;
  stats(): GlyphStats;
  canvas(): HTMLCanvasElement;
}

/** The debug handle on window: qgenGlyphField.stats() and qgenGlyphField.canvas(). */
declare global {
  interface Window {
    qgenGlyphField?: { stats: () => GlyphStats; canvas: () => HTMLCanvasElement };
  }
}

/**
 * Starts the glyph field in a host element: makes the canvas, waits briefly for the glyph font,
 * picks WebGL (else Canvas 2D, else nothing), lays the grid out and runs the frame loop. Motion
 * runs only while the switch is on and the system does not ask for reduced motion; otherwise
 * the field is one still frame. Drawing pauses while the tab is hidden and nothing is drawn
 * while nothing moves.
 *
 * @param host the element that holds the canvas (the field adds and replaces its canvas there)
 * @param options the starting choice and callbacks
 * @return the field's controller
 */
export function startGlyphField(host: HTMLElement, options: GlyphFieldOptions): GlyphField {
  let canvas = document.createElement("canvas");
  canvas.className = "glyph-field";
  canvas.setAttribute("aria-hidden", "true");
  canvas.setAttribute("data-glyph-field", "");
  host.appendChild(canvas);

  const state: FieldState = newFieldState(canvas);
  const reducedQuery = typeof window.matchMedia === "function" ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
  const darkQuery = typeof window.matchMedia === "function" ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  let renderer: Renderer | null = null;
  let chosen = options.chosen;
  let motion = false;
  let frame = 0;
  let lastDraw = 0;
  let calmTarget: Element | null = null;
  let calmObserver: ResizeObserver | null = null;
  let calmFrame = 0;
  let resizeTimer = 0;
  let destroyed = false;
  let started = false;
  const cleanups: Array<() => void> = [];

  /** @return true when the system asks for reduced motion */
  const reduced = () => Boolean(reducedQuery?.matches);

  /**
   * @param target an event target
   * @param type the event name
   * @param listener the handler
   * @param opts listener options
   */
  function listen(
    target: EventTarget,
    type: string,
    listener: EventListenerOrEventListenerObject,
    opts?: AddEventListenerOptions,
  ): void {
    target.addEventListener(type, listener, opts);
    cleanups.push(() => target.removeEventListener(type, listener, opts));
  }

  /** Sizes the canvas to the viewport and lays the glyph grid out again (new random glyphs). */
  function layout(): void {
    if (!renderer) {
      return;
    }
    const box = canvas.getBoundingClientRect();
    state.w = Math.max(1, Math.round(box.width));
    state.h = Math.max(1, Math.round(box.height));
    state.dpr = Math.min(MAX_DPR, window.devicePixelRatio || 1);
    canvas.width = Math.round(state.w * state.dpr);
    canvas.height = Math.round(state.h * state.dpr);
    state.grid = layoutGrid(state.w, state.h);
    measureCalm();
    renderer.grid();
  }

  /** Measures the calm zone around the registered calm block (or clears it). */
  function measureCalm(): void {
    const grid = state.grid;
    if (!grid) {
      return;
    }
    if (!calmTarget || !calmTarget.isConnected) {
      state.calmBox = { ...NO_CALM };
    } else {
      state.calmBox = calmBox(calmTarget.getBoundingClientRect(), canvas.getBoundingClientRect());
    }
    fillCalm(grid.gx, grid.gy, grid.calm, state.calmBox);
  }

  /**
   * One animation frame, at most every FRAME_MS: eases the lens, draws, and asks for the next
   * frame only while something moves.
   *
   * @param now the frame time (ms)
   */
  function step(now: number): void {
    frame = 0;
    if (!motion || document.hidden || !renderer) {
      return;
    }
    if (now - lastDraw < FRAME_MS - 1) {
      frame = window.requestAnimationFrame(step);
      return;
    }
    lastDraw = now;
    const begun = performance.now();
    while (state.rings.length && now - state.rings[0].t0 > RING_MS) {
      state.rings.shift();
    }
    easeLens(state.lens);
    const full = state.needsFull || state.rings.length > 0 || now - state.shimmerStart < SHIMMER_MS + FRAME_MS;
    renderer.draw(now, false, full);
    state.lens.drawnX = state.lens.x;
    state.lens.drawnY = state.lens.y;
    const spent = performance.now() - begun;
    const stats = state.stats;
    stats.frames += 1;
    stats.totalMs += spent;
    stats.maxMs = Math.max(stats.maxMs, spent);
    stats.last.push(spent);
    if (stats.last.length > 120) {
      stats.last.shift();
    }
    if (isBusy(now, state.shimmerStart, state.rings, state.lens)) {
      frame = window.requestAnimationFrame(step);
    }
  }

  /** Asks for a frame if motion is on and none is pending. */
  function wake(): void {
    if (!motion || document.hidden || frame || destroyed) {
      return;
    }
    frame = window.requestAnimationFrame(step);
  }

  /** Draws one still frame (no shimmer, lens or rings). */
  function drawStill(): void {
    if (frame) {
      window.cancelAnimationFrame(frame);
      frame = 0;
    }
    renderer?.draw(performance.now(), true, true);
  }

  /** Redraws everything now, moving or still. */
  function redraw(): void {
    if (!renderer) {
      return;
    }
    if (motion) {
      renderer.draw(performance.now(), false, true);
      wake();
    } else {
      drawStill();
    }
  }

  /**
   * Turns motion on or off from the switch and the system setting.
   *
   * @param shimmer false to skip the opening shimmer (the reduced-motion setting turned off)
   */
  function applyMotion(shimmer = true): void {
    motion = chosen && !reduced();
    state.rings.length = 0;
    state.lens.strength = 0;
    state.lens.target = 0;
    if (motion) {
      if (shimmer) {
        state.shimmerStart = performance.now();
      }
      state.needsFull = true;
      wake();
    } else {
      drawStill();
    }
  }

  /** Puts a fresh canvas where the WebGL one was and carries on in Canvas 2D. */
  function fallBackTo2d(): void {
    const fresh = canvas.cloneNode(false) as HTMLCanvasElement;
    canvas.replaceWith(fresh);
    canvas = fresh;
    state.canvas = fresh;
    renderer = make2d(canvas, state);
    state.stats.fallbacks += 1;
    if (!renderer) {
      return;
    }
    if (frame) {
      window.cancelAnimationFrame(frame);
      frame = 0;
    }
    layout();
    redraw();
  }

  /**
   * @param target the canvas
   * @return the best renderer it supports, watching a WebGL one for a lost context
   */
  function chooseRenderer(target: HTMLCanvasElement): Renderer | null {
    if (options.force !== "2d") {
      const gl = makeGl(target, state);
      if (gl) {
        target.addEventListener(
          "webglcontextlost",
          () => {
            console.warn("glyph field: WebGL context lost, using Canvas 2D");
            fallBackTo2d();
          },
          { once: true },
        );
        return gl;
      }
    }
    // A failed WebGL attempt can leave the context type taken: draw 2D on a fresh canvas.
    let r = make2d(target, state);
    if (!r) {
      const fresh = target.cloneNode(false) as HTMLCanvasElement;
      target.replaceWith(fresh);
      canvas = fresh;
      state.canvas = fresh;
      r = make2d(fresh, state);
    }
    return r;
  }

  /**
   * @param event a pointer or mouse event
   * @return its position on the canvas and whether it is inside it
   */
  function local(event: MouseEvent): { x: number; y: number; inside: boolean } {
    const box = canvas.getBoundingClientRect();
    return {
      x: event.clientX - box.left,
      y: event.clientY - box.top,
      inside:
        event.clientX >= box.left && event.clientX < box.right && event.clientY >= box.top && event.clientY < box.bottom,
    };
  }

  /** Measures the calm zone again on the next frame and redraws. */
  function recalm(): void {
    if (calmFrame || !state.grid || destroyed) {
      return;
    }
    calmFrame = window.requestAnimationFrame(() => {
      calmFrame = 0;
      measureCalm();
      state.needsFull = true;
      if (motion) {
        wake();
      } else {
        drawStill();
      }
    });
  }

  /** The theme changed: new colours. */
  function recolour(): void {
    if (!state.grid || !renderer) {
      return;
    }
    renderer.recolour();
    state.needsFull = true;
    if (motion) {
      wake();
    } else {
      drawStill();
    }
  }

  /** Picks a renderer, lays the grid out and starts. */
  function start(): void {
    if (destroyed || started) {
      return;
    }
    started = true;
    renderer = chooseRenderer(canvas);
    if (renderer) {
      layout();
      applyMotion();
      wireInput();
    }
    options.onStart?.(renderer ? renderer.kind : "none");
  }

  /** Listens to the pointer, clicks, resizes, scrolling, visibility and theme changes. */
  function wireInput(): void {
    listen(
      window,
      "pointermove",
      (event) => {
        const e = event as PointerEvent;
        if (!motion || e.pointerType === "touch") {
          return;
        }
        const p = local(e);
        const lens = state.lens;
        lens.tx = p.x;
        lens.ty = p.y;
        if (lens.strength === 0 && lens.target === 0) {
          lens.x = p.x;
          lens.y = p.y;
        }
        lens.target = p.inside ? 1 : 0;
        wake();
      },
      { passive: true },
    );
    const lensOff = () => {
      state.lens.target = 0;
      wake();
    };
    listen(document, "pointerleave", lensOff);
    listen(window, "blur", lensOff);
    listen(document, "click", (event) => {
      if (!motion) {
        return;
      }
      const target = event.target as Element | null;
      if (target && calmTarget?.contains(target)) {
        return;
      }
      if (target?.closest?.(QUIET_TARGETS)) {
        return;
      }
      const p = local(event as MouseEvent);
      if (!p.inside) {
        return;
      }
      state.rings.push({ x: p.x, y: p.y, t0: performance.now(), max: ringReach(p.x, p.y, state.w, state.h) });
      while (state.rings.length > MAX_RINGS) {
        state.rings.shift();
      }
      wake();
    });
    listen(window, "resize", () => {
      window.clearTimeout(resizeTimer);
      resizeTimer = window.setTimeout(() => {
        layout();
        redraw();
      }, RESIZE_MS);
    });
    listen(window, "scroll", recalm, { passive: true });
    listen(document, "visibilitychange", () => {
      if (document.hidden) {
        if (frame) {
          window.cancelAnimationFrame(frame);
          frame = 0;
        }
        return;
      }
      state.rings.length = 0;
      state.lens.target = 0;
      redraw();
    });
    listen(document, "qgen:theme", recolour);
    if (darkQuery) {
      listen(darkQuery, "change", recolour);
    }
    if (reducedQuery) {
      listen(reducedQuery, "change", () => applyMotion(false));
    }
  }

  const controller: GlyphField = {
    setChosen(next) {
      chosen = next;
      if (started && renderer) {
        applyMotion();
      }
    },
    setCalm(element) {
      if (element === calmTarget) {
        return;
      }
      calmObserver?.disconnect();
      calmObserver = null;
      calmTarget = element;
      if (element && typeof ResizeObserver === "function") {
        calmObserver = new ResizeObserver(recalm);
        calmObserver.observe(element);
      }
      recalm();
    },
    destroy() {
      destroyed = true;
      if (frame) {
        window.cancelAnimationFrame(frame);
      }
      if (calmFrame) {
        window.cancelAnimationFrame(calmFrame);
      }
      window.clearTimeout(resizeTimer);
      calmObserver?.disconnect();
      cleanups.splice(0).forEach((undo) => undo());
      canvas.remove();
      if (window.qgenGlyphField?.canvas() === canvas) {
        delete window.qgenGlyphField;
      }
    },
    stats() {
      const stats = state.stats;
      const sorted = stats.last.slice().sort((p, q) => p - q);
      return {
        renderer: renderer ? renderer.kind : "none",
        fallbacks: stats.fallbacks,
        dpr: state.dpr,
        glyphs: state.grid ? state.grid.gx.length : 0,
        spacing: Math.round((state.grid?.spacing ?? 0) * 10) / 10,
        motion,
        frames: stats.frames,
        partialFrames: stats.partial,
        meanMs: stats.frames ? Math.round((stats.totalMs / stats.frames) * 1000) / 1000 : 0,
        maxMs: Math.round(stats.maxMs * 1000) / 1000,
        p95Ms: sorted.length ? Math.round(sorted[Math.floor(sorted.length * 0.95)] * 1000) / 1000 : 0,
        running: Boolean(frame),
      };
    },
    canvas() {
      return canvas;
    },
  };

  window.qgenGlyphField = { stats: controller.stats, canvas: controller.canvas };

  // Wait for the glyph font (briefly), so the atlas is not drawn in a fallback face.
  const fontReady =
    document.fonts && typeof document.fonts.load === "function"
      ? document.fonts.load(`${FONT_PX}px "IBM Plex Sans Thai"`, "กขA").catch(() => null)
      : Promise.resolve(null);
  void Promise.race([fontReady, new Promise((resolve) => window.setTimeout(resolve, FONT_WAIT_MS))]).then(start);

  return controller;
}
