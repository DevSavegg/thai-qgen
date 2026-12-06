import { drawAtlas, readAlphas, rgb, token, type FieldState, type Renderer } from "./atlas";
import { CALM_SQUARENESS, GLYPHS, LENS_PUSH, LENS_R, MAX_DPR, MAX_RINGS, QUAD, RING_W, SHIMMER_MS } from "./constants";
import { ringsAt } from "./frame";

/**
 * Vertex shader: one quad per glyph, with the calm zone, shimmer, lens and rings worked out per
 * vertex (the same formulas as glyphState in frame.ts).
 */
export const VERTEX_SHADER = [
  "attribute vec2 a_pos;",
  "attribute vec2 a_corner;",
  "attribute vec3 a_meta;",
  "uniform vec2 u_view;",
  "uniform float u_shimmer;",
  "uniform vec3 u_lens;",
  "uniform vec4 u_rings[4];",
  "uniform vec4 u_calm;",
  "uniform vec2 u_calmFade;",
  "uniform vec2 u_alpha;",
  "uniform float u_glyphs;",
  "varying vec2 v_uv;",
  "varying float v_ink;",
  "varying float v_lit;",
  "float sm(float t) { t = clamp(t, 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }",
  "void main() {",
  "  float quiet = 1.0;",
  "  if (u_calmFade.y > 0.5) {",
  "    vec2 q = abs(a_pos - u_calm.xy) / u_calm.zw;",
  `    float r = pow(pow(q.x, ${CALM_SQUARENESS.toFixed(1)}) + pow(q.y, ${CALM_SQUARENESS.toFixed(1)}) + 1e-12, ${(1 / CALM_SQUARENESS).toFixed(6)});`,
  "    quiet = sm((r - 1.0) / u_calmFade.x);",
  "  }",
  "  float alpha = u_alpha.x;",
  "  float lit = 0.0;",
  "  vec2 off = vec2(0.0);",
  "  if (u_shimmer < 1.0) {",
  "    float appear = sm(u_shimmer * 1.6 - a_meta.z * 0.6);",
  "    alpha = u_alpha.x * (appear + 0.9 * sin(3.14159265 * appear));",
  "    if (appear > 0.2 && appear < 0.7) { lit = 0.25 * sin(3.14159265 * appear); }",
  "  }",
  "  if (u_lens.z > 0.002) {",
  "    vec2 d = a_pos - u_lens.xy;",
  "    float dist = length(d);",
  `    if (dist < ${LENS_R.toFixed(1)}) {`,
  `      float f = sm(1.0 - dist / ${LENS_R.toFixed(1)}) * u_lens.z;`,
  "      lit = max(lit, f);",
  `      off = (d / max(dist, 1.0)) * ${LENS_PUSH.toFixed(1)} * f;`,
  "    }",
  "  }",
  `  for (int k = 0; k < ${MAX_RINGS}; k++) {`,
  "    vec4 ring = u_rings[k];",
  "    if (ring.w > 0.0) {",
  "      float o = abs(length(a_pos - ring.xy) - ring.z);",
  `      if (o < ${RING_W.toFixed(1)}) { float g = 1.0 - o / ${RING_W.toFixed(1)}; lit = max(lit, g * g * ring.w); }`,
  "    }",
  "  }",
  "  lit *= quiet;",
  "  alpha *= quiet;",
  "  float index = lit > 0.35 ? a_meta.y : a_meta.x;",
  "  v_uv = vec2((index + a_corner.x) / u_glyphs, a_corner.y);",
  "  v_ink = min(1.0, alpha + lit * u_alpha.x);",
  "  v_lit = lit > 0.02 ? lit * u_alpha.y : 0.0;",
  `  vec2 p = a_pos + off * quiet + (a_corner - 0.5) * ${QUAD.toFixed(1)};`,
  "  gl_Position = quiet <= 0.001 ? vec4(2.0, 2.0, 2.0, 1.0)",
  "    : vec4(p.x / u_view.x * 2.0 - 1.0, 1.0 - p.y / u_view.y * 2.0, 0.0, 1.0);",
  "}",
].join("\n");

/** Fragment shader: the ink glyph, then the accent glyph over it (src-over), premultiplied. */
export const FRAGMENT_SHADER = [
  "precision mediump float;",
  "uniform sampler2D u_atlas;",
  "uniform vec3 u_ink;",
  "uniform vec3 u_accent;",
  "varying vec2 v_uv;",
  "varying float v_ink;",
  "varying float v_lit;",
  "void main() {",
  "  float m = texture2D(u_atlas, v_uv).a;",
  "  float ink = v_ink * m;",
  "  float lit = v_lit * m;",
  "  float a = lit + ink * (1.0 - lit);",
  "  if (a <= 0.002) { discard; }",
  "  gl_FragColor = vec4(u_accent * lit + u_ink * ink * (1.0 - lit), a);",
  "}",
].join("\n");

const UNIFORMS = [
  "u_view",
  "u_shimmer",
  "u_lens",
  "u_rings[0]",
  "u_calm",
  "u_calmFade",
  "u_alpha",
  "u_glyphs",
  "u_atlas",
  "u_ink",
  "u_accent",
] as const;

/**
 * The WebGL renderer: one quad per glyph stamped from a white glyph atlas. Rejected when WebGL
 * is missing, only available through a slow software path, the shaders fail, or the largest
 * texture cannot hold the atlas.
 *
 * @param target the canvas to draw on
 * @param state the field state
 * @return the renderer, or null
 */
export function makeGl(target: HTMLCanvasElement, state: FieldState): Renderer | null {
  let gl: WebGLRenderingContext | null = null;
  try {
    gl = target.getContext("webgl", {
      alpha: true,
      premultipliedAlpha: true,
      antialias: false,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false,
      powerPreference: "low-power",
      failIfMajorPerformanceCaveat: true,
    });
  } catch {
    gl = null;
  }
  if (!gl) {
    return null;
  }
  const c = gl;

  /**
   * @param type VERTEX_SHADER or FRAGMENT_SHADER
   * @param source its GLSL
   * @return the compiled shader
   * @throws Error when it does not compile
   */
  function compile(type: number, source: string): WebGLShader {
    const shader = c.createShader(type);
    if (!shader) {
      throw new Error("no shader");
    }
    c.shaderSource(shader, source);
    c.compileShader(shader);
    if (!c.getShaderParameter(shader, c.COMPILE_STATUS) && !c.isContextLost()) {
      throw new Error(c.getShaderInfoLog(shader) || "shader did not compile");
    }
    return shader;
  }

  let program: WebGLProgram;
  let buffer: WebGLBuffer;
  let texture: WebGLTexture;
  const u: Partial<Record<(typeof UNIFORMS)[number], WebGLUniformLocation | null>> = {};
  const attrs = { a_pos: -1, a_corner: -1, a_meta: -1 };
  let count = 0;
  let cellPx = 0;
  let ink: [number, number, number] = [0.12, 0.11, 0.1];
  let accent: [number, number, number] = [0.7, 0.33, 0.18];
  try {
    const made = c.createProgram();
    const madeBuffer = c.createBuffer();
    const madeTexture = c.createTexture();
    if (!made || !madeBuffer || !madeTexture) {
      throw new Error("no program");
    }
    program = made;
    c.attachShader(program, compile(c.VERTEX_SHADER, VERTEX_SHADER));
    c.attachShader(program, compile(c.FRAGMENT_SHADER, FRAGMENT_SHADER));
    c.linkProgram(program);
    if (!c.getProgramParameter(program, c.LINK_STATUS)) {
      throw new Error(c.getProgramInfoLog(program) || "no link");
    }
    c.useProgram(program);
    for (const name of UNIFORMS) {
      u[name] = c.getUniformLocation(program, name);
    }
    attrs.a_pos = c.getAttribLocation(program, "a_pos");
    attrs.a_corner = c.getAttribLocation(program, "a_corner");
    attrs.a_meta = c.getAttribLocation(program, "a_meta");
    buffer = madeBuffer;
    texture = madeTexture;
  } catch (error) {
    console.warn("glyph field: WebGL set-up failed, using Canvas 2D", error);
    return null;
  }
  const maxTexture = (c.getParameter(c.MAX_TEXTURE_SIZE) as number) || 0;
  if (maxTexture < GLYPHS.length * Math.ceil(QUAD * MAX_DPR)) {
    return null;
  }

  const renderer: Renderer = {
    kind: "webgl",
    grid() {
      const grid = state.grid;
      if (!grid) {
        return;
      }
      count = grid.gx.length;
      const corners = [0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1];
      const data = new Float32Array(count * 6 * 7);
      let o = 0;
      for (let i = 0; i < count; i += 1) {
        for (let k = 0; k < 6; k += 1) {
          data[o] = grid.gx[i];
          data[o + 1] = grid.gy[i];
          data[o + 2] = corners[k * 2];
          data[o + 3] = corners[k * 2 + 1];
          data[o + 4] = grid.glyph[i];
          data[o + 5] = grid.alt[i];
          data[o + 6] = grid.phase[i];
          o += 7;
        }
      }
      c.bindBuffer(c.ARRAY_BUFFER, buffer);
      c.bufferData(c.ARRAY_BUFFER, data, c.STATIC_DRAW);
      const stride = 7 * 4;
      c.enableVertexAttribArray(attrs.a_pos);
      c.vertexAttribPointer(attrs.a_pos, 2, c.FLOAT, false, stride, 0);
      c.enableVertexAttribArray(attrs.a_corner);
      c.vertexAttribPointer(attrs.a_corner, 2, c.FLOAT, false, stride, 8);
      c.enableVertexAttribArray(attrs.a_meta);
      c.vertexAttribPointer(attrs.a_meta, 3, c.FLOAT, false, stride, 16);
      const nextCell = Math.ceil(QUAD * state.dpr);
      if (nextCell !== cellPx) {
        cellPx = nextCell;
        renderer.recolour();
      }
    },
    recolour() {
      if (!cellPx) {
        cellPx = Math.ceil(QUAD * state.dpr);
      }
      const atlas = drawAtlas(cellPx, ["#fff"]);
      c.bindTexture(c.TEXTURE_2D, texture);
      c.pixelStorei(c.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      c.texImage2D(c.TEXTURE_2D, 0, c.RGBA, c.RGBA, c.UNSIGNED_BYTE, atlas);
      c.texParameteri(c.TEXTURE_2D, c.TEXTURE_MIN_FILTER, c.LINEAR);
      c.texParameteri(c.TEXTURE_2D, c.TEXTURE_MAG_FILTER, c.LINEAR);
      c.texParameteri(c.TEXTURE_2D, c.TEXTURE_WRAP_S, c.CLAMP_TO_EDGE);
      c.texParameteri(c.TEXTURE_2D, c.TEXTURE_WRAP_T, c.CLAMP_TO_EDGE);
      ink = rgb(token("--ink", "#1F1D1A"));
      accent = rgb(token("--accent", "#B4532F"));
      readAlphas(state);
    },
    draw(now, still) {
      if (c.isContextLost()) {
        return;
      }
      const { calmBox, lens } = state;
      c.viewport(0, 0, state.canvas.width, state.canvas.height);
      c.clearColor(0, 0, 0, 0);
      c.clear(c.COLOR_BUFFER_BIT);
      c.enable(c.BLEND);
      c.blendFunc(c.ONE, c.ONE_MINUS_SRC_ALPHA);
      c.uniform2f(u.u_view ?? null, state.w, state.h);
      c.uniform1f(u.u_shimmer ?? null, still ? 1 : Math.min(1, (now - state.shimmerStart) / SHIMMER_MS));
      c.uniform3f(u.u_lens ?? null, lens.x, lens.y, still ? 0 : lens.strength);
      const ringData = new Float32Array(MAX_RINGS * 4);
      ringsAt(state.rings, now, still).forEach((ring, k) => {
        ringData.set([ring.x, ring.y, ring.r, Math.max(ring.fade, 1e-6)], k * 4);
      });
      c.uniform4fv(u["u_rings[0]"] ?? null, ringData);
      c.uniform4f(u.u_calm ?? null, calmBox.cx, calmBox.cy, calmBox.a, calmBox.b);
      c.uniform2f(u.u_calmFade ?? null, calmBox.fade, calmBox.on ? 1 : 0);
      c.uniform2f(u.u_alpha ?? null, state.baseAlpha, state.litAlpha);
      c.uniform1f(u.u_glyphs ?? null, GLYPHS.length);
      c.uniform3fv(u.u_ink ?? null, ink);
      c.uniform3fv(u.u_accent ?? null, accent);
      c.activeTexture(c.TEXTURE0);
      c.bindTexture(c.TEXTURE_2D, texture);
      c.uniform1i(u.u_atlas ?? null, 0);
      c.drawArrays(c.TRIANGLES, 0, count * 6);
      state.needsFull = false;
    },
    context() {
      return c;
    },
  };
  return renderer;
}
