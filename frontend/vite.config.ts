import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vitest/config";

/**
 * Vite builds the single-page app into dist/, which the FastAPI server serves next to /api.
 * In development Vite proxies /api to the server; changeOrigin stays false so the Host header
 * equals the browser's Origin and the server's same-site check passes. The proxy streams, so
 * server-sent events arrive unbuffered.
 */
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: { "/api": { target: "http://127.0.0.1:8000", changeOrigin: false } },
  },
  build: {
    outDir: "dist",
    assetsDir: "assets",
    sourcemap: true,
    target: "es2022",
    // The budget is on gzip size (300 kB for the entry chunk); Rollup's warning counts raw bytes.
    chunkSizeWarningLimit: 700,
  },
  test: {
    environment: "jsdom",
    setupFiles: "./src/test/setup.ts",
    // CSS is not processed in tests, except tokens.css, which the parity test reads raw.
    css: { include: [/tokens\.css/] },
    include: ["src/**/*.test.{ts,tsx}"],
    restoreMocks: true,
  },
});
