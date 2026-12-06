import type { RouteObject } from "react-router";
import { lazyPage } from "../../app/lazyPage";

/**
 * Routes of the per-set How it works page and the overview, inside the signed-in app shell.
 * Each page is a separate chunk, loaded on first visit.
 */
export const inspectorRoutes: RouteObject[] = [
  { path: "jobs/:jobId/inspector", lazy: lazyPage(() => import("./InspectorPage"), "InspectorPage") },
  { path: "how-it-works", lazy: lazyPage(() => import("./HowItWorksPage"), "HowItWorksPage") },
];
