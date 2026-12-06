import type { RouteObject } from "react-router";
import { lazyPage } from "../../app/lazyPage";

/**
 * Routes of the question set page and its two edit pages, inside the signed-in app shell.
 * Each page is a separate chunk, loaded on first visit.
 */
export const setsRoutes: RouteObject[] = [
  { path: "jobs/:jobId", lazy: lazyPage(() => import("./SetPage"), "SetPage") },
  {
    path: "jobs/:jobId/items/:itemId/edit",
    lazy: lazyPage(() => import("./edit/EditItemPage"), "EditItemPage"),
  },
  {
    path: "jobs/:jobId/scenarios/:scenarioId/edit",
    lazy: lazyPage(() => import("./edit/EditScenarioPage"), "EditScenarioPage"),
  },
];
