import type { RouteObject } from "react-router";
import { lazyPage } from "../../app/lazyPage";
import { RequireSession } from "../../app/RequireSession";

/**
 * Routes of the practice pages in the public shell: the public page a practice link opens
 * (no account), and the owner's preview of it (signed in). Each page is a separate chunk.
 */
export const practiceRoutes: RouteObject[] = [
  { path: "p/:token", lazy: lazyPage(() => import("./PracticePage"), "PracticePage") },
  {
    path: "jobs/:jobId/practice",
    element: <RequireSession />,
    children: [{ index: true, lazy: lazyPage(() => import("./PracticePage"), "PracticePreviewPage") }],
  },
];
