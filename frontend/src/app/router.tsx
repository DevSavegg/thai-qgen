import { createBrowserRouter, type RouteObject } from "react-router";
import { inspectorRoutes } from "../features/inspector/routes";
import { libraryRoutes } from "../features/library/routes";
import { practiceRoutes } from "../features/practice/routes";
import { setsRoutes } from "../features/sets/routes";
import { AppShell } from "../shell/AppShell";
import { AuthShell } from "../shell/AuthShell";
import { PublicShell } from "../shell/PublicShell";
import { RouteError } from "./ErrorBoundary";
import { lazyPage } from "./lazyPage";
import { RequireOwner } from "./RequireOwner";
import { RequireSession } from "./RequireSession";

/**
 * Every route. The sign-in pages use the bare auth shell; signed-in pages use
 * the app shell behind RequireSession; practice pages use the public shell. Feature folders
 * add their pages through their own routes.tsx, so they never edit this file.
 */
export const routes: RouteObject[] = [
  {
    errorElement: <RouteError />,
    children: [
      {
        element: <AuthShell />,
        children: [
          { path: "login", lazy: lazyPage(() => import("../pages/auth/LoginPage"), "LoginPage") },
          { path: "setup", lazy: lazyPage(() => import("../pages/auth/SetupPage"), "SetupPage") },
          { path: "signup", lazy: lazyPage(() => import("../pages/auth/SignupPage"), "SignupPage") },
          { path: "reset", lazy: lazyPage(() => import("../pages/auth/ResetPage"), "ResetPage") },
        ],
      },
      {
        element: <PublicShell />,
        children: practiceRoutes,
      },
      {
        element: (
          <RequireSession>
            <AppShell />
          </RequireSession>
        ),
        children: [
          ...libraryRoutes,
          ...inspectorRoutes,
          ...setsRoutes,
          { path: "account", lazy: lazyPage(() => import("../pages/AccountPage"), "AccountPage") },
          {
            path: "admin",
            element: <RequireOwner />,
            children: [{ index: true, lazy: lazyPage(() => import("../pages/AdminPage"), "AdminPage") }],
          },
          { path: "*", lazy: lazyPage(() => import("../pages/NotFoundPage"), "NotFoundPage") },
        ],
      },
    ],
  },
];

/** @return the browser router over every route */
export function createAppRouter() {
  return createBrowserRouter(routes);
}
