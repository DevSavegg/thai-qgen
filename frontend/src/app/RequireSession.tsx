import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { Navigate, Outlet, useLocation } from "react-router";
import { sessionQuery } from "../api/queries";
import { PageLoading } from "../components/PageLoading";
import { loginUrl } from "../lib/safeNext";

/**
 * Lets signed-in browsers through. A signed-out browser goes to /login?next=<path and query>,
 * so it comes back here after signing in. The session query is public (never 401).
 *
 * @param props.children what to guard, or nothing to render the child routes
 * @return the guarded content, a loading line, or a redirect
 * @throws Error when the session could not be read at all (shown by the route error element)
 */
export function RequireSession({ children }: { children?: ReactNode }) {
  const session = useQuery(sessionQuery());
  const location = useLocation();
  if (session.isPending) {
    return <PageLoading />;
  }
  if (session.isError) {
    throw session.error;
  }
  if (!session.data.signed_in) {
    return <Navigate to={loginUrl(location.pathname + location.search)} replace />;
  }
  return <>{children ?? <Outlet />}</>;
}
