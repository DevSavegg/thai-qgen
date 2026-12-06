import { useQuery } from "@tanstack/react-query";
import { Outlet } from "react-router";
import { sessionQuery } from "../api/queries";
import { ForbiddenPage } from "../pages/ForbiddenPage";

/**
 * Lets the owner through to the child routes; a tester sees "Owner only" instead (inside
 * RequireSession, so the session is already loaded).
 *
 * @return the child routes or the owner-only page
 */
export function RequireOwner() {
  const { data } = useQuery(sessionQuery());
  if (!data?.user?.is_owner) {
    return <ForbiddenPage />;
  }
  return <Outlet />;
}
