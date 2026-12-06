import { useQuery } from "@tanstack/react-query";
import { Suspense } from "react";
import { Outlet, useLocation } from "react-router";
import { sessionQuery } from "../api/queries";
import { PageLoading } from "../components/PageLoading";
import { Scrim, useDrawer } from "./Drawer";
import { placeOf } from "./place";
import { Sidebar } from "./Sidebar";
import { TopBar } from "./TopBar";
import { usePageKey, useRouteFocus } from "./useRouteFocus";

/**
 * The signed-in shell: the grid of sidebar and page column, the top bar with the
 * account menu, the drawer under 900 px, and <main id="main"> holding the page. The skip link,
 * glyph field, Motion switch and toast region are mounted once above the router.
 *
 * @return the shell around the current page
 */
export function AppShell() {
  const { data: session } = useQuery(sessionQuery());
  const location = useLocation();
  const place = placeOf(location.pathname);
  const drawer = useDrawer();
  useRouteFocus(location.pathname, location.hash);
  usePageKey(place.page);

  return (
    <div className="app">
      <TopBar
        user={session?.user ?? null}
        drawerOpen={drawer.open}
        onMenu={drawer.show}
        menuButton={drawer.menuButton}
      />
      <Sidebar
        active={place.active}
        setId={place.setId}
        open={drawer.open}
        onClose={() => drawer.hide(true)}
        onNavigate={() => drawer.hide(false)}
        sidebar={drawer.sidebar}
      />
      <Scrim open={drawer.open} onClose={() => drawer.hide(true)} />
      <main id="main" tabIndex={-1} className="main" data-page={place.page} inert={drawer.open}>
        <div className="page">
          <Suspense fallback={<PageLoading />}>
            <Outlet />
          </Suspense>
        </div>
      </main>
    </div>
  );
}
