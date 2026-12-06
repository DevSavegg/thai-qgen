import { render } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { ReactNode } from "react";
import { createMemoryRouter, RouterProvider, type RouteObject } from "react-router";
import { createQueryClient, installSignedOut, Providers } from "../app/providers";
import { routes } from "../app/router";

/**
 * Renders the whole app (every provider, the real routes) at a path, on a memory router, with
 * the 401 handler installed as in main.tsx.
 *
 * @param path the starting path, e.g. "/account"
 * @param options other routes to use instead of the app's
 * @return Testing Library's result plus the router, the query client and a user-event session
 */
export function renderApp(path: string, options: { routes?: RouteObject[] } = {}) {
  const client = createQueryClient();
  client.setDefaultOptions({
    queries: { ...client.getDefaultOptions().queries, retry: false },
  });
  const router = createMemoryRouter(options.routes ?? routes, { initialEntries: [path] });
  installSignedOut(client, router);
  const user = userEvent.setup();
  const result = render(
    <Providers client={client}>
      <RouterProvider router={router} />
    </Providers>,
  );
  return { ...result, router, client, user };
}

/**
 * @param ui a component that needs the providers but no routes
 * @return Testing Library's result plus the query client and a user-event session
 */
export function renderWithProviders(ui: ReactNode) {
  const client = createQueryClient();
  client.setDefaultOptions({ queries: { retry: false } });
  const user = userEvent.setup();
  const result = render(<Providers client={client}>{ui}</Providers>);
  return { ...result, client, user };
}
