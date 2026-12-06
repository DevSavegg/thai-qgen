import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { RouterProvider } from "react-router/dom";
import { ErrorBoundary } from "./app/ErrorBoundary";
import { createQueryClient, installSignedOut, Providers } from "./app/providers";
import { createAppRouter } from "./app/router";
import "./styles/index.css";

const client = createQueryClient();
const router = createAppRouter();
installSignedOut(client, router);

const root = document.getElementById("root");
if (!root) {
  throw new Error("index.html has no #root element.");
}

createRoot(root).render(
  <StrictMode>
    <ErrorBoundary>
      <Providers client={client}>
        <RouterProvider router={router} />
      </Providers>
    </ErrorBoundary>
  </StrictMode>,
);
