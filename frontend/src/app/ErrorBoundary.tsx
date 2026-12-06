import { Component, type ErrorInfo, type ReactNode } from "react";
import { isRouteErrorResponse, useRouteError } from "react-router";
import { EmptyState } from "../components/EmptyState";
import { en } from "../i18n";

/**
 * @return the crash message with a Reload button
 */
function CrashMessage() {
  const t = en.common.errors;
  return (
    <div className="page crash" role="alert">
      <EmptyState
        title={t.crashTitle}
        text={t.crashText}
        actions={
          <button type="button" className="button primary" onClick={() => window.location.reload()}>
            {t.reload}
          </button>
        }
      />
    </div>
  );
}

/**
 * The route-level error element: a page that threw while rendering or loading shows the crash
 * message inside its shell's place instead of a blank screen.
 *
 * @return the crash message
 */
export function RouteError() {
  const error = useRouteError();
  if (!isRouteErrorResponse(error)) {
    console.error(error);
  }
  return <CrashMessage />;
}

/**
 * The outermost safety net, around the providers and the router: if anything above the routes
 * throws, the crash message shows instead of a blank page.
 */
export class ErrorBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  /** @return the state that shows the crash message */
  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true };
  }

  /**
   * @param error what was thrown
   * @param info the component stack
   */
  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error(error, info.componentStack);
  }

  /** @return the app, or the crash message after a crash */
  render(): ReactNode {
    return this.state.failed ? <CrashMessage /> : this.props.children;
  }
}
