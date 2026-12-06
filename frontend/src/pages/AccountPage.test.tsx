import { screen, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import { testerAccount } from "../test/fixtures/admin";
import { sessionFor, tester } from "../test/fixtures/session";
import { problem, sessionIs, unauthorized } from "../test/msw/handlers";
import { server } from "../test/msw/server";
import { renderApp } from "../test/render";

describe("Account", () => {
  it("shows the owner's facts", async () => {
    renderApp("/account");
    expect(await screen.findByRole("heading", { level: 1, name: "Account" })).toBeInTheDocument();
    expect(await screen.findByText("Owner: runs this app and invites testers")).toBeInTheDocument();
    expect(screen.getByText("2 browsers")).toBeInTheDocument();
    expect(screen.getByText("1 Nov 2026")).toBeInTheDocument();
    expect(screen.queryByText(/Other testers can't see/)).not.toBeInTheDocument();
    await waitFor(() => expect(document.title).toBe("Account · Thai-QGen"));
  });

  it("shows a tester the privacy note", async () => {
    server.use(sessionIs(sessionFor(tester)), http.get("*/api/account", () => HttpResponse.json(testerAccount)));
    renderApp("/account");
    expect(await screen.findByText("Tester")).toBeInTheDocument();
    expect(screen.getByText(/Other testers can't see your lessons or sets\./)).toBeInTheDocument();
  });

  it("changes the password and says so", async () => {
    const { user } = renderApp("/account");
    await user.type(await screen.findByLabelText("Current password"), "old password 1");
    await user.type(screen.getByLabelText("New password"), "new password 12");
    await user.type(screen.getByLabelText("New password again"), "new password 12");
    await user.click(screen.getByRole("button", { name: "Change password" }));
    expect(await screen.findByText("Password changed. Every other browser was signed out.")).toBeInTheDocument();
    expect(screen.getByLabelText("Current password")).toHaveValue("");
  });

  it("puts the server's refusal under the field it names", async () => {
    server.use(
      http.put("*/api/account/password", () =>
        problem(400, "invalid_request", "That is not your current password.", "current"),
      ),
    );
    const { user } = renderApp("/account");
    const current = await screen.findByLabelText("Current password");
    await user.type(current, "wrong password");
    await user.type(screen.getByLabelText("New password"), "new password 12");
    await user.type(screen.getByLabelText("New password again"), "new password 12");
    await user.click(screen.getByRole("button", { name: "Change password" }));
    const message = await screen.findByText("That is not your current password.");
    expect(current.getAttribute("aria-describedby")).toContain(message.id);
  });

  it("shows a refusal without a field above the form", async () => {
    server.use(
      http.put("*/api/account/password", () => problem(429, "rate_limited", "Too many tries. Wait a minute.")),
    );
    const { user } = renderApp("/account");
    await user.type(await screen.findByLabelText("Current password"), "old password 1");
    await user.type(screen.getByLabelText("New password"), "new password 12");
    await user.type(screen.getByLabelText("New password again"), "new password 12");
    await user.click(screen.getByRole("button", { name: "Change password" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Too many tries. Wait a minute.");
  });

  it("goes to sign in when the session has ended (401)", async () => {
    server.use(http.get("*/api/account", () => unauthorized()));
    const { router } = renderApp("/account");
    await waitFor(() => expect(router.state.location.pathname).toBe("/login"));
    expect(router.state.location.search).toBe("?next=%2Faccount");
  });

  it("signs out", async () => {
    let state = sessionFor(tester);
    server.use(
      http.get("*/api/auth/session", () => HttpResponse.json(state)),
      http.delete("*/api/auth/session", () => {
        state = sessionFor(null);
        return new HttpResponse(null, { status: 204 });
      }),
      http.get("*/api/account", () => HttpResponse.json(testerAccount)),
    );
    const { user, router } = renderApp("/account");
    await screen.findByText("Tester");
    await user.click(screen.getByRole("button", { name: "Sign out" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/login"));
    expect(await screen.findByRole("heading", { level: 1, name: "Sign in" })).toBeInTheDocument();
  });
});
