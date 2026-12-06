import { screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import type { SessionState } from "../../api/types";
import { owner, sessionFor } from "../../test/fixtures/session";
import { problem, sessionIs } from "../../test/msw/handlers";
import { server } from "../../test/msw/server";
import { renderApp } from "../../test/render";

/**
 * A session that becomes signed in after a successful POST, as the real server's cookie does.
 *
 * @param before the state before signing in
 * @return the handlers to install
 */
function signInFlow(before: SessionState = sessionFor(null)) {
  let state = before;
  return [
    http.get("*/api/auth/session", () => HttpResponse.json(state)),
    http.post("*/api/auth/session", () => {
      state = sessionFor(owner);
      return HttpResponse.json({ user: owner }, { status: 201 });
    }),
  ];
}

describe("Sign in", () => {
  it("shows the form, the lock policy and the title", async () => {
    server.use(sessionIs(sessionFor(null)));
    renderApp("/login");
    expect(await screen.findByRole("heading", { level: 1, name: "Sign in" })).toBeInTheDocument();
    expect(screen.getByLabelText("Username")).toHaveAttribute("autocomplete", "username");
    expect(screen.getByLabelText("Password")).toHaveAttribute("type", "password");
    expect(
      await screen.findByText("After 5 wrong tries within 15 minutes, signing in pauses for 15 minutes."),
    ).toBeInTheDocument();
    expect(screen.getByText("No account? Ask the person who runs this app for an invite link.")).toBeInTheDocument();
    await waitFor(() => expect(document.title).toBe("Sign in · Thai-QGen"));
    expect(screen.queryByRole("complementary", { name: "Main" })).not.toBeInTheDocument();
  });

  it("says how setup works while no owner exists", async () => {
    server.use(sessionIs(sessionFor(null, true)));
    renderApp("/login");
    expect(await screen.findByText(/No account exists yet/)).toBeInTheDocument();
  });

  it("signs in and goes on to next", async () => {
    server.use(...signInFlow());
    const { user, router } = renderApp("/login?next=%2Faccount");
    await user.type(await screen.findByLabelText("Username"), "owner");
    await user.type(screen.getByLabelText("Password"), "correct horse battery");
    await user.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("heading", { level: 1, name: "Account" })).toBeInTheDocument();
    expect(router.state.location.pathname).toBe("/account");
  });

  it("ignores a next that leaves the site", async () => {
    server.use(...signInFlow());
    const { user, router } = renderApp("/login?next=%2F%2Fevil.example");
    await user.type(await screen.findByLabelText("Username"), "owner");
    await user.type(screen.getByLabelText("Password"), "correct horse battery");
    await user.click(screen.getByRole("button", { name: "Sign in" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/"));
  });

  it("shows the server's refusal and clears the password", async () => {
    server.use(
      sessionIs(sessionFor(null)),
      http.post("*/api/auth/session", () => problem(400, "wrong_login", "Wrong username or password.")),
    );
    const { user } = renderApp("/login");
    await user.type(await screen.findByLabelText("Username"), "owner");
    await user.type(screen.getByLabelText("Password"), "nope nope nope");
    await user.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Wrong username or password.");
    expect(screen.getByLabelText("Password")).toHaveValue("");
  });

  it("sends a signed-in browser straight on", async () => {
    const { router } = renderApp("/login?next=%2Faccount");
    expect(await screen.findByRole("heading", { level: 1, name: "Account" })).toBeInTheDocument();
    expect(router.state.location.pathname).toBe("/account");
  });
});

describe("Set up, sign up and reset links", () => {
  it("a link without a code does not work", async () => {
    server.use(sessionIs(sessionFor(null)));
    renderApp("/setup");
    expect(await screen.findByRole("heading", { level: 1, name: "This link doesn't work" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Go to sign in" })).toHaveAttribute("href", "/login");
    await waitFor(() => expect(document.title).toBe("Link not valid · Thai-QGen"));
  });

  it("an unusable code shows the invalid-link page", async () => {
    server.use(
      sessionIs(sessionFor(null)),
      http.get("*/api/auth/signup", () => problem(404, "invalid_link", "This link doesn't work.")),
    );
    renderApp("/signup?code=used");
    expect(await screen.findByRole("heading", { level: 1, name: "This link doesn't work" })).toBeInTheDocument();
  });

  it("setup shows the rules and puts a field refusal under its field", async () => {
    server.use(
      sessionIs(sessionFor(null, true)),
      http.post("*/api/auth/setup", () =>
        problem(400, "invalid_request", "Use 3 to 32 characters: letters a-z, digits, dot, dash or underscore.", "username"),
      ),
    );
    const { user } = renderApp("/setup?code=abc");
    expect(await screen.findByRole("heading", { level: 1, name: "Set up Thai-QGen" })).toBeInTheDocument();
    const name = screen.getByLabelText("Username");
    await user.type(name, "x");
    await user.type(screen.getByLabelText("Password"), "a long enough password");
    await user.type(screen.getByLabelText("Password again"), "a long enough password");
    await user.click(screen.getByRole("button", { name: "Create the owner account" }));
    const message = await screen.findByText("Use 3 to 32 characters: letters a-z, digits, dot, dash or underscore.");
    expect(name.getAttribute("aria-describedby")).toContain(message.id);
    expect(name).toHaveAttribute("aria-invalid", "true");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("sign up shows the privacy note before the form", async () => {
    server.use(sessionIs(sessionFor(null)));
    renderApp("/signup?code=invite");
    const card = await screen.findByRole("region", { name: "Create your account" });
    expect(within(card).getByText("Before you upload:")).toBeInTheDocument();
    expect(within(card).getByText(/Don't upload private or confidential material/)).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Sign in" })).toHaveAttribute("href", "/login");
  });

  it("reset names the account and signs in after the new password", async () => {
    let state = sessionFor(null);
    server.use(
      http.get("*/api/auth/session", () => HttpResponse.json(state)),
      http.post("*/api/auth/reset", () => {
        state = sessionFor(owner);
        return HttpResponse.json({ user: owner });
      }),
    );
    const { user, router } = renderApp("/reset?code=r1");
    expect(await screen.findByText("tester-b")).toBeInTheDocument();
    await user.type(screen.getByLabelText("New password"), "a long enough password");
    await user.type(screen.getByLabelText("New password again"), "a long enough password");
    await user.click(screen.getByRole("button", { name: "Set the new password" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/"));
  });
});
