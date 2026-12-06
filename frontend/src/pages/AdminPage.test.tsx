import { screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { describe, expect, it } from "vitest";
import type { Invite, UserPatch } from "../api/types";
import { adminUsers, baseUrl } from "../test/fixtures/admin";
import { sessionFor, tester } from "../test/fixtures/session";
import { problem, sessionIs, unauthorized } from "../test/msw/handlers";
import { server } from "../test/msw/server";
import { renderApp } from "../test/render";

describe("Admin", () => {
  it("lists invites, people, waiting reset links and limits", async () => {
    renderApp("/admin");
    expect(await screen.findByRole("heading", { level: 1, name: "Admin" })).toBeInTheDocument();
    const invites = await screen.findByRole("region", { name: "Invites" });
    expect(within(invites).getByText("Second-year group")).toBeInTheDocument();
    expect(within(invites).getByText("Not used yet")).toBeInTheDocument();
    expect(within(invites).getByText("Used by tester-a")).toBeInTheDocument();
    expect(within(invites).getByText("Expired")).toBeInTheDocument();
    expect(within(invites).getByText("Revoked")).toBeInTheDocument();
    expect(within(invites).getByRole("textbox", { name: "Invite link Second-year group" })).toHaveValue(
      `${baseUrl}/signup?code=invite-code-4`,
    );
    expect(within(invites).getAllByRole("button", { name: "Revoke" })).toHaveLength(1);

    const people = screen.getByRole("region", { name: "People" });
    const rows = within(people).getAllByRole("row");
    expect(rows).toHaveLength(adminUsers.items.length + 1);
    expect(within(rows[1]).getByText("Owner")).toBeInTheDocument();
    expect(within(rows[1]).getByRole("link", { name: "Change your password" })).toHaveAttribute("href", "/account");
    expect(within(rows[2]).getByText("Active")).toBeInTheDocument();
    expect(within(rows[3]).getByText(/^Locked until/)).toBeInTheDocument();
    expect(within(rows[3]).getByRole("button", { name: "Unlock" })).toBeInTheDocument();
    expect(within(rows[4]).getByRole("button", { name: "Enable" })).toBeInTheDocument();

    const resets = screen.getByRole("region", { name: "Reset links waiting" });
    expect(within(resets).getByRole("textbox", { name: "Reset link for tester-b" })).toBeInTheDocument();
    const limits = screen.getByRole("region", { name: "Tester limits" });
    expect(within(limits).getByText("QGEN_MAX_UPLOAD_MB")).toBeInTheDocument();
    await waitFor(() => expect(document.title).toBe("Admin · Thai-QGen"));
  });

  it("is owner only", async () => {
    server.use(sessionIs(sessionFor(tester)));
    renderApp("/admin");
    expect(await screen.findByRole("heading", { level: 1, name: "Owner only" })).toBeInTheDocument();
    expect(screen.getByText("Only the owner can open this page.")).toBeInTheDocument();
  });

  it("makes an invite and shows its link to pass on", async () => {
    let sent: unknown = null;
    server.use(
      http.post("*/api/admin/invites", async ({ request }) => {
        sent = await request.json();
        return HttpResponse.json(
          {
            id: 5,
            note: "Lab group",
            status: "unused",
            created_at: "2026-11-20T10:00:00+00:00",
            expires_at: "2026-11-23T10:00:00+00:00",
            used_at: null,
            used_by: null,
            revoked_at: null,
            link: `${baseUrl}/signup?code=new-invite`,
          } satisfies Invite,
          { status: 201 },
        );
      }),
    );
    const { user } = renderApp("/admin");
    await user.type(await screen.findByLabelText(/Who it's for/), "Lab group");
    const days = screen.getByLabelText("Works for (days)");
    await user.clear(days);
    await user.type(days, "3");
    await user.click(screen.getByRole("button", { name: "Create invite link" }));
    expect(await screen.findByText("Invite link made.")).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "The new invite link" })).toHaveValue(`${baseUrl}/signup?code=new-invite`);
    expect(sent).toEqual({ note: "Lab group", days: 3 });
  });

  it("asks before disabling a tester, then sends the change", async () => {
    let patch: UserPatch | null = null;
    server.use(
      http.patch("*/api/admin/users/:id", async ({ request }) => {
        patch = (await request.json()) as UserPatch;
        return HttpResponse.json({ ...adminUsers.items[1], status: "disabled" });
      }),
    );
    const { user } = renderApp("/admin");
    const people = await screen.findByRole("region", { name: "People" });
    const row = (await within(people).findAllByRole("row"))[2];
    await user.click(within(row).getByRole("button", { name: "Disable" }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent("Disable tester-a? They are signed out at once");
    await user.click(within(dialog).getByRole("button", { name: "Disable" }));
    await waitFor(() => expect(patch).toEqual({ disabled: true }));
  });

  it("does nothing when the confirmation is cancelled", async () => {
    let called = false;
    server.use(
      http.patch("*/api/admin/users/:id", () => {
        called = true;
        return HttpResponse.json(adminUsers.items[1]);
      }),
    );
    const { user } = renderApp("/admin");
    const people = await screen.findByRole("region", { name: "People" });
    const row = (await within(people).findAllByRole("row"))[2];
    await user.click(within(row).getByRole("button", { name: "Disable" }));
    await user.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(called).toBe(false);
  });

  it("shows a refusal from an action", async () => {
    server.use(
      http.post("*/api/admin/users/:id/password-resets", () =>
        problem(409, "conflict", "This account is disabled. Enable it first."),
      ),
    );
    const { user } = renderApp("/admin");
    const people = await screen.findByRole("region", { name: "People" });
    const row = (await within(people).findAllByRole("row"))[2];
    await user.click(within(row).getByRole("button", { name: "Reset password" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("This account is disabled. Enable it first.");
  });

  it("makes a reset link and shows it", async () => {
    const { user } = renderApp("/admin");
    const people = await screen.findByRole("region", { name: "People" });
    const row = (await within(people).findAllByRole("row"))[2];
    await user.click(within(row).getByRole("button", { name: "Reset password" }));
    expect(await screen.findByText("Reset link made")).toBeInTheDocument();
    expect(screen.getAllByRole("textbox", { name: "Reset link for tester-b" }).length).toBeGreaterThan(0);
  });

  it("goes to sign in when the session has ended (401)", async () => {
    server.use(http.get("*/api/admin/users", () => unauthorized()));
    const { router } = renderApp("/admin");
    await waitFor(() => expect(router.state.location.pathname).toBe("/login"));
    expect(router.state.location.search).toBe("?next=%2Fadmin");
  });
});
