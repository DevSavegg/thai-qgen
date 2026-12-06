import { act, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { sessionFor } from "../test/fixtures/session";
import { sessionIs } from "../test/msw/handlers";
import { server } from "../test/msw/server";
import { renderApp } from "../test/render";
import { placeOf } from "./place";

describe("placeOf", () => {
  it("maps paths to the sidebar entry, page key and set", () => {
    expect(placeOf("/")).toEqual({ active: "new", page: "home", setId: null });
    expect(placeOf("/jobs/new")).toMatchObject({ active: "new", page: "home" });
    expect(placeOf("/lessons/en-photosynthesis")).toMatchObject({ active: "lessons", page: "lesson" });
    expect(placeOf("/jobs")).toMatchObject({ active: "sets", page: "sets" });
    expect(placeOf("/jobs/12")).toEqual({ active: "sets", page: "set", setId: 12 });
    expect(placeOf("/jobs/12/items/4/edit")).toEqual({ active: "sets", page: "edit", setId: 12 });
    expect(placeOf("/jobs/12/scenarios/2/edit")).toEqual({ active: "sets", page: "edit", setId: 12 });
    expect(placeOf("/jobs/12/inspector")).toEqual({ active: "how", page: "inspector", setId: 12 });
    expect(placeOf("/how-it-works")).toMatchObject({ active: "how", page: "how" });
    expect(placeOf("/account")).toMatchObject({ active: null, page: "account" });
    expect(placeOf("/nowhere")).toMatchObject({ active: null, page: "not-found" });
  });
});

describe("App shell", () => {
  it("sends a signed-out browser to sign in, keeping where it was going", async () => {
    server.use(sessionIs(sessionFor(null)));
    const { router } = renderApp("/account?tab=1");
    await waitFor(() => expect(router.state.location.pathname).toBe("/login"));
    expect(router.state.location.search).toBe("?next=%2Faccount%3Ftab%3D1");
  });

  it("has the landmarks, Recent with labelled status icons, and an unknown page", async () => {
    renderApp("/nowhere");
    expect(await screen.findByRole("heading", { level: 1, name: "Not found" })).toBeInTheDocument();
    const sidebar = screen.getByRole("complementary", { name: "Main" });
    expect(within(sidebar).getByRole("navigation", { name: "Sections" })).toBeInTheDocument();
    expect(await within(sidebar).findByRole("img", { name: "Question set 12, running" })).toBeInTheDocument();
    expect(within(sidebar).getByRole("img", { name: "Question set 11, done" })).toBeInTheDocument();
    expect(screen.getByRole("main")).toHaveAttribute("id", "main");
    expect(screen.getByRole("status", { hidden: true })).toHaveAttribute("id", "toasts");
  });

  it("marks the current section and set", async () => {
    renderApp("/jobs/12/inspector");
    const sidebar = await screen.findByRole("complementary", { name: "Main" });
    expect(within(sidebar).getByRole("link", { name: "How it works" })).toHaveAttribute("aria-current", "page");
    const recent = await within(sidebar).findByRole("link", { name: /Photosynthesis/ });
    expect(recent).toHaveAttribute("aria-current", "page");
    expect(within(sidebar).getByRole("link", { name: "Question sets" })).not.toHaveAttribute("aria-current");
  });

  it("starts the keyboard at the skip link, which moves focus to main", async () => {
    const { user } = renderApp("/account");
    await screen.findByRole("heading", { level: 1, name: "Account" });
    await user.tab();
    const skip = screen.getByRole("link", { name: "Skip to content" });
    expect(skip).toHaveFocus();
    await user.keyboard("{Enter}");
    expect(screen.getByRole("main")).toHaveFocus();
  });

  it("opens the account menu, and Escape closes it with focus back on its button", async () => {
    const { user } = renderApp("/account");
    const button = await screen.findByRole("button", { name: "Account: owner" });
    expect(button).toHaveAttribute("aria-expanded", "false");
    await user.click(button);
    expect(button).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText("(owner)", { exact: false })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Admin/ })).toHaveAttribute("href", "/admin");
    await user.keyboard("{Escape}");
    expect(button).toHaveAttribute("aria-expanded", "false");
    expect(button).toHaveFocus();
  });

  it("opens the drawer: the page goes inert, Escape closes it and focus returns to Menu", async () => {
    const { user } = renderApp("/account");
    const menu = await screen.findByRole("button", { name: "Menu" });
    await user.click(menu);
    const sidebar = screen.getByRole("complementary", { name: "Main" });
    expect(sidebar).toHaveAttribute("data-open");
    expect(menu).toHaveAttribute("aria-expanded", "true");
    expect(document.getElementById("main")).toHaveAttribute("inert");
    await waitFor(() => expect(sidebar.contains(document.activeElement)).toBe(true));
    act(() => {
      document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    });
    expect(sidebar).not.toHaveAttribute("data-open");
    expect(document.getElementById("main")).not.toHaveAttribute("inert");
    expect(menu).toHaveFocus();
  });

  it("switches the colour theme and keeps the choice", async () => {
    const { user } = renderApp("/account");
    await user.click(await screen.findByRole("radio", { name: "Dark" }));
    expect(document.documentElement).toHaveAttribute("data-theme", "dark");
    expect(window.localStorage.getItem("qgen-theme")).toBe("dark");
    await user.click(screen.getByRole("radio", { name: "Auto" }));
    expect(document.documentElement).not.toHaveAttribute("data-theme");
  });

  it("installs the glyph field debug handle", async () => {
    renderApp("/account");
    await screen.findByRole("heading", { level: 1, name: "Account" });
    await waitFor(() => expect(window.qgenGlyphField?.stats().renderer).toBe("none"));
    expect(window.qgenGlyphField?.canvas()).toBeInstanceOf(HTMLCanvasElement);
  });
});
