import Button from "@mui/material/Button";
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ThemeModeProvider } from "./ThemeModeProvider";

describe("MUI styles and the CSS layer order", () => {
  it("MUI component styles go into @layer mui, so Tailwind utilities can override them", () => {
    render(
      <ThemeModeProvider>
        <Button>Save</Button>
      </ThemeModeProvider>,
    );
    expect(screen.getByRole("button", { name: "Save" })).toBeInTheDocument();
    const css = Array.from(document.querySelectorAll("style[data-emotion]"))
      .map((style) => style.textContent ?? "")
      .join("\n");
    expect(css).toContain("@layer mui");
    expect(css).toMatch(/@layer mui\s*\{[^}]*MuiButton-root/);
  });
});
