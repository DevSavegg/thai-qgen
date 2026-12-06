import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useEffect } from "react";
import { describe, expect, it } from "vitest";
import { setMedia } from "../test/media";
import { STORE_KEY } from "./constants";
import { MotionProvider, useMotion } from "./MotionProvider";
import { MotionSwitch } from "./MotionSwitch";

const REDUCED = "(prefers-reduced-motion: reduce)";

/** Reports a started field, as GlyphBackground does once it draws. */
function Started({ renderer = "2d" as const }: { renderer?: "2d" | "webgl" | "none" }) {
  const { setRenderer } = useMotion();
  useEffect(() => setRenderer(renderer), [renderer, setRenderer]);
  return null;
}

describe("MotionSwitch", () => {
  it("stays hidden until the field starts, and with no renderer at all", () => {
    const { rerender } = render(
      <MotionProvider>
        <MotionSwitch />
      </MotionProvider>,
    );
    expect(screen.getByRole("switch", { hidden: true })).not.toBeVisible();
    rerender(
      <MotionProvider>
        <Started renderer="none" />
        <MotionSwitch />
      </MotionProvider>,
    );
    expect(screen.getByRole("switch", { hidden: true })).not.toBeVisible();
  });

  it("is on by default and keeps the choice", async () => {
    const user = userEvent.setup();
    render(
      <MotionProvider>
        <Started />
        <MotionSwitch />
      </MotionProvider>,
    );
    const toggle = screen.getByRole("switch", { name: "Motion" });
    expect(toggle).toBeVisible();
    expect(toggle).toHaveAttribute("aria-checked", "true");
    await user.click(toggle);
    expect(toggle).toHaveAttribute("aria-checked", "false");
    expect(window.localStorage.getItem(STORE_KEY)).toBe("off");
  });

  it("starts off when off was kept", () => {
    window.localStorage.setItem(STORE_KEY, "off");
    render(
      <MotionProvider>
        <Started />
        <MotionSwitch />
      </MotionProvider>,
    );
    expect(screen.getByRole("switch", { name: "Motion" })).toHaveAttribute("aria-checked", "false");
  });

  it("under reduced motion shows off, is disabled with the reason, and ignores clicks", async () => {
    setMedia(REDUCED, true);
    const user = userEvent.setup();
    render(
      <MotionProvider>
        <Started />
        <MotionSwitch />
      </MotionProvider>,
    );
    const toggle = screen.getByRole("switch", { name: "Motion" });
    expect(toggle).toHaveAttribute("aria-checked", "false");
    expect(toggle).toHaveAttribute("aria-disabled", "true");
    expect(toggle).toHaveAttribute("title", "Motion is off because your system asks for reduced motion");
    await user.click(toggle);
    expect(toggle).toHaveAttribute("aria-checked", "false");
    expect(window.localStorage.getItem(STORE_KEY)).toBeNull();

    // Turning reduced motion off (live) restores the choice.
    act(() => setMedia(REDUCED, false));
    expect(toggle).toHaveAttribute("aria-checked", "true");
    expect(toggle).not.toHaveAttribute("aria-disabled");
    expect(toggle).not.toHaveAttribute("title");
  });
});
