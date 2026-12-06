import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { setHidden } from "../test/visibility";
import { nextWait, POLL_FIRST_MS, POLL_MAX_MS, usePoll, type PollResult } from "./usePoll";

/**
 * @param ms how far to move the fake clock
 */
async function advance(ms: number): Promise<void> {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

describe("usePoll", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    setHidden(false);
  });

  afterEach(() => {
    vi.useRealTimers();
    setHidden(false);
  });

  it("grows each wait by 1.35 up to 5000 ms", () => {
    const waits = [POLL_FIRST_MS];
    for (let i = 0; i < 6; i += 1) {
      waits.push(nextWait(waits[waits.length - 1]));
    }
    expect(waits).toEqual([1500, 2025, 2734, 3691, 4983, 5000, 5000]);
    expect(Math.max(...waits)).toBe(POLL_MAX_MS);
  });

  it("first runs after 1500 ms, then backs off", async () => {
    const step = vi.fn<() => Promise<PollResult>>(async () => true);
    renderHook(() => usePoll(step));
    await advance(1499);
    expect(step).toHaveBeenCalledTimes(0);
    await advance(1);
    expect(step).toHaveBeenCalledTimes(1);
    await advance(2024);
    expect(step).toHaveBeenCalledTimes(1);
    await advance(1);
    expect(step).toHaveBeenCalledTimes(2);
    await advance(2734);
    expect(step).toHaveBeenCalledTimes(3);
  });

  it("stops when the step returns false and resets the wait after a change", async () => {
    const results: PollResult[] = [true, "changed", false];
    const step = vi.fn(async () => results.shift());
    renderHook(() => usePoll(step));
    await advance(1500);
    await advance(2025);
    expect(step).toHaveBeenCalledTimes(2);
    await advance(1500);
    expect(step).toHaveBeenCalledTimes(3);
    await advance(20000);
    expect(step).toHaveBeenCalledTimes(3);
  });

  it("does nothing while hidden and runs at once when shown again", async () => {
    const step = vi.fn(async () => true);
    renderHook(() => usePoll(step));
    act(() => setHidden(true));
    await advance(10000);
    expect(step).toHaveBeenCalledTimes(0);
    act(() => setHidden(false));
    await advance(0);
    expect(step).toHaveBeenCalledTimes(1);
    await advance(1500);
    expect(step).toHaveBeenCalledTimes(2);
  });

  it("retries a step that throws, and stops when inactive", async () => {
    const step = vi.fn(async () => {
      throw new Error("offline");
    });
    const { rerender } = renderHook(({ active }) => usePoll(step, { active }), { initialProps: { active: true } });
    await advance(1500);
    await advance(2025);
    expect(step).toHaveBeenCalledTimes(2);
    rerender({ active: false });
    await advance(20000);
    expect(step).toHaveBeenCalledTimes(2);
  });
});
