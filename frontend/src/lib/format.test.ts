import { describe, expect, it } from "vitest";
import cases from "./__fixtures__/format_cases.json";
import { day, duration, localTime, number, plural, pyFixed, pyRound, seconds, share, when } from "./format";
import { safeNext } from "./safeNext";

/** A fixture input: a value, or a long string written as {prefix, repeat, times}. */
type Input = string | null | { prefix: string; repeat: string; times: number };

/**
 * @param input a fixture input
 * @return the value it stands for
 */
function expand(input: Input): string | null {
  return input !== null && typeof input === "object" ? input.prefix + input.repeat.repeat(input.times) : input;
}

describe("formatters match the Python originals (fixture recorded from them)", () => {
  it.each(cases.seconds)("seconds($input)", ({ input, output }) => {
    expect(seconds(input)).toBe(output);
  });

  it.each(cases.duration)("duration($input)", ({ input, output }) => {
    expect(duration(input)).toBe(output);
  });

  it.each(cases.when)("when($input)", ({ input, output }) => {
    expect(when(input)).toBe(output);
  });

  it.each(cases.day)("day($input)", ({ input, text, title }) => {
    const parts = day(input);
    expect(parts.text).toBe(text);
    expect(parts.title).toBe(title);
  });

  it.each(cases.number)("number($input, $digits)", ({ input, digits, output }) => {
    expect(number(input, digits)).toBe(output);
  });

  it.each(cases.share)("share($input)", ({ input, output }) => {
    expect(share(input)).toBe(output);
  });

  it.each(cases.plural)("plural($count, $word)", ({ count, word, words, output }) => {
    expect(plural(count, word, words)).toBe(output);
  });

  it.each(cases.localTime.cases)("localTime($input)", ({ input, output }) => {
    expect(localTime(input, cases.localTime.timeZone)).toBe(output);
  });

  it.each(cases.safeNext as { input: Input; output: Input }[])("safeNext(%#)", ({ input, output }) => {
    expect(safeNext(expand(input))).toBe(expand(output));
  });
});

describe("Python rounding helpers", () => {
  it("rounds exact ties to even like Python", () => {
    expect(pyFixed(0.125, 2)).toBe("0.12");
    expect(pyFixed(0.375, 2)).toBe("0.38");
    expect(pyFixed(2.5, 0)).toBe("2");
    expect(pyFixed(3.5, 0)).toBe("4");
    expect(pyFixed(-2.5, 0)).toBe("-2");
    expect(pyRound(2.5)).toBe(2);
    expect(pyRound(3.5)).toBe(4);
    expect(pyRound(89.5)).toBe(90);
  });

  it("leaves values that only look like ties to the exact binary value", () => {
    // 1.005 is stored just below 1.005, so both Python and JavaScript give 1.00.
    expect(pyFixed(1.005, 2)).toBe("1.00");
    expect(pyFixed(0.135 * 100, 0)).toBe("14");
  });
});

describe("safeNext", () => {
  it("refuses a backslash anywhere in the path", () => {
    expect(safeNext(String.raw`/jobs\3`)).toBeNull();
    expect(safeNext(String.raw`/\evil.example`)).toBeNull();
  });

  it("refuses other hosts, schemes and the sign-in pages", () => {
    expect(safeNext("https://evil.example/")).toBeNull();
    expect(safeNext("//evil.example")).toBeNull();
    expect(safeNext("/login?next=/x")).toBeNull();
    expect(safeNext("/reset")).toBeNull();
    expect(safeNext("")).toBeNull();
    expect(safeNext(null)).toBeNull();
  });

  it("keeps local paths with query and hash", () => {
    expect(safeNext("/jobs/3?show=failed#item-4")).toBe("/jobs/3?show=failed#item-4");
  });
});
