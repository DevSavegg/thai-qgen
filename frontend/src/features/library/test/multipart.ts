import { File as NodeFile } from "node:buffer";
import { afterEach, beforeEach, vi } from "vitest";

/**
 * Multipart uploads in component tests. jsdom's FormData and File are not the ones Node's
 * fetch can send: a jsdom FormData loses the file names on the way, and Node's FormData
 * refuses a jsdom File. So upload tests run with Node's FormData and hand the page Node files.
 * Node's FormData comes from parsing a small probe body.
 */
export function useNodeMultipart(): void {
  beforeEach(async () => {
    const probe = new Request("http://localhost/", {
      method: "POST",
      body: "probe=1",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
    });
    vi.stubGlobal("FormData", (await probe.formData()).constructor);
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });
}

/**
 * @param name a file name
 * @return a one-byte file of that name that the test's fetch can send
 */
export function nodeFile(name: string): File {
  return new NodeFile(["x"], name);
}

/**
 * @param body the raw multipart body
 * @return the file names in it, in order, and the value of its "ocr" part (or null)
 */
export function readMultipart(body: string): { files: string[]; ocr: string | null } {
  const files = [...body.matchAll(/filename="([^"]*)"/g)].map((match) => match[1]);
  const ocr = /name="ocr"\r\n\r\n([^\r]*)/.exec(body)?.[1] ?? null;
  return { files, ocr };
}
