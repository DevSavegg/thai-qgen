import { screen, waitFor, within } from "@testing-library/react";
import { http } from "msw";
import { beforeAll, describe, expect, it } from "vitest";
import { problem, unauthorized } from "../../../test/msw/handlers";
import { server } from "../../../test/msw/server";
import { renderApp } from "../../../test/render";
import { extractTask, lessonList, mixedUpload } from "../test/fixtures";
import { serveLibrary } from "../test/handlers";
import { nodeFile, useNodeMultipart } from "../test/multipart";

describe("Lessons", () => {
  // The route loads this page as a lazy chunk; load it once up front so the first test's
  // findBy* timeout covers rendering, not a cold module import under a busy parallel run.
  beforeAll(async () => {
    await import("./LessonsPage");
  }, 30_000);

  useNodeMultipart();

  it("lists the lessons newest first with their facts and actions", async () => {
    serveLibrary();
    renderApp("/lessons");
    expect(await screen.findByRole("heading", { level: 1, name: "Lessons" })).toBeInTheDocument();
    await waitFor(() => expect(document.title).toBe("Lessons · Thai-QGen"));
    expect(await screen.findByRole("heading", { level: 2, name: "2 lessons" })).toBeInTheDocument();
    const rows = within(screen.getByRole("list", { name: "Lessons" })).getAllByRole("listitem");
    expect(rows).toHaveLength(2);
    const first = within(rows[0]);
    expect(first.getByRole("link", { name: "Photosynthesis" })).toHaveAttribute("href", "/lessons/en-photosynthesis");
    expect(rows[0]).toHaveTextContent("English · 4,304 characters · 5 sections · Word file · added 8 Nov 2026");
    expect(rows[0]).toHaveTextContent("photosynthesis.docx (en-photosynthesis)");
    expect(first.getByRole("link", { name: "Make questions" })).toHaveAttribute("href", "/?lesson=en-photosynthesis");
    expect(within(rows[1]).getByRole("link", { name: "เซลล์" })).toHaveAttribute("lang", "th");
  });

  it("uploads chosen files with the OCR choice and reports every outcome", async () => {
    const log = serveLibrary({ upload: mixedUpload });
    const { user } = renderApp("/lessons");
    const input = await screen.findByLabelText(/Drop lesson files here/);
    await user.upload(input, [nodeFile("notes.docx"), nodeFile("photosynthesis.docx"), nodeFile("slides.pdf")]);
    expect(screen.getByText("notes.docx, photosynthesis.docx, slides.pdf are ready. Press Add to lessons.")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "How to read PDFs: pictures when a page needs it" }));
    await user.click(screen.getByRole("radio", { name: /Read every page from its picture/ }));
    await user.click(screen.getByRole("button", { name: "Add to lessons" }));

    const report = await screen.findByRole("list", { name: "What happened to each file" });
    const lines = within(report).getAllByRole("listitem").filter((item) => item.parentElement === report);
    expect(lines).toHaveLength(4);
    expect(lines[0]).toHaveTextContent("Added notes.docx as Notes (en-notes): English · 1,234 characters · 2 sections; indexing it for topic search");
    expect(within(lines[0]).getByRole("link", { name: "Notes (en-notes)" })).toHaveAttribute("href", "/lessons/en-notes");
    expect(lines[1]).toHaveTextContent("Already here photosynthesis.docx as Photosynthesis (en-photosynthesis)");
    expect(lines[1]).toHaveTextContent("Two headings were empty and were dropped.");
    expect(lines[2]).toHaveTextContent(
      "Reading slides.pdf: 3 pages are pictures with almost no text, so we are reading pages with OCR in the background. The lesson appears below when it is done.",
    );
    expect(lines[3]).toHaveTextContent("Not added photo.png: This file type can't be read: .png.");
    expect(log.uploads).toEqual([{ files: ["notes.docx", "photosynthesis.docx", "slides.pdf"], ocr: "always" }]);
  });

  it("asks for files before adding", async () => {
    const log = serveLibrary();
    const { user } = renderApp("/lessons");
    await user.click(await screen.findByRole("button", { name: "Add to lessons" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Choose one or more lesson files to add.");
    expect(log.uploads).toHaveLength(0);
  });

  it("shows the server's sentence when it refuses an upload", async () => {
    serveLibrary();
    server.use(http.post("*/api/lessons", () => problem(400, "invalid_request", "Unknown OCR choice 'sometimes'.", "ocr")));
    const { user } = renderApp("/lessons");
    await user.upload(await screen.findByLabelText(/Drop lesson files here/), [nodeFile("notes.docx")]);
    await user.click(screen.getByRole("button", { name: "Add to lessons" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Unknown OCR choice 'sometimes'.");
  });

  it("lists PDFs being read, read and failed", async () => {
    serveLibrary({
      lessons: lessonList({
        extracting: [
          extractTask({ id: 38, target: "done.pdf", status: "done", active: false, progress: 1, message: "12 pages read", result: { lesson_id: "th-done" } as never }),
          extractTask({ id: 39, target: "scan.pdf", status: "failed", active: false, error: "OCR model not found." }),
          extractTask(),
        ],
      }),
    });
    renderApp("/lessons");
    const reading = await screen.findByRole("region", { name: "Reading PDFs" });
    const rows = within(reading).getAllByRole("listitem");
    expect(rows[0]).toHaveTextContent("read done.pdf th-done: 12 pages read");
    expect(within(rows[0]).getByRole("link", { name: "th-done" })).toHaveAttribute("href", "/lessons/th-done");
    expect(rows[1]).toHaveTextContent(
      "failed scan.pdf: OCR model not found. Try another file, or add it with How to read PDFs set to the text layer only.",
    );
    expect(within(rows[2]).getByRole("progressbar", { name: "Reading slides.pdf" })).toHaveAttribute("value", "0.33");
  });

  it("deletes a lesson after asking", async () => {
    const log = serveLibrary();
    const { user } = renderApp("/lessons");
    const rows = within(await screen.findByRole("list", { name: "Lessons" })).getAllByRole("listitem");
    await user.click(within(rows[1]).getByRole("button", { name: "Delete" }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent("Delete the lesson th-cell? Its finished question sets stay, without the link to the lesson.");
    await user.click(within(dialog).getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(log.deleted).toEqual(["th-cell"]));
    expect(await screen.findByText("Deleted the lesson th-cell.")).toBeInTheDocument();
    await waitFor(() => expect(screen.queryByRole("link", { name: "เซลล์" })).not.toBeInTheDocument());
  });

  it("keeps a lesson when the question is cancelled", async () => {
    const log = serveLibrary();
    const { user } = renderApp("/lessons");
    const rows = within(await screen.findByRole("list", { name: "Lessons" })).getAllByRole("listitem");
    await user.click(within(rows[0]).getByRole("button", { name: "Delete" }));
    await user.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "Cancel" }));
    expect(log.deleted).toEqual([]);
  });

  it("offers the samples in an empty library and opens the composer with the sample", async () => {
    const log = serveLibrary({ lessons: lessonList({ items: [] }) });
    const { user, router } = renderApp("/lessons");
    expect(await screen.findByText("No lessons yet")).toBeInTheDocument();
    expect(screen.getByText("Drop a PDF, Word or slides file above, or try the sample lesson.")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Try the sample lesson (Thai)" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/"));
    expect(router.state.location.search).toBe("?lesson=th-photosynthesis");
    expect(log.samples).toEqual([{ lang: "th" }]);
  });

  it("sends a signed-out browser to sign in", async () => {
    serveLibrary();
    server.use(http.get("*/api/lessons", () => unauthorized()));
    const { router } = renderApp("/lessons");
    await waitFor(() => expect(router.state.location.pathname).toBe("/login"));
    expect(router.state.location.search).toBe("?next=%2Flessons");
  });
});
