import { screen, waitFor, within } from "@testing-library/react";
import { http } from "msw";
import { beforeAll, describe, expect, it } from "vitest";
import { problem } from "../../../test/msw/handlers";
import { server } from "../../../test/msw/server";
import { renderApp } from "../../../test/render";
import { lessonDetail } from "../test/fixtures";
import { serveLibrary } from "../test/handlers";

describe("Lesson", () => {
  // The route loads this page as a lazy chunk; load it once up front so the first test's
  // findBy* timeout covers rendering, not a cold module import under a busy parallel run.
  beforeAll(async () => {
    await import("./LessonPage");
  }, 30_000);

  it("shows how the pages were read, the sections and the sets", async () => {
    serveLibrary();
    renderApp("/lessons/th-cell");
    const title = await screen.findByRole("heading", { level: 1, name: "เซลล์" });
    expect(title).toHaveAttribute("lang", "th");
    await waitFor(() => expect(document.title).toBe("เซลล์ · Thai-QGen"));
    expect(document.querySelector(".back-link")).toHaveAttribute("href", "/lessons");
    expect(screen.getByText(/Thai · 2,100 characters · 2 sections · added/)).toHaveTextContent("· from cell.pdf");
    expect(screen.getByRole("link", { name: "Make questions from it" })).toHaveAttribute("href", "/?lesson=th-cell");
    expect(screen.getByRole("link", { name: "Ask about a topic" })).toHaveAttribute("href", "/?lesson=th-cell&mode=topic");

    const pages = screen.getByRole("region", { name: "Pages: how it was read" });
    expect(pages).toHaveTextContent("3 pages of slides: 2 from the text layer, 1 by OCR");
    const table = within(pages).getByRole("table", { name: "Pages: how it was read" });
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows).toHaveLength(3);
    expect(rows[0]).toHaveTextContent("text layer");
    expect(rows[1]).toHaveTextContent("OCR");
    expect(rows[1]).toHaveTextContent("OCR reply cut off (the model repeated itself)");
    expect(rows[2]).toHaveTextContent("would be read by OCR in auto mode");
    expect(within(pages).getByText("Slide 3 had no title.")).toBeInTheDocument();

    const sections = screen.getByRole("region", { name: "Sections (2)" });
    expect(sections).toHaveTextContent("Topic search: 2 of 2 sections indexed with bge-m3.");
    expect(within(sections).getByText("เซลล์เป็นหน่วยพื้นฐานของสิ่งมีชีวิต")).toBeVisible();
    expect(within(sections).getByText("Untitled")).toBeInTheDocument();

    const sets = screen.getByRole("region", { name: "Question sets from this lesson" });
    expect(within(sets).getByRole("link", { name: "เซลล์" })).toHaveAttribute("href", "/jobs/9");
  });

  it("follows the topic index while it runs", async () => {
    serveLibrary({
      lesson: lessonDetail({
        index_task: {
          id: 7,
          kind: "index",
          target: "th-cell",
          job_id: null,
          status: "running",
          message: "Indexing",
          error: null,
          result: null,
          created_at: "2026-11-20T09:00:00+00:00",
          started_at: "2026-11-20T09:00:01+00:00",
          finished_at: null,
          progress: 0.25,
          reroll: false,
          active: true,
        },
      }),
    });
    renderApp("/lessons/th-cell");
    expect(await screen.findByRole("progressbar", { name: "Indexing th-cell" })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("progressbar", { name: "Indexing th-cell" })).toHaveAttribute("value", "0.5"), { timeout: 4000 });
  });

  it("deletes the lesson after asking and goes back to the lessons", async () => {
    const log = serveLibrary();
    const { user, router } = renderApp("/lessons/th-cell");
    await user.click(await screen.findByRole("button", { name: "Delete lesson" }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toHaveTextContent("Delete the lesson th-cell? Its finished question sets stay.");
    await user.click(within(dialog).getByRole("button", { name: "Delete" }));
    await waitFor(() => expect(router.state.location.pathname).toBe("/lessons"));
    expect(log.deleted).toEqual(["th-cell"]);
    expect(await screen.findByText("Deleted the lesson th-cell.")).toBeInTheDocument();
  });

  it("says when the lesson is gone", async () => {
    serveLibrary();
    renderApp("/lessons/en-missing");
    expect(await screen.findByRole("heading", { level: 1, name: "Not found" })).toBeInTheDocument();
    expect(screen.getByText("There is no lesson en-missing.")).toBeInTheDocument();
  });

  it("shows the server's sentence when it cannot load the lesson", async () => {
    serveLibrary();
    server.use(http.get("*/api/lessons/:id", () => problem(500, "server_error", "The lesson file could not be read.")));
    renderApp("/lessons/th-cell");
    expect(await screen.findByText("The lesson file could not be read.")).toBeInTheDocument();
  });

  it("leaves out the page record for a Word file", async () => {
    serveLibrary({ lesson: lessonDetail({ extraction: null, extraction_line: null, sets: [] }) });
    renderApp("/lessons/th-cell");
    await screen.findByRole("heading", { level: 1, name: "เซลล์" });
    expect(screen.queryByRole("region", { name: "Pages: how it was read" })).not.toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Question sets from this lesson" })).not.toBeInTheDocument();
  });
});
