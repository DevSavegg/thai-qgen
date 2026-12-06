import { screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import { beforeAll, describe, expect, it } from "vitest";
import { problem, unauthorized } from "../../../test/msw/handlers";
import { server } from "../../../test/msw/server";
import { renderApp } from "../../../test/render";
import { extractTask, lessonList, lessonSummary, mixedUpload, thaiLesson } from "../test/fixtures";
import { serveLibrary } from "../test/handlers";
import { nodeFile as file, useNodeMultipart } from "../test/multipart";

/** @return the composer's Generate button */
function generateButton(): HTMLElement {
  return screen.getByRole("button", { name: /^(Generate|Add a lesson|Starting)/ });
}

describe("Composer", () => {
  // The route loads this page as a lazy chunk; load it once up front so the first test's
  // findBy* timeout covers rendering, not a cold module import under a busy parallel run.
  beforeAll(async () => {
    await import("./ComposerPage");
  }, 30_000);

  useNodeMultipart();

  it("lists the lessons newest first and starts a set from the chosen one", async () => {
    const log = serveLibrary();
    const { user, router } = renderApp("/");
    expect(await screen.findByRole("heading", { level: 1, name: "Turn a lesson into a question set" }, { timeout: 5000 })).toBeInTheDocument();
    await waitFor(() => expect(document.title).toBe("New question set · Thai-QGen"));
    const radios = await screen.findAllByRole("radio", { name: /sections$/ });
    expect(radios.map((radio) => radio.getAttribute("value"))).toEqual(["en-photosynthesis", "th-cell"]);
    expect(screen.getByText("Thai · 3 sections")).toBeInTheDocument();
    expect(screen.getByText("1 to 50. Takes about 75 s.")).toBeInTheDocument();
    expect(generateButton()).toHaveTextContent("Generate 5 questions");

    await user.click(screen.getByRole("radio", { name: /Photosynthesis/ }));
    await user.click(screen.getByRole("button", { name: "One question more" }));
    expect(generateButton()).toHaveTextContent("Generate 6 questions");
    await user.click(generateButton());

    await waitFor(() => expect(router.state.location.pathname).toBe("/jobs/21"));
    expect(log.jobs).toHaveLength(1);
    expect(log.jobs[0]).toMatchObject({
      mode: "lesson",
      lesson_id: "en-photosynthesis",
      n_items: 6,
      preset: "typhoon-full",
      verifier: true,
      qtype: "single",
      question_style: "standalone",
      question_lang: "",
    });
    expect(log.jobs[0]).not.toHaveProperty("lesson_ids");
  });

  it("prefills the lesson and topic mode from the address", async () => {
    const log = serveLibrary();
    const { user, router } = renderApp("/jobs/new?lesson=th-cell&mode=topic");
    const thai = await screen.findByRole("checkbox", { name: /เซลล์/ });
    expect(thai).toBeChecked();
    expect(screen.getByRole("checkbox", { name: /Photosynthesis/ })).not.toBeChecked();
    expect(screen.getByRole("radio", { name: "A topic" })).toBeChecked();
    await user.type(screen.getByLabelText("Topic (optional)"), "  mitochondria ");
    await user.click(generateButton());
    await waitFor(() => expect(router.state.location.pathname).toBe("/jobs/21"));
    expect(log.jobs[0]).toMatchObject({ mode: "topic", topic: "mitochondria", lesson_ids: ["th-cell"] });
    expect(log.jobs[0]).not.toHaveProperty("lesson_id");
  });

  it("carries the pick across when the mode changes", async () => {
    serveLibrary();
    const { user } = renderApp("/?lesson=en-photosynthesis");
    expect(await screen.findByRole("radio", { name: /Photosynthesis/ })).toBeChecked();
    await user.click(screen.getByRole("radio", { name: "A topic" }));
    expect(screen.getByRole("checkbox", { name: /Photosynthesis/ })).toBeChecked();
    await user.click(screen.getByRole("checkbox", { name: /Photosynthesis/ }));
    await user.click(screen.getByRole("checkbox", { name: /เซลล์/ }));
    await user.click(screen.getByRole("radio", { name: "The whole lesson" }));
    expect(screen.getByRole("radio", { name: /Photosynthesis/ })).toBeChecked();
  });

  it("picks the only lesson of a one-lesson library", async () => {
    serveLibrary({ lessons: lessonList({ items: [lessonSummary()] }) });
    renderApp("/");
    expect(await screen.findByRole("radio", { name: /Photosynthesis/ })).toBeChecked();
  });

  it("asks for a lesson first and focuses the first one", async () => {
    const log = serveLibrary();
    const { user } = renderApp("/");
    await screen.findAllByRole("radio", { name: /sections$/ });
    await user.click(generateButton());
    expect(await screen.findByText("Choose a lesson first.")).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("radio", { name: /Photosynthesis/ })).toHaveFocus());
    expect(log.jobs).toHaveLength(0);
    await user.click(screen.getByRole("radio", { name: /เซลล์/ }));
    expect(screen.queryByText("Choose a lesson first.")).not.toBeInTheDocument();
  });

  it("shows an empty library with the samples and a disabled button", async () => {
    const log = serveLibrary({ lessons: lessonList({ items: [] }) });
    const { user } = renderApp("/");
    expect(
      await screen.findByText("No lessons yet. Drop a PDF, Word or slides file here, or try the sample lesson."),
    ).toBeInTheDocument();
    expect(generateButton()).toHaveTextContent("Add a lesson to start");
    expect(generateButton()).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Try the sample lesson (English)" }));
    await waitFor(() => expect(log.samples).toEqual([{ lang: "en" }]));
  });

  it("puts a server message next to its field, opens More settings and focuses the field", async () => {
    serveLibrary();
    server.use(http.post("*/api/jobs", () => problem(400, "invalid_request", "Seed must be 0 or more.", "seed")));
    const { user } = renderApp("/?lesson=en-photosynthesis");
    const more = await screen.findByRole("button", { name: "More settings" });
    expect(more).toHaveAttribute("aria-expanded", "false");
    await user.click(generateButton());
    const message = await screen.findByText("Seed must be 0 or more.");
    expect(more).toHaveAttribute("aria-expanded", "true");
    const seed = screen.getByLabelText("Seed");
    await waitFor(() => expect(seed).toHaveFocus());
    expect(seed.getAttribute("aria-describedby")).toContain(message.id);
    expect(seed).toHaveAttribute("aria-invalid", "true");
    expect(generateButton()).toHaveTextContent("Generate 5 questions");
  });

  it("shows a tester's limit sentence above the form", async () => {
    serveLibrary();
    server.use(
      http.post("*/api/jobs", () =>
        problem(429, "limit_reached", "You have made 10 question sets today, the most a tester can. Try again tomorrow."),
      ),
    );
    const { user } = renderApp("/?lesson=en-photosynthesis");
    await user.click(await screen.findByRole("button", { name: "Generate 5 questions" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "You have made 10 question sets today, the most a tester can. Try again tomorrow.",
    );
  });

  it("counts scenario sets and hides the plain count", async () => {
    const log = serveLibrary();
    const { user, router } = renderApp("/?lesson=en-photosynthesis");
    await user.click(await screen.findByRole("radio", { name: /Scenario sets/ }));
    expect(screen.queryByLabelText("Number of questions")).not.toBeInTheDocument();
    expect(generateButton()).toHaveTextContent("Generate 6 questions in 2 scenarios");
    expect(screen.getByText("2 scenarios × 3 questions = 6 questions. Takes about 1 min 30 s.")).toBeInTheDocument();
    const per = screen.getByLabelText("Questions per scenario");
    await user.clear(per);
    await user.type(per, "9");
    await user.tab();
    expect(per).toHaveValue(6);
    expect(generateButton()).toHaveTextContent("Generate 12 questions in 2 scenarios");
    await user.click(screen.getByRole("radio", { name: /Use the lesson's examples/ }));
    await user.click(generateButton());
    await waitFor(() => expect(router.state.location.pathname).toBe("/jobs/21"));
    expect(log.jobs[0]).toMatchObject({ question_style: "scenario", n_scenarios: 2, per_scenario: 6, scenario_source: "lesson" });
  });

  it("shows the mix for Mixed and no option count for true or false", async () => {
    serveLibrary();
    const { user } = renderApp("/?lesson=en-photosynthesis");
    expect(await screen.findByLabelText("Options per question")).toHaveValue(4);
    expect(screen.queryByText("Mix (percent of the questions)")).not.toBeInTheDocument();
    await user.click(screen.getByRole("radio", { name: /Mixed/ }));
    const mix = screen.getByRole("group", { name: "Mix (percent of the questions)" });
    expect(within(mix).getByLabelText("Single answer")).toHaveValue(50);
    expect(within(mix).getByLabelText("True or false")).toHaveValue(25);
    await user.click(screen.getByRole("radio", { name: /True or false/ }));
    expect(screen.queryByLabelText("Options per question")).not.toBeInTheDocument();
  });

  it("generates with Ctrl+Enter from inside the form", async () => {
    const log = serveLibrary();
    const { user, router } = renderApp("/?lesson=en-photosynthesis");
    await user.click(await screen.findByLabelText("Number of questions"));
    await user.keyboard("{Control>}{Enter}{/Control}");
    await waitFor(() => expect(router.state.location.pathname).toBe("/jobs/21"));
    expect(log.jobs).toHaveLength(1);
  });

  it("uploads dropped files at once, reports each and picks the new lesson", async () => {
    const log = serveLibrary({ upload: mixedUpload });
    const { user } = renderApp("/");
    const input = await screen.findByLabelText(/Drop lesson files here/);
    const notes = lessonSummary({ id: "en-notes", title: "Notes", n_chunks: 2, chars: 1234 });
    server.use(
      http.get("*/api/lessons", () =>
        HttpResponse.json(lessonList({ items: [notes, lessonSummary(), thaiLesson], extracting: [extractTask()] })),
      ),
    );
    await user.upload(input, [
      file("notes.docx"),
      file("photosynthesis.docx"),
      file("slides.pdf"),
      file("photo.png"),
    ]);
    expect(
      await screen.findByText(
        "Added Notes. Already here: Photosynthesis. slides.pdf: reading 3 pages with OCR in the background. photo.png was not added: This file type can't be read: .png.",
      ),
    ).toBeInTheDocument();
    // The picker offers only the types the server reads, so the picture never leaves.
    expect(log.uploads).toEqual([{ files: ["notes.docx", "photosynthesis.docx", "slides.pdf"], ocr: null }]);
    // The list refreshes: the last lesson of the upload is picked, every one is ticked for a
    // topic, and the PDF is being read.
    await screen.findByRole("radio", { name: /Notes/ });
    expect(screen.getByRole("radio", { name: /Photosynthesis/ })).toBeChecked();
    await user.click(screen.getByRole("radio", { name: "A topic" }));
    expect(screen.getByRole("checkbox", { name: /Notes/ })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: /Photosynthesis/ })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: /เซลล์/ })).not.toBeChecked();
    expect(screen.getByRole("progressbar", { name: "Reading slides.pdf" })).toBeInTheDocument();
  });

  it("lists PDFs being read with their progress", async () => {
    serveLibrary({
      lessons: lessonList({
        extracting: [
          extractTask(),
          extractTask({ id: 39, target: "scan.pdf", status: "failed", active: false, error: "OCR model not found." }),
        ],
      }),
    });
    renderApp("/");
    const reading = await screen.findByRole("region", { name: "Reading PDFs" });
    expect(within(reading).getByRole("progressbar", { name: "Reading slides.pdf" })).toBeInTheDocument();
    expect(within(reading).getByText("OCR page 2 of 6")).toBeInTheDocument();
    expect(within(reading).getByText(/OCR model not found\. Try another file/)).toBeInTheDocument();
  });

  it("says where the models run", async () => {
    serveLibrary({ health: { status: "ok", version: "1.0.0", inference: { backend: "remote", reachable: true, round_trip_ms: 84, models: [] } } });
    renderApp("/");
    expect(await screen.findByText("Models: remote")).toBeInTheDocument();
  });

  it("says when the model server does not answer", async () => {
    serveLibrary({ health: { status: "ok", version: "1.0.0", inference: { backend: "remote", reachable: false, round_trip_ms: null, models: [] } } });
    renderApp("/");
    expect(await screen.findByText("Models: unreachable")).toBeInTheDocument();
  });

  it("shows no model line when the server does not report one", async () => {
    serveLibrary();
    renderApp("/");
    await screen.findAllByRole("radio", { name: /sections$/ });
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(screen.queryByText(/^Models:/)).not.toBeInTheDocument();
  });

  it("sends a signed-out browser to sign in", async () => {
    serveLibrary();
    server.use(http.get("*/api/lessons", () => unauthorized()));
    const { router } = renderApp("/?lesson=th-cell");
    await waitFor(() => expect(router.state.location.pathname).toBe("/login"));
    expect(router.state.location.search).toBe(`?next=${encodeURIComponent("/?lesson=th-cell")}`);
  });

  it("explains a lesson list it could not load", async () => {
    serveLibrary();
    server.use(http.get("*/api/lessons", () => HttpResponse.error()));
    renderApp("/");
    expect(await screen.findByRole("alert")).toHaveTextContent("The server did not answer.");
  });
});
