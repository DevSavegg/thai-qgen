import { http, HttpResponse } from "msw";
import type { JobList, LessonDetail, LessonList, Meta, UploadResult } from "../../../api/types";
import { server } from "../../../test/msw/server";
import { lessonDetail, lessonList, meta as metaFixture } from "./fixtures";
import { readMultipart } from "./multipart";

/** What the mock server saw. */
export interface LibraryLog {
  /** Bodies of POST /api/jobs, in order. */
  jobs: unknown[];
  /** Each upload: the file names and the OCR choice. */
  uploads: { files: string[]; ocr: string | null }[];
  /** Bodies of POST /api/lessons/samples. */
  samples: unknown[];
  /** Ids passed to DELETE /api/lessons/{id}. */
  deleted: string[];
}

/** Documents the mock server answers with. */
export interface LibraryState {
  meta?: Meta;
  lessons?: LessonList;
  lesson?: LessonDetail;
  jobs?: JobList;
  upload?: UploadResult;
  /** The health document; omit for a server without the inference field. */
  health?: unknown;
}

/**
 * Installs handlers for the composer, lessons and set list endpoints, on top of the shared
 * ones (session, tasks). Each call starts a fresh log.
 *
 * @param state the documents to answer with (defaults: the fixtures)
 * @return the log of requests the pages sent
 */
export function serveLibrary(state: LibraryState = {}): LibraryLog {
  const log: LibraryLog = { jobs: [], uploads: [], samples: [], deleted: [] };
  let lessons = state.lessons ?? lessonList();
  server.use(
    http.get("*/api/meta", () => HttpResponse.json(state.meta ?? metaFixture)),
    http.get("*/api/health", () => HttpResponse.json(state.health ?? { status: "ok", version: "1.0.0" })),
    http.get("*/api/lessons", () => HttpResponse.json(lessons)),
    http.get("*/api/lessons/:id", ({ params }) => {
      const detail = state.lesson ?? lessonDetail();
      if (params.id !== detail.lesson.id) {
        return HttpResponse.json(
          { type: "about:blank", title: "not_found", status: 404, code: "not_found", detail: "There is no such lesson." },
          { status: 404, headers: { "Content-Type": "application/problem+json" } },
        );
      }
      return HttpResponse.json(detail);
    }),
    http.delete("*/api/lessons/:id", ({ params }) => {
      log.deleted.push(String(params.id));
      lessons = { ...lessons, items: lessons.items.filter((lesson) => lesson.id !== params.id) };
      return new HttpResponse(null, { status: 204 });
    }),
    http.post("*/api/lessons", async ({ request }) => {
      log.uploads.push(readMultipart(await request.text()));
      return HttpResponse.json(state.upload ?? { items: [] });
    }),
    http.post("*/api/lessons/samples", async ({ request }) => {
      const body = (await request.json()) as { lang: string };
      log.samples.push(body);
      const id = `${body.lang}-photosynthesis`;
      return HttpResponse.json(
        {
          lesson_id: id,
          outcome: {
            file: `${id}.json`,
            status: "added",
            error: null,
            warnings: [],
            lesson: { id, title: "Photosynthesis", lang: body.lang, n_chunks: 5, chars: 4304, source: `${id}.json` },
            index_task: null,
            extract_task: null,
            ocr_pages: null,
          },
        },
        { status: 201 },
      );
    }),
    http.post("*/api/jobs", async ({ request }) => {
      log.jobs.push(await request.json());
      return HttpResponse.json({ job_id: 21, kind: "lesson", request: {} }, { status: 201 });
    }),
  );
  if (state.jobs) {
    const jobs = state.jobs;
    server.use(http.get("*/api/jobs", () => HttpResponse.json(jobs)));
  }
  return log;
}
