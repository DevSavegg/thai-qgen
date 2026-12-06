import { queryOptions, useMutation, useQueryClient } from "@tanstack/react-query";
import { api } from "../../api/client";
import { keys } from "../../api/keys";
import type { Health, JobCreate, JobState, Lang, Task } from "../../api/types";

/**
 * Queries and mutations of the composer, the lessons pages and the set list. They use the
 * shared client and query keys, so the shell's caches (Recent sets, lessons) stay in step.
 */

/**
 * @param value a body openapi-fetch returned for a 2xx reply
 * @return it, typed as present (the client middleware threw for any refusal)
 */
function body<T>(value: T | undefined): T {
  return value as T;
}

/** Lessons newest first, PDFs being read, sample languages and the upload limit. */
export const lessonsQuery = () =>
  queryOptions({
    queryKey: keys.lessons(),
    queryFn: async ({ signal }) => body((await api.GET("/api/lessons", { signal })).data),
  });

/**
 * @param id the lesson id
 * @return one lesson with its sections, page record and sets
 */
export const lessonQuery = (id: string) =>
  queryOptions({
    queryKey: keys.lesson(id),
    queryFn: async ({ signal }) =>
      body((await api.GET("/api/lessons/{lesson_id}", { params: { path: { lesson_id: id } }, signal })).data),
    retry: false,
  });

/** Options of the set list. */
export interface SetListFilter {
  limit?: number;
  status?: JobState[];
}

/**
 * @param filter how many rows and which statuses
 * @return the set list query, newest first; it shares the ['jobs'] prefix with the sidebar
 */
export const setListQuery = (filter: SetListFilter = {}) =>
  queryOptions({
    queryKey: [...keys.jobsAll(), filter] as const,
    queryFn: async ({ signal }) => body((await api.GET("/api/jobs", { params: { query: filter }, signal })).data),
    refetchOnWindowFocus: true,
  });

/** Where model calls go and whether the server reaches them, as GET /api/health reports it. */
export type InferenceStatus = NonNullable<Health["inference"]>;

/** Where the models run, for the composer's indicator; checked again on window focus. */
export const inferenceQuery = () =>
  queryOptions({
    queryKey: ["health"] as const,
    queryFn: async ({ signal }): Promise<InferenceStatus | null> =>
      (await api.GET("/api/health", { signal })).data?.inference ?? null,
    staleTime: 60_000,
    refetchOnWindowFocus: true,
    retry: false,
  });

/**
 * @param task a finished extract task
 * @return the id of the lesson it added, or null
 */
export function lessonIdOf(task: Task): string | null {
  const result = task.result as { lesson_id?: unknown } | null;
  return result && typeof result.lesson_id === "string" ? result.lesson_id : null;
}

/** Uploads lesson files; each gets its own outcome. Refreshes the lesson list. */
export function useUploadLessons() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async ({ files, ocr }: { files: File[]; ocr?: "auto" | "always" | "never" }) => {
      const form = new FormData();
      for (const file of files) {
        form.append("files", file, file.name);
      }
      if (ocr) {
        form.append("ocr", ocr);
      }
      const reply = await api.POST("/api/lessons", {
        // The contract types the multipart parts; the body itself goes out as FormData.
        body: form as unknown as { files: string[] },
        bodySerializer: (value) => value as unknown as FormData,
      });
      return body(reply.data);
    },
    onSettled: () => client.invalidateQueries({ queryKey: keys.lessons() }),
  });
}

/** Adds the bundled sample lesson in one language. */
export function useAddSample() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async (lang: Lang) => body((await api.POST("/api/lessons/samples", { body: { lang } })).data),
    onSettled: () => client.invalidateQueries({ queryKey: keys.lessons() }),
  });
}

/** Deletes a lesson; its finished sets stay. */
export function useDeleteLesson() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async (id: string) => {
      await api.DELETE("/api/lessons/{lesson_id}", { params: { path: { lesson_id: id } } });
      return id;
    },
    onSuccess: (id) => {
      client.removeQueries({ queryKey: keys.lesson(id) });
      void client.invalidateQueries({ queryKey: keys.lessons() });
      void client.invalidateQueries({ queryKey: keys.jobsAll() });
    },
  });
}

/** Queues a new question set from the composer's choices. */
export function useCreateJob() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async (spec: JobCreate) => body((await api.POST("/api/jobs", { body: spec })).data),
    onSuccess: () => client.invalidateQueries({ queryKey: keys.jobsAll() }),
  });
}
