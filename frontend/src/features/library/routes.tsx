import type { RouteObject } from "react-router";
import { lazyPage } from "../../app/lazyPage";

/**
 * Routes of the composer, the lessons pages and the set list, inside the signed-in app shell.
 * Each page is a separate chunk, loaded on first visit. `/jobs/new` is a static segment, so it
 * wins over the set page's `/jobs/:jobId`.
 */
export const libraryRoutes: RouteObject[] = [
  { index: true, lazy: lazyPage(() => import("./composer/ComposerPage"), "ComposerPage") },
  { path: "jobs/new", lazy: lazyPage(() => import("./composer/ComposerPage"), "ComposerPage") },
  { path: "lessons", lazy: lazyPage(() => import("./lessons/LessonsPage"), "LessonsPage") },
  { path: "lessons/:lessonId", lazy: lazyPage(() => import("./lesson/LessonPage"), "LessonPage") },
  { path: "jobs", lazy: lazyPage(() => import("./sets-list/SetsListPage"), "SetsListPage") },
];
