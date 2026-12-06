import { useId, useMemo } from "react";
import { Link } from "react-router";
import type { Task } from "../../../api/types";
import { Chip } from "../../../components/Chip";
import { Icon } from "../../../components/Icon";
import { ProgressBar } from "../../../components/ProgressBar";
import { useT } from "../../../i18n";
import { useTaskWatch, type TaskWatchOptions } from "../../../lib/useTaskWatch";
import { lessonIdOf } from "../api";

/**
 * Follows the PDFs being read in the background: every active extract task the lesson list
 * names, plus the ones an upload just started. Each is polled with back-off until it finishes
 * (useTaskWatch), which refreshes the lesson list.
 *
 * @param listed the extract tasks of the lesson list (active, and recently finished)
 * @param started extract task ids from uploads on this page
 * @param options what to do when one fails or finishes
 * @return every known extract task in its latest state, oldest first
 */
export function useExtractTasks(listed: Task[], started: number[], options: TaskWatchOptions = {}): Task[] {
  const watched = useMemo(
    () => [...new Set([...listed.filter((task) => task.active).map((task) => task.id), ...started])],
    [listed, started],
  );
  const latest = useTaskWatch(watched, options);
  return useMemo(() => {
    const byId = new Map<number, Task>();
    for (const task of listed) {
      byId.set(task.id, task);
    }
    for (const task of Object.values(latest)) {
      const known = byId.get(task.id);
      // A refreshed list may already hold a newer state than the last poll.
      if (!known || known.active) {
        byId.set(task.id, task);
      }
    }
    return [...byId.values()].sort((a, b) => a.id - b.id);
  }, [listed, latest]);
}

/**
 * One task row: active (progress bar and message), failed (error and a hint) or done (a link
 * to the new lesson and the task's message).
 *
 * @param props.task the extract task
 * @return the row
 */
function TaskRow({ task }: { task: Task }) {
  const t = useT().library.uploads;
  if (task.active) {
    return (
      <li className="task-row">
        <span className="task-name">
          <Icon name="file" />
          <strong>{task.target}</strong>
        </span>
        <ProgressBar value={task.progress} label={t.readingLabel(task.target)} />
        <span className="task-message">{task.message}</span>
      </li>
    );
  }
  if (task.status === "failed" || task.status === "cancelled") {
    return (
      <li className="task-row failed">
        <Chip tone="bad">{t.taskFailed}</Chip> <strong>{task.target}</strong>: {task.error ?? task.message}
        {t.taskFailedHint}
      </li>
    );
  }
  const lessonId = lessonIdOf(task);
  return (
    <li className="task-row done">
      <Chip tone="ok">{t.taskDone}</Chip> <strong>{task.target}</strong>{" "}
      {lessonId ? <Link to={`/lessons/${encodeURIComponent(lessonId)}`}>{lessonId}</Link> : null}: {task.message}
    </li>
  );
}

/**
 * The "Reading PDFs" list.
 *
 * @param props.tasks extract tasks, oldest first
 * @param props.showDone true on the lessons page, which also lists the PDFs that were read
 * @return the section, or nothing when there is no task to show
 */
export function ReadingPdfs({ tasks, showDone }: { tasks: Task[]; showDone: boolean }) {
  const t = useT().library.uploads;
  const titleId = useId();
  const shown = tasks.filter((task) => task.active || task.status !== "done" || showDone);
  if (!shown.length) {
    return null;
  }
  return (
    <section className="task-list" aria-labelledby={titleId}>
      <h2 className="small-title" id={titleId}>
        {t.readingTitle}
      </h2>
      <ul>
        {shown.map((task) => (
          <TaskRow key={task.id} task={task} />
        ))}
      </ul>
    </section>
  );
}
