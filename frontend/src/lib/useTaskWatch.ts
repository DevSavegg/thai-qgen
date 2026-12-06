import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import { keys } from "../api/keys";
import type { Task } from "../api/types";
import { useToast } from "../components/Toasts";
import { usePoll } from "./usePoll";

/** Task states that never change again. */
const FINISHED: ReadonlySet<Task["status"]> = new Set(["done", "failed", "cancelled"]);

/**
 * @param task a task
 * @return true once it is done, failed or cancelled
 */
export function isFinished(task: Task): boolean {
  return FINISHED.has(task.status);
}

/** Options of useTaskWatch. */
export interface TaskWatchOptions {
  /** Called for a task that failed; the default shows its error as a toast. */
  onFailed?: (task: Task) => void;
  /** Called for each task that finished, after the caches were refreshed. */
  onFinished?: (task: Task) => void;
}

/**
 * Watches worker tasks (PDF reading, indexing, card regeneration) with back-off polling
 * (usePoll) until each is done, failed or cancelled. A finished task refreshes the queries it
 * owns: the lessons list, the lesson pages and its set's view. A failed task shows its error
 * as a toast unless onFailed says otherwise. The lessons and lesson pages use it; the set page
 * follows job.tasks from the stream instead.
 *
 * @param taskIds the tasks to watch (new ids start watching; finished ones drop out)
 * @param options failure and finish callbacks
 * @return the latest state of each watched task, by id
 */
export function useTaskWatch(taskIds: readonly number[], options: TaskWatchOptions = {}): Record<number, Task> {
  const client = useQueryClient();
  const { toast } = useToast();
  const [tasks, setTasks] = useState<Record<number, Task>>({});
  const pending = useRef(new Set<number>());
  const seen = useRef(new Set<number>());
  const callbacks = useRef(options);
  const key = taskIds.join(",");

  useEffect(() => {
    callbacks.current = options;
  });

  useEffect(() => {
    for (const id of taskIds) {
      if (!seen.current.has(id)) {
        seen.current.add(id);
        pending.current.add(id);
      }
    }
    // taskIds is read through its joined key, so a new array with the same ids changes nothing.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  const finish = useCallback(
    (task: Task) => {
      void client.invalidateQueries({ queryKey: keys.lessons() });
      void client.invalidateQueries({ queryKey: ["lesson"] });
      if (task.job_id !== null) {
        void client.invalidateQueries({ queryKey: keys.setViews(task.job_id) });
      }
      if (task.status === "failed") {
        if (callbacks.current.onFailed) {
          callbacks.current.onFailed(task);
        } else {
          toast(task.error ?? task.message);
        }
      }
      callbacks.current.onFinished?.(task);
    },
    [client, toast],
  );

  usePoll(
    async () => {
      const ids = [...pending.current];
      if (!ids.length) {
        return false;
      }
      const results = await Promise.all(
        ids.map(async (id) => {
          const { data } = await api.GET("/api/tasks/{task_id}", { params: { path: { task_id: id } } });
          return data as Task;
        }),
      );
      let changed = false;
      for (const task of results) {
        client.setQueryData(keys.task(task.id), task);
        if (isFinished(task)) {
          pending.current.delete(task.id);
          finish(task);
          changed = true;
        }
      }
      setTasks((current) => {
        const next = { ...current };
        for (const task of results) {
          next[task.id] = task;
        }
        return next;
      });
      if (!pending.current.size) {
        return false;
      }
      return changed ? "changed" : true;
    },
    { active: key !== "", restartKey: key },
  );

  return tasks;
}
