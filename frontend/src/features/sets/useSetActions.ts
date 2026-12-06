import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../../api/client";
import { errorText } from "../../api/errors";
import { keys } from "../../api/keys";
import type { Item, JobStatus, Scenario, SetView, Task } from "../../api/types";
import { useConfirm } from "../../components/ConfirmDialog";
import { useToast } from "../../components/Toasts";
import { useT } from "../../i18n";
import { useTaskWatch } from "../../lib/useTaskWatch";
import { body, refreshSet, writeItem, writeScenario } from "./api";
import { editBodyOf } from "./text";

/** What the set page's cards and panels can ask for. */
export interface SetActions {
  /** Item ids with a request on its way (their cards show busy at once). */
  busyItems: ReadonlySet<number>;
  /** Scenario ids with a request on its way. */
  busyScenarios: ReadonlySet<number>;
  /** True while a reroll start request is on its way. */
  startingReroll: boolean;
  /** True while a reroll stop request is on its way. */
  stoppingReroll: boolean;
  regenerate: (item: Item) => void;
  remove: (item: Item) => void;
  restore: (item: Item) => void;
  keep: (item: Item) => void;
  unkeep: (item: Item) => void;
  revert: (item: Item) => void;
  rerollItem: (item: Item) => void;
  rerollAll: () => void;
  stopReroll: () => void;
  regenerateScenario: (scenario: Scenario) => void;
}

/**
 * @param id an element id
 * @return true when the element was there and took focus
 */
function focusId(id: string): boolean {
  const element = document.getElementById(id);
  if (!element) {
    return false;
  }
  element.focus({ preventScroll: true });
  return true;
}

/**
 * @param value a count or a list from a task result
 * @return the count
 */
function count(value: unknown): number {
  if (typeof value === "number") {
    return value;
  }
  return Array.isArray(value) ? value.length : 0;
}

/** The question's state a card needs while it leaves the list optimistically. */
const DELETED_ACTIONS: Item["actions"] = {
  edit: false,
  regenerate: false,
  delete: false,
  restore: true,
  revert: false,
  keep: false,
  unkeep: false,
  reroll: false,
};

/**
 * Every action of the set page: the request, the card's change at once
 * (the returned question is written into every cached filter, then the set is fetched again),
 * the toast with Undo where one applies, and focus. Rewrites and re-checks are watched until
 * they finish; their result becomes a toast. Reroll tries are left to the reroll panel.
 *
 * @param jobId the set id
 * @param view the set view on screen, or undefined while loading
 * @return the actions and which cards wait for a reply
 */
export function useSetActions(jobId: number, view: SetView | undefined): SetActions {
  const t = useT().sets;
  const network = useT().common.errors.network;
  const client = useQueryClient();
  const { toast } = useToast();
  const confirm = useConfirm();
  const latest = useRef(view);
  const [busyItems, setBusyItems] = useState<ReadonlySet<number>>(new Set());
  const [busyScenarios, setBusyScenarios] = useState<ReadonlySet<number>>(new Set());
  const [started, setStarted] = useState<number[]>([]);
  const [startingReroll, setStartingReroll] = useState(false);
  const [stoppingReroll, setStoppingReroll] = useState(false);

  useEffect(() => {
    if (view) {
      latest.current = view;
    }
  }, [view]);

  const failed = useCallback((error: unknown) => toast(t.toasts.failedAction(errorText(error, network))), [toast, t, network]);

  const mark = (set: typeof setBusyItems, id: number, on: boolean) =>
    set((current) => {
      const next = new Set(current);
      if (on) {
        next.add(id);
      } else {
        next.delete(id);
      }
      return next;
    });

  const watch = useCallback((task: Task | null) => {
    if (task && task.active) {
      setStarted((ids) => (ids.includes(task.id) ? ids : [...ids, task.id]));
    }
  }, []);

  // Tasks to follow: the ones started here, and every rewrite or re-check the set view shows
  // (for example the re-check an edit queued before the page opened). Reroll tries are not.
  const viewTasks = useMemo(() => {
    if (!view) {
      return [];
    }
    const ids: number[] = [];
    for (const entry of [...view.items, ...view.deleted, ...view.scenarios]) {
      if (entry.task && entry.task.active && !entry.task.reroll) {
        ids.push(entry.task.id);
      }
    }
    return ids;
  }, [view]);
  const watched = useMemo(() => [...new Set([...started, ...viewTasks])].sort((a, b) => a - b), [started, viewTasks]);

  const itemNumber = (target: string): { id: number; number: number } | null => {
    const id = Number(target);
    const current = latest.current;
    const found = current ? [...current.items, ...current.deleted].find((item) => item.item_id === id) : undefined;
    return found ? { id, number: found.number } : null;
  };

  const scenarioNumber = (target: string): { id: number; number: number } | null => {
    const id = Number(target);
    const found = latest.current?.scenarios.find((scenario) => scenario.id === id);
    return found ? { id, number: found.number } : null;
  };

  const finished = (task: Task) => {
    if (task.reroll || task.status === "cancelled") {
      return;
    }
    const result = (task.result ?? {}) as Record<string, unknown>;
    const error = task.error ?? task.message;
    let message: string | null = null;
    let focus: string | null = null;
    if (task.kind === "regenerate" || task.kind === "recheck") {
      const found = itemNumber(task.target);
      if (!found) {
        return;
      }
      const n = found.number;
      focus = `item-${found.id}`;
      const verdict = result.passed ? t.toasts.passes : t.toasts.needsReview;
      if (task.kind === "regenerate") {
        message =
          task.status === "failed"
            ? t.toasts.regenerateFailed(n, error)
            : !result.changed
              ? t.toasts.regenerateUnchanged(n)
              : t.toasts.regenerated(n) + verdict;
      } else {
        message =
          task.status === "failed"
            ? t.toasts.recheckFailed(n, error)
            : !result.changed
              ? t.toasts.recheckUnchanged(n)
              : t.toasts.rechecked(n) + verdict;
      }
    } else if (task.kind === "scenario-regenerate" || task.kind === "scenario-recheck") {
      const found = scenarioNumber(task.target);
      if (!found) {
        return;
      }
      const n = found.number;
      focus = `scenario-${found.id}`;
      const errors = Array.isArray(result.errors) ? (result.errors as unknown[]).map(String) : [];
      message =
        task.status === "failed"
          ? t.toasts.scenarioFailed(n, error)
          : !result.changed
            ? t.toasts.scenarioUnchanged(n, errors[errors.length - 1] ?? "")
            : t.toasts.scenarioDone(n, count(result.passed), count(result.questions));
    }
    if (message === null) {
      return;
    }
    const text = message;
    void refreshSet(client, jobId).then(() => {
      toast(text);
      if (focus) {
        focusId(focus);
      }
    });
  };

  useTaskWatch(watched, { onFailed: () => undefined, onFinished: finished });

  /**
   * Runs one item request: on success the returned question replaces the card and the set is
   * fetched again; on failure the set is fetched again and a toast says why.
   */
  const itemRequest = async (
    item: Item,
    request: () => Promise<{ item: Item; task: Task | null }>,
    after: (result: { item: Item; task: Task | null }) => void,
  ) => {
    mark(setBusyItems, item.item_id, true);
    try {
      const result = await request();
      writeItem(client, jobId, result.item);
      watch(result.task);
      mark(setBusyItems, item.item_id, false);
      await refreshSet(client, jobId);
      after(result);
    } catch (error) {
      mark(setBusyItems, item.item_id, false);
      void refreshSet(client, jobId);
      failed(error);
    }
  };

  const path = (item: Item) => ({ params: { path: { item_id: item.item_id } } });

  const restore = (item: Item) =>
    void itemRequest(
      item,
      async () => body((await api.POST("/api/items/{item_id}/restore", path(item))).data),
      (result) => {
        toast(t.toasts.restored(result.item.number));
        focusId(`item-${item.item_id}`);
      },
    );

  const unkeep = (item: Item) =>
    void itemRequest(
      item,
      async () => body((await api.DELETE("/api/items/{item_id}/keep", path(item))).data),
      (result) => toast(t.toasts.unkept(result.item.number)),
    );

  const keep = (item: Item) =>
    void itemRequest(
      item,
      async () => body((await api.PUT("/api/items/{item_id}/keep", path(item))).data),
      (result) => toast(t.toasts.kept(result.item.number), { label: t.toasts.undo, run: () => unkeep(result.item) }),
    );

  const remove = (item: Item) => {
    const shown = latest.current?.items ?? [];
    const at = shown.findIndex((entry) => entry.item_id === item.item_id);
    const neighbour = at >= 0 ? (shown[at + 1] ?? shown[at - 1] ?? null) : null;
    const number = item.number;
    // The card leaves the list at once; a refusal puts it back with the refetch.
    writeItem(client, jobId, { ...item, deleted: true, task: null, actions: DELETED_ACTIONS });
    window.setTimeout(() => {
      if (!(neighbour && focusId(`item-${neighbour.item_id}`))) {
        document.querySelector<HTMLElement>(".tabs a")?.focus();
      }
    }, 0);
    void itemRequest(
      item,
      async () => body((await api.DELETE("/api/items/{item_id}", path(item))).data),
      (result) => toast(t.toasts.deleted(number), { label: t.toasts.undo, run: () => restore(result.item) }),
    );
  };

  const regenerate = (item: Item) =>
    void itemRequest(
      item,
      async () => body((await api.POST("/api/items/{item_id}/regenerations", path(item))).data),
      () => undefined,
    );

  const putEditBack = async (item: Item, edit: ReturnType<typeof editBodyOf>) => {
    mark(setBusyItems, item.item_id, true);
    try {
      const result = body((await api.PATCH("/api/items/{item_id}", { ...path(item), body: edit })).data);
      writeItem(client, jobId, result.item);
      watch(result.task);
      toast(t.toasts.editBack(result.item.number));
    } catch (error) {
      toast(t.toasts.editBackFailed(errorText(error, network)));
    } finally {
      mark(setBusyItems, item.item_id, false);
      void refreshSet(client, jobId);
    }
  };

  const revert = (item: Item) => {
    const shownVersion = editBodyOf(item);
    void itemRequest(
      item,
      async () => body((await api.POST("/api/items/{item_id}/revert", path(item))).data),
      (result) =>
        toast(t.toasts.reverted(result.item.number), {
          label: t.toasts.undo,
          run: () => void putEditBack(result.item, shownVersion),
        }),
    );
  };

  /** Starts (or joins) a reroll, then follows the set live again. */
  const startReroll = async (items: number[] | null) => {
    setStartingReroll(true);
    for (const id of items ?? []) {
      mark(setBusyItems, id, true);
    }
    try {
      const options = { params: { path: { job_id: jobId } }, ...(items ? { body: { items } } : {}) };
      const state = body((await api.POST("/api/jobs/{job_id}/reroll", options)).data);
      client.setQueryData<JobStatus>(keys.job(jobId), (job) => (job ? { ...job, reroll: state.reroll } : job));
      void client.invalidateQueries({ queryKey: keys.job(jobId) });
      await refreshSet(client, jobId);
    } catch (error) {
      toast(t.toasts.rerollFailed(errorText(error, network)));
    } finally {
      setStartingReroll(false);
      for (const id of items ?? []) {
        mark(setBusyItems, id, false);
      }
    }
  };

  const stopReroll = async () => {
    setStoppingReroll(true);
    try {
      const state = body((await api.DELETE("/api/jobs/{job_id}/reroll", { params: { path: { job_id: jobId } } })).data);
      client.setQueryData<JobStatus>(keys.job(jobId), (job) => (job ? { ...job, reroll: state.reroll } : job));
      client.setQueriesData<SetView>({ queryKey: keys.setViews(jobId) }, (current) =>
        current ? { ...current, reroll: state.reroll } : current,
      );
    } catch (error) {
      toast(t.toasts.stopFailed(errorText(error, network)));
    } finally {
      setStoppingReroll(false);
    }
  };

  const regenerateScenario = async (scenario: Scenario) => {
    const ok = await confirm(t.scenario.regenerateConfirm(scenario.n_items), { confirmLabel: t.scenario.regenerateOk });
    if (!ok) {
      return;
    }
    mark(setBusyScenarios, scenario.id, true);
    try {
      const result = body(
        (
          await api.POST("/api/scenarios/{scenario_id}/regenerations", {
            params: { path: { scenario_id: scenario.id } },
          })
        ).data,
      );
      writeScenario(client, jobId, result.scenario);
      watch(result.task);
      await refreshSet(client, jobId);
    } catch (error) {
      failed(error);
    } finally {
      mark(setBusyScenarios, scenario.id, false);
    }
  };

  return {
    busyItems,
    busyScenarios,
    startingReroll,
    stoppingReroll,
    regenerate,
    remove,
    restore,
    keep,
    unkeep,
    revert,
    rerollItem: (item) => void startReroll([item.item_id]),
    rerollAll: () => void startReroll(null),
    stopReroll: () => void stopReroll(),
    regenerateScenario: (scenario) => void regenerateScenario(scenario),
  };
}
