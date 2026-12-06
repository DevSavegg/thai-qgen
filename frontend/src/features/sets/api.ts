import { queryOptions, type QueryClient } from "@tanstack/react-query";
import { api } from "../../api/client";
import { keys } from "../../api/keys";
import type { Item, Scenario, SetView, Share, ShowFilter } from "../../api/types";

/**
 * Queries and cache helpers of the question set page and its edit pages. The client
 * middleware throws an ApiError for every refusal, so each query function returns a body.
 */

/** The filters the set page knows; anything else means all. */
export const FILTERS: readonly ShowFilter[] = ["all", "passed", "failed"];

/**
 * @param value the `show` query value from the address
 * @return the filter it names, or "all"
 */
export function toFilter(value: string | null): ShowFilter {
  return FILTERS.includes(value as ShowFilter) ? (value as ShowFilter) : "all";
}

/**
 * @param value a body openapi-fetch returned for a 2xx reply
 * @return it, typed as present
 */
export function body<T>(value: T | undefined): T {
  return value as T;
}

/**
 * @param id the set id
 * @param show the filter
 * @return everything the set page shows for that filter
 */
export const setViewQuery = (id: number, show: ShowFilter) =>
  queryOptions({
    queryKey: keys.setView(id, show),
    queryFn: async ({ signal }) =>
      body(
        (await api.GET("/api/jobs/{job_id}/view", { params: { path: { job_id: id }, query: { show } }, signal }))
          .data,
      ),
  });

/**
 * @param id the item id
 * @return one question with its set name, for the edit page
 */
export const itemQuery = (id: number) =>
  queryOptions({
    queryKey: keys.item(id),
    queryFn: async ({ signal }) =>
      body((await api.GET("/api/items/{item_id}", { params: { path: { item_id: id } }, signal })).data),
  });

/**
 * @param id the scenario id
 * @return one scenario with its questions' numbers and stems, for the edit page
 */
export const scenarioQuery = (id: number) =>
  queryOptions({
    queryKey: keys.scenario(id),
    queryFn: async ({ signal }) =>
      body((await api.GET("/api/scenarios/{scenario_id}", { params: { path: { scenario_id: id } }, signal })).data),
  });

/**
 * Puts a question the server returned into a set view: in place when it is already in the
 * right list, moved between the shown and deleted lists when its deleted flag changed.
 *
 * @param view a cached set view
 * @param item the question as the server (or an optimistic guess) has it now
 * @return the view with the question in place
 */
export function placeItem(view: SetView, item: Item): SetView {
  const inItems = view.items.some((entry) => entry.item_id === item.item_id);
  const inDeleted = view.deleted.some((entry) => entry.item_id === item.item_id);
  if (!inItems && !inDeleted) {
    return view;
  }
  const replace = (list: Item[]) => list.map((entry) => (entry.item_id === item.item_id ? item : entry));
  if (item.deleted) {
    return inDeleted
      ? { ...view, deleted: replace(view.deleted) }
      : { ...view, items: view.items.filter((entry) => entry.item_id !== item.item_id), deleted: [...view.deleted, item] };
  }
  return inItems
    ? { ...view, items: replace(view.items) }
    : { ...view, deleted: view.deleted.filter((entry) => entry.item_id !== item.item_id), items: [...view.items, item] };
}

/**
 * Writes a question into every cached filter of its set, so the card changes at once.
 *
 * @param client the query client
 * @param jobId the set id
 * @param item the question
 */
export function writeItem(client: QueryClient, jobId: number, item: Item): void {
  client.setQueriesData<SetView>({ queryKey: keys.setViews(jobId) }, (view) => (view ? placeItem(view, item) : view));
}

/**
 * Writes a scenario into every cached filter of its set.
 *
 * @param client the query client
 * @param jobId the set id
 * @param scenario the scenario as the server has it now
 */
export function writeScenario(client: QueryClient, jobId: number, scenario: Scenario): void {
  client.setQueriesData<SetView>({ queryKey: keys.setViews(jobId) }, (view) =>
    view
      ? { ...view, scenarios: view.scenarios.map((entry) => (entry.id === scenario.id ? scenario : entry)) }
      : view,
  );
}

/**
 * Writes the practice-link state into the share cache and every cached filter of its set.
 *
 * @param client the query client
 * @param jobId the set id
 * @param share the new share state
 */
export function writeShare(client: QueryClient, jobId: number, share: Share): void {
  client.setQueryData(keys.share(jobId), share);
  client.setQueriesData<SetView>({ queryKey: keys.setViews(jobId) }, (view) =>
    view ? { ...view, practice: share } : view,
  );
}

/**
 * @param client the query client
 * @param jobId the set id
 * @return a promise that settles once every filter of the set was fetched again
 */
export function refreshSet(client: QueryClient, jobId: number): Promise<void> {
  void client.invalidateQueries({ queryKey: keys.jobsAll() });
  return client.invalidateQueries({ queryKey: keys.setViews(jobId) });
}

/**
 * @param jobId the set id
 * @param format an export format key
 * @param show the filter in effect
 * @return the download address of the questions shown in that format
 */
export function exportHref(jobId: number, format: string, show: ShowFilter): string {
  return `/api/jobs/${jobId}/exports/${format}${show === "all" ? "" : `?show=${show}`}`;
}
