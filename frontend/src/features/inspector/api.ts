import { queryOptions } from "@tanstack/react-query";
import { api } from "../../api/client";
import { keys } from "../../api/keys";
import type { components } from "../../api/types";

/** The per-set How it works document. */
export type Inspector = components["schemas"]["Inspector"];
/** One stage row of a trace. */
export type StageRow = components["schemas"]["StageRow"];
/** A trace: one job's or one lesson job's stages. */
export type StageGroup = components["schemas"]["StageGroup"];
/** One check's pass counts in the three columns. */
export type InspectorCheckRow = components["schemas"]["InspectorCheckRow"];
/** Pass counts of one check. */
export type CheckCount = components["schemas"]["CheckCount"];
/** A stored question that fails a check now. */
export type FailingItem = components["schemas"]["FailingItem"];
/** One generation call with its messages and reply. */
export type Call = components["schemas"]["Call"];
/** One attempt at one slot. */
export type Attempt = components["schemas"]["Attempt"];
/** Planned against requested shares of one Bloom's level or difficulty. */
export type MixRow = components["schemas"]["MixRow"];
/** One lesson job: plan, ranking, calls and attempts. */
export type InspectorLesson = components["schemas"]["InspectorLesson"];
/** A topic set's library search. */
export type Retrieval = components["schemas"]["Retrieval"];
/** One regeneration or re-check of a question. */
export type HistoryEntry = components["schemas"]["HistoryEntry"];
/** The where-to-tune hint of one check. */
export type TuneHint = components["schemas"]["TuneHint"];
/** One of the pipeline's stages. */
export type PlanStage = components["schemas"]["PlanStage"];

/**
 * @param id the set id
 * @return the set's How it works document (summary, stages, checks, retrieval, calls, history)
 */
export const inspectorQuery = (id: number) =>
  queryOptions({
    queryKey: keys.inspector(id),
    queryFn: async ({ signal }) =>
      (await api.GET("/api/jobs/{job_id}/inspector", { params: { path: { job_id: id } }, signal })).data as Inspector,
    retry: false,
  });
