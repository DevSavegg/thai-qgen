import { useQuery } from "@tanstack/react-query";
import { Chip } from "../../../components/Chip";
import { useT } from "../../../i18n";
import { inferenceQuery } from "../api";

/**
 * A small line saying where the models run: "Models: local", "Models: remote" or "Models:
 * unreachable", from the inference status in GET /api/health. Servers that do not report one
 * show nothing.
 *
 * @return the indicator, or nothing
 */
export function ModelStatus() {
  const t = useT().library.composer.models;
  const { data } = useQuery(inferenceQuery());
  if (!data) {
    return null;
  }
  const state = data.reachable ? data.backend : "unreachable";
  const title = state === "local" ? t.localTitle : state === "remote" ? t.remoteTitle : t.unreachableTitle;
  return (
    <p className="model-status" title={title}>
      <Chip tone={state === "unreachable" ? "bad" : "plain"} symbol={state === "unreachable" ? "alert" : null}>
        {`${t.label}: ${t[state]}`}
      </Chip>
    </p>
  );
}
