import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { keys } from "../api/keys";
import type { JobStatus } from "../api/types";
import { jobStatus } from "../test/fixtures/jobs";
import { server } from "../test/msw/server";
import { setHidden } from "../test/visibility";
import { isLive, useJobStream } from "./useJobStream";

/** A stand-in EventSource the test drives by hand. */
class FakeEventSource {
  static readonly CONNECTING = 0;
  static readonly OPEN = 1;
  static readonly CLOSED = 2;
  static instances: FakeEventSource[] = [];
  readonly url: string;
  readyState = FakeEventSource.OPEN;
  onmessage: ((event: MessageEvent<string>) => void) | null = null;
  onerror: ((event: Event) => void) | null = null;
  private named = new Map<string, Array<() => void>>();

  /** @param url the stream URL */
  constructor(url: string) {
    this.url = url;
    FakeEventSource.instances.push(this);
  }

  /**
   * @param type the event name
   * @param listener its handler
   */
  addEventListener(type: string, listener: () => void): void {
    this.named.set(type, [...(this.named.get(type) ?? []), listener]);
  }

  close(): void {
    this.readyState = FakeEventSource.CLOSED;
  }

  /** @param job a status the server sends */
  send(job: JobStatus): void {
    this.onmessage?.(new MessageEvent("message", { data: JSON.stringify(job) }));
  }

  /** Fires a transport error. */
  fail(): void {
    this.onerror?.(new Event("error"));
  }

  /** @param type a named event, e.g. "gone" */
  emit(type: string): void {
    for (const listener of this.named.get(type) ?? []) {
      listener();
    }
  }
}

/**
 * @param client the query client
 * @return a wrapper that provides it
 */
function wrapper(client: QueryClient) {
  return function Wrapper({ children }: { children: ReactNode }) {
    return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
  };
}

/** @return a query client with the running set already cached */
function clientWithRunningJob(): QueryClient {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, staleTime: Infinity } } });
  client.setQueryData(keys.job(12), jobStatus());
  return client;
}

describe("useJobStream", () => {
  beforeEach(() => {
    FakeEventSource.instances = [];
    vi.stubGlobal("EventSource", FakeEventSource);
    setHidden(false);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    setHidden(false);
  });

  it("knows which states are live", () => {
    expect(isLive(jobStatus())).toBe(true);
    expect(isLive(jobStatus({ status: "done" }))).toBe(false);
    expect(isLive(jobStatus({ status: "done", reroll: { running: true } as JobStatus["reroll"] }))).toBe(true);
  });

  it("writes each message to the cache and closes on a terminal status", async () => {
    const client = clientWithRunningJob();
    const invalidate = vi.spyOn(client, "invalidateQueries");
    const { result } = renderHook(() => useJobStream(12), { wrapper: wrapper(client) });
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const source = FakeEventSource.instances[0];
    expect(source.url).toBe("/api/jobs/12/events");
    expect(result.current.mode).toBe("sse");

    act(() => source.send(jobStatus({ progress: 0.6, items: 5, passed: 4 })));
    expect(client.getQueryData<JobStatus>(keys.job(12))?.progress).toBe(0.6);
    expect(invalidate).toHaveBeenCalledWith({ queryKey: keys.jobsAll() });

    act(() => source.send(jobStatus({ status: "done", progress: 1, items: 10, passed: 9 })));
    expect(source.readyState).toBe(FakeEventSource.CLOSED);
    await waitFor(() => expect(result.current.mode).toBe("idle"));
    expect(FakeEventSource.instances).toHaveLength(1);
  });

  it("closes and refreshes when the set is gone", async () => {
    const client = clientWithRunningJob();
    const invalidate = vi.spyOn(client, "invalidateQueries");
    renderHook(() => useJobStream(12), { wrapper: wrapper(client) });
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const source = FakeEventSource.instances[0];
    act(() => source.emit("gone"));
    expect(source.readyState).toBe(FakeEventSource.CLOSED);
    expect(invalidate).toHaveBeenCalledWith({ queryKey: keys.job(12) });
  });

  it("closes while the tab is hidden and reopens after fetching once", async () => {
    let fetched = 0;
    server.use(
      http.get("*/api/jobs/12", () => {
        fetched += 1;
        return HttpResponse.json(jobStatus());
      }),
    );
    const client = clientWithRunningJob();
    renderHook(() => useJobStream(12), { wrapper: wrapper(client) });
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    act(() => setHidden(true));
    await waitFor(() => expect(FakeEventSource.instances[0].readyState).toBe(FakeEventSource.CLOSED));
    act(() => setHidden(false));
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(2));
    expect(fetched).toBe(1);
  });

  it("polls instead after 3 errors before any message, and asks for the session again", async () => {
    const client = clientWithRunningJob();
    const refetch = vi.spyOn(client, "refetchQueries");
    const { result } = renderHook(() => useJobStream(12), { wrapper: wrapper(client) });
    await waitFor(() => expect(FakeEventSource.instances).toHaveLength(1));
    const source = FakeEventSource.instances[0];
    act(() => {
      source.fail();
      source.fail();
    });
    expect(result.current.mode).toBe("sse");
    act(() => source.fail());
    expect(source.readyState).toBe(FakeEventSource.CLOSED);
    await waitFor(() => expect(result.current.mode).toBe("poll"));
    expect(refetch).toHaveBeenCalledWith({ queryKey: keys.session() });
  });
});
