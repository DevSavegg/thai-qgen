import { queryOptions, useMutation, useQueryClient } from "@tanstack/react-query";
import { api } from "./client";
import { keys, type JobListParams, type TaskFilter } from "./keys";
import type {
  InviteCreate,
  NewAccount,
  PasswordChange,
  PasswordReset,
  SessionState,
  SignIn,
  SignedIn,
} from "./types";

/**
 * Shared queries and mutations: session, account, admin, meta, How it works, sets, jobs and
 * tasks. Feature folders add their own with the same client and keys.
 *
 * Every query function returns the parsed body; the client middleware already threw an
 * ApiError for any refusal, so `data` is always set here.
 */

/**
 * @param value a body openapi-fetch returned for a 2xx reply
 * @return it, typed as present
 */
function body<T>(value: T | undefined): T {
  return value as T;
}

/** Who is signed in; public, cached until a sign-in change. */
export const sessionQuery = () =>
  queryOptions({
    queryKey: keys.session(),
    queryFn: async ({ signal }) => body((await api.GET("/api/auth/session", { signal })).data),
    staleTime: Infinity,
  });

/** Composer choices and display labels; static for the life of the server. */
export const metaQuery = () =>
  queryOptions({
    queryKey: keys.meta(),
    queryFn: async ({ signal }) => body((await api.GET("/api/meta", { signal })).data),
    staleTime: Infinity,
  });

/** The nine stages and where-to-tune hints. */
export const howItWorksQuery = () =>
  queryOptions({
    queryKey: keys.howItWorks(),
    queryFn: async ({ signal }) => body((await api.GET("/api/how-it-works", { signal })).data),
    staleTime: Infinity,
  });

/**
 * @param params list options (the sidebar asks for the 5 newest)
 * @return the set list query, newest first
 */
export const jobsQuery = (params: JobListParams = {}) =>
  queryOptions({
    queryKey: keys.jobs(params),
    queryFn: async ({ signal }) =>
      body((await api.GET("/api/jobs", { params: { query: params }, signal })).data),
    refetchOnWindowFocus: true,
  });

/**
 * @param id the set id
 * @return the live status of one set (the stream feeds the same key)
 */
export const jobQuery = (id: number) =>
  queryOptions({
    queryKey: keys.job(id),
    queryFn: async ({ signal }) =>
      body((await api.GET("/api/jobs/{job_id}", { params: { path: { job_id: id } }, signal })).data),
  });

/**
 * @param id the task id
 * @return one worker task
 */
export const taskQuery = (id: number) =>
  queryOptions({
    queryKey: keys.task(id),
    queryFn: async ({ signal }) =>
      body((await api.GET("/api/tasks/{task_id}", { params: { path: { task_id: id } }, signal })).data),
  });

/**
 * @param filter active, kind and set filters
 * @return this space's tasks, oldest first
 */
export const tasksQuery = (filter: TaskFilter = {}) =>
  queryOptions({
    queryKey: keys.tasks(filter),
    queryFn: async ({ signal }) =>
      body((await api.GET("/api/tasks", { params: { query: filter }, signal })).data),
  });

/** The signed-in account. */
export const accountQuery = () =>
  queryOptions({
    queryKey: keys.account(),
    queryFn: async ({ signal }) => body((await api.GET("/api/account", { signal })).data),
  });

/** Every account with today's usage (owner only). */
export const adminUsersQuery = () =>
  queryOptions({
    queryKey: keys.adminUsers(),
    queryFn: async ({ signal }) => body((await api.GET("/api/admin/users", { signal })).data),
  });

/** Invites, newest first (owner only). */
export const adminInvitesQuery = () =>
  queryOptions({
    queryKey: keys.adminInvites(),
    queryFn: async ({ signal }) => body((await api.GET("/api/admin/invites", { signal })).data),
  });

/** Reset links that still work (owner only). */
export const adminResetsQuery = () =>
  queryOptions({
    queryKey: keys.adminResets(),
    queryFn: async ({ signal }) => body((await api.GET("/api/admin/password-resets", { signal })).data),
  });

/** Tester limits (owner only). */
export const adminLimitsQuery = () =>
  queryOptions({
    queryKey: keys.adminLimits(),
    queryFn: async ({ signal }) => body((await api.GET("/api/admin/limits", { signal })).data),
  });

/**
 * @param kind which kind of code the link carries
 * @param code the code from the link
 * @return a query that checks the code (404 invalid_link when unusable)
 */
export const codeCheckQuery = (kind: "setup" | "signup" | "reset", code: string) =>
  queryOptions({
    queryKey: ["codeCheck", kind, code] as const,
    queryFn: async ({ signal }) => {
      const query = { params: { query: { code } }, signal };
      if (kind === "reset") {
        return body((await api.GET("/api/auth/reset", query)).data);
      }
      const check = kind === "setup" ? await api.GET("/api/auth/setup", query) : await api.GET("/api/auth/signup", query);
      return { ...body(check.data), username: null as string | null };
    },
    staleTime: Infinity,
    retry: false,
  });

/**
 * After any sign-in change: the new session goes into the cache and every other cached
 * document (another person's space) is dropped.
 *
 * @return a function that records a fresh sign-in
 */
function useSignedIn() {
  const client = useQueryClient();
  return (result: SignedIn) => {
    client.removeQueries({ predicate: (query) => query.queryKey[0] !== "session" });
    // Signed in at once (guards read it on the next render), then confirmed by a refetch.
    client.setQueryData<SessionState>(keys.session(), (old) =>
      old ? { ...old, signed_in: true, setup_pending: false, user: result.user } : old,
    );
    void client.invalidateQueries({ queryKey: keys.session() });
    return result;
  };
}

/** Signs in with a username and password. */
export function useSignIn() {
  const signedIn = useSignedIn();
  return useMutation({
    mutationFn: async (credentials: SignIn) =>
      body((await api.POST("/api/auth/session", { body: credentials })).data),
    onSuccess: signedIn,
  });
}

/** Creates the owner account from the setup code. */
export function useCreateOwner() {
  const signedIn = useSignedIn();
  return useMutation({
    mutationFn: async (account: NewAccount) => body((await api.POST("/api/auth/setup", { body: account })).data),
    onSuccess: signedIn,
  });
}

/** Creates a tester account from an invite. */
export function useSignUp() {
  const signedIn = useSignedIn();
  return useMutation({
    mutationFn: async (account: NewAccount) => body((await api.POST("/api/auth/signup", { body: account })).data),
    onSuccess: signedIn,
  });
}

/** Sets a new password from a reset code. */
export function useResetPassword() {
  const signedIn = useSignedIn();
  return useMutation({
    mutationFn: async (reset: PasswordReset) => body((await api.POST("/api/auth/reset", { body: reset })).data),
    onSuccess: signedIn,
  });
}

/** Signs this browser out and forgets every cached document. */
export function useSignOut() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async () => {
      await api.DELETE("/api/auth/session");
    },
    onSuccess: () => {
      client.removeQueries({ predicate: (query) => query.queryKey[0] !== "session" });
      client.setQueryData<SessionState>(keys.session(), (old) => (old ? { ...old, signed_in: false, user: null } : old));
      void client.invalidateQueries({ queryKey: keys.session() });
    },
  });
}

/** Changes the password; other browsers are signed out. */
export function useChangePassword() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: async (change: PasswordChange) => {
      await api.PUT("/api/account/password", { body: change });
    },
    onSuccess: () => client.invalidateQueries({ queryKey: keys.account() }),
  });
}

/**
 * @return the owner's mutations on people, invites and reset links; each refreshes the admin
 *         lists it changes
 */
export function useAdminActions() {
  const client = useQueryClient();
  const refresh = () => client.invalidateQueries({ queryKey: ["admin"] });
  return {
    createInvite: useMutation({
      mutationFn: async (invite: InviteCreate) => body((await api.POST("/api/admin/invites", { body: invite })).data),
      onSuccess: refresh,
    }),
    revokeInvite: useMutation({
      mutationFn: async (id: number) =>
        body((await api.DELETE("/api/admin/invites/{invite_id}", { params: { path: { invite_id: id } } })).data),
      onSuccess: refresh,
    }),
    setDisabled: useMutation({
      mutationFn: async ({ id, disabled }: { id: number; disabled: boolean }) =>
        body(
          (await api.PATCH("/api/admin/users/{user_id}", { params: { path: { user_id: id } }, body: { disabled } }))
            .data,
        ),
      onSuccess: refresh,
    }),
    createReset: useMutation({
      mutationFn: async (id: number) =>
        body(
          (await api.POST("/api/admin/users/{user_id}/password-resets", { params: { path: { user_id: id } } })).data,
        ),
      onSuccess: refresh,
    }),
    unlock: useMutation({
      mutationFn: async (id: number) =>
        body((await api.DELETE("/api/admin/users/{user_id}/lock", { params: { path: { user_id: id } } })).data),
      onSuccess: refresh,
    }),
  };
}
