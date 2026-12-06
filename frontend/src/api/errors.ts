import type { ProblemCode } from "./types";

/** One field's message when the server found several. */
export interface FieldProblem {
  field: string;
  detail: string;
}

/**
 * A refused API call: the RFC 9457 problem details the server sent, or a stand-in for a reply
 * that was not problem JSON. `detail` is a sentence for people and is shown verbatim; `field`
 * names the request field at fault, so a form can show the message next to it.
 */
export class ApiError extends Error {
  /** HTTP status. */
  readonly status: number;
  /** Machine-readable kind, or "unknown" for a reply that was not problem JSON. */
  readonly code: ProblemCode | "unknown";
  /** The sentence to show. */
  readonly detail: string;
  /** The request field at fault, or null. */
  readonly field: string | null;
  /** Every field message when there were several. */
  readonly errors: FieldProblem[];
  /** Seconds from Retry-After, or null. */
  readonly retryAfter: number | null;

  /**
   * @param init the problem's parts
   */
  constructor(init: {
    status: number;
    code: ProblemCode | "unknown";
    detail: string;
    field?: string | null;
    errors?: FieldProblem[];
    retryAfter?: number | null;
  }) {
    super(init.detail);
    this.name = "ApiError";
    this.status = init.status;
    this.code = init.code;
    this.detail = init.detail;
    this.field = init.field ?? null;
    this.errors = init.errors ?? [];
    this.retryAfter = init.retryAfter ?? null;
  }

  /**
   * @param field a request field name
   * @return the message for that field, or null when the problem is about another one
   */
  fieldMessage(field: string): string | null {
    if (this.field === field) {
      return this.detail;
    }
    return this.errors.find((item) => item.field === field)?.detail ?? null;
  }
}

/**
 * @param response a non-2xx response
 * @param fallback the sentence to use when the body is not problem JSON
 * @return the ApiError it describes
 */
export async function problemFrom(response: Response, fallback: string): Promise<ApiError> {
  const retry = Number(response.headers.get("Retry-After"));
  const retryAfter = Number.isFinite(retry) && retry > 0 ? retry : null;
  const type = response.headers.get("Content-Type") ?? "";
  if (type.includes("json")) {
    try {
      const body = (await response.clone().json()) as Partial<{
        code: ProblemCode;
        detail: string;
        field: string | null;
        errors: FieldProblem[];
      }>;
      if (body && typeof body.detail === "string") {
        return new ApiError({
          status: response.status,
          code: body.code ?? "unknown",
          detail: body.detail,
          field: body.field ?? null,
          errors: Array.isArray(body.errors) ? body.errors : [],
          retryAfter,
        });
      }
    } catch {
      /* not JSON after all */
    }
  }
  return new ApiError({ status: response.status, code: "unknown", detail: fallback, retryAfter });
}

/**
 * @param error anything a query or mutation threw
 * @return true when it is an ApiError
 */
export function isApiError(error: unknown): error is ApiError {
  return error instanceof ApiError;
}

/**
 * @param error anything a query or mutation threw
 * @param network the sentence for a call that got no reply at all
 * @return the sentence to show: the server's detail, or the network sentence
 */
export function errorText(error: unknown, network: string): string {
  return isApiError(error) ? error.detail : network;
}
