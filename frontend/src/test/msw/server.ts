import { setupServer } from "msw/node";
import { handlers } from "./handlers";

/**
 * The mock API for component tests: the shared handlers (session, account, admin, sets,
 * tasks). Feature folders add theirs from features/<name>/test/handlers.ts here.
 */
export const server = setupServer(...handlers);
