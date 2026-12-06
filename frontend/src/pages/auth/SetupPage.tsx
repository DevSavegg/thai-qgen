import { NewAccountPage } from "./NewAccountPage";

/**
 * /setup?code=: makes the owner's account with the one-time code from the server's log.
 *
 * @return the page
 */
export function SetupPage() {
  return <NewAccountPage kind="setup" />;
}
