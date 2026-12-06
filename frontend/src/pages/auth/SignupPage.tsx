import { NewAccountPage } from "./NewAccountPage";

/**
 * /signup?code=: makes a tester account from an invite link.
 *
 * @return the page
 */
export function SignupPage() {
  return <NewAccountPage kind="signup" />;
}
