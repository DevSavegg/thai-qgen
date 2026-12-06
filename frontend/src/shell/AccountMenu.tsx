import { Link, useNavigate } from "react-router";
import { useSignOut } from "../api/queries";
import type { User } from "../api/types";
import { Icon } from "../components/Icon";
import { MenuButton } from "../components/MenuButton";
import { useToast } from "../components/Toasts";
import { errorText } from "../api/errors";
import { useT } from "../i18n";

/**
 * The account menu in the top bar: the username in a quiet pill; the panel says
 * who is signed in and links to Account, Admin (owner only) and Sign out.
 *
 * @param props.user the signed-in user
 * @return the menu
 */
export function AccountMenu({ user }: { user: User }) {
  const t = useT().common;
  const s = t.shell;
  const signOut = useSignOut();
  const navigate = useNavigate();
  const { toast } = useToast();

  const leave = async () => {
    try {
      await signOut.mutateAsync();
      navigate("/login", { replace: true });
    } catch (error) {
      toast(errorText(error, t.errors.network));
    }
  };

  return (
    <MenuButton
      className="menu account-menu"
      buttonClassName="account-button"
      button={
        <>
          <Icon name="user" />
          <span className="visually-hidden">{s.accountPrefix}</span>
          <span className="account-name">{user.username}</span>
          <Icon name="down" />
        </>
      }
    >
      <p className="menu-note">
        {s.signedInAs}
        <strong>{user.username}</strong>
        {user.is_owner ? s.ownerSuffix : null}
      </p>
      <ul className="menu-list">
        <li>
          <Link className="menu-item" to="/account">
            <span className="menu-name">{s.accountItem}</span>
            <span className="menu-hint">{s.accountHint}</span>
          </Link>
        </li>
        {user.is_owner ? (
          <li>
            <Link className="menu-item" to="/admin">
              <span className="menu-name">{s.adminItem}</span>
              <span className="menu-hint">{s.adminHint}</span>
            </Link>
          </li>
        ) : null}
        <li>
          <button type="button" className="menu-item" onClick={leave} disabled={signOut.isPending}>
            <span className="menu-name">{s.signOut}</span>
          </button>
        </li>
      </ul>
    </MenuButton>
  );
}
