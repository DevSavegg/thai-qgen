import type { RefObject } from "react";
import type { User } from "../api/types";
import { Icon } from "../components/Icon";
import { Wordmark } from "../components/Wordmark";
import { useT } from "../i18n";
import { AccountMenu } from "./AccountMenu";

/**
 * The top bar: the Menu button and the wordmark (both only under 900 px) and the account menu.
 * While the drawer is open it is inert.
 *
 * @param props.user the signed-in user
 * @param props.drawerOpen true while the drawer is open
 * @param props.onMenu opens the drawer
 * @param props.menuButton receives the Menu button, so focus can return to it
 * @return the header
 */
export function TopBar({
  user,
  drawerOpen,
  onMenu,
  menuButton,
}: {
  user: User | null;
  drawerOpen: boolean;
  onMenu: () => void;
  menuButton: RefObject<HTMLButtonElement | null>;
}) {
  const t = useT().common.shell;
  return (
    <header className="topbar" inert={drawerOpen}>
      <button
        ref={menuButton}
        type="button"
        className="button menu-button"
        aria-controls="sidebar"
        aria-expanded={drawerOpen}
        onClick={onMenu}
      >
        <Icon name="menu" />
        <span>{t.menu}</span>
      </button>
      <Wordmark />
      {user ? <AccountMenu user={user} /> : null}
    </header>
  );
}
