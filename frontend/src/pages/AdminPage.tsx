import { useQuery } from "@tanstack/react-query";
import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router";
import { errorText } from "../api/errors";
import {
  adminInvitesQuery,
  adminLimitsQuery,
  adminResetsQuery,
  adminUsersQuery,
  useAdminActions,
} from "../api/queries";
import type { AdminUser, Invite, LimitRow, PendingReset } from "../api/types";
import { Chip } from "../components/Chip";
import { useConfirm } from "../components/ConfirmDialog";
import { CopyField } from "../components/CopyField";
import { DataTable, type Column } from "../components/DataTable";
import { FormField } from "../components/FormField";
import { Icon } from "../components/Icon";
import { Notice } from "../components/Notice";
import { PageHead } from "../components/PageHead";
import { PageLoading } from "../components/PageLoading";
import { RowCard, RowList } from "../components/RowCard";
import { Day } from "../components/Time";
import { useT } from "../i18n";
import { localTime, number } from "../lib/format";
import { useDocumentTitle } from "../lib/useDocumentTitle";

/** Default and range of "Works for (days)". */
const INVITE_DAYS = { initial: 7, min: 1, max: 30 };

/** What was just made, shown at the top with its link. */
type Made = { kind: "invite"; invite: Invite } | { kind: "reset"; reset: PendingReset };

/**
 * Admin (owner only): invite testers, see invites and people with today's usage,
 * disable or enable testers, make reset links, unlock accounts, and read the tester limits.
 * Links are passed on by hand; nothing is emailed.
 *
 * @return the page
 */
export function AdminPage() {
  const t = useT().common;
  const a = t.admin;
  useDocumentTitle(a.title);
  const users = useQuery(adminUsersQuery());
  const invites = useQuery(adminInvitesQuery());
  const resets = useQuery(adminResetsQuery());
  const limits = useQuery(adminLimitsQuery());
  const actions = useAdminActions();
  const confirm = useConfirm();
  const id = useId();
  const [note, setNote] = useState("");
  const [days, setDays] = useState(String(INVITE_DAYS.initial));
  const [made, setMade] = useState<Made | null>(null);
  const [failure, setFailure] = useState<unknown>(null);
  const madeBox = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (made) {
      madeBox.current?.focus();
    }
  }, [made]);

  /**
   * Runs one admin action, keeping its refusal for the error notice.
   *
   * @param work the mutation call
   * @return its result, or null after a refusal
   */
  async function run<T>(work: () => Promise<T>): Promise<T | null> {
    setFailure(null);
    try {
      return await work();
    } catch (error) {
      setFailure(error);
      return null;
    }
  }

  const createInvite = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const invite = await run(() =>
      actions.createInvite.mutateAsync({ note: note.trim() || null, days: Number(days) || INVITE_DAYS.initial }),
    );
    if (invite) {
      setNote("");
      setDays(String(INVITE_DAYS.initial));
      setMade({ kind: "invite", invite });
    }
  };

  const revoke = async (invite: Invite) => {
    if (await confirm(a.revokeConfirm, { confirmLabel: a.revoke, danger: true })) {
      await run(() => actions.revokeInvite.mutateAsync(invite.id));
    }
  };

  const setDisabled = async (row: AdminUser, disabled: boolean) => {
    if (disabled && !(await confirm(a.disableConfirm(row.user.username), { confirmLabel: a.disable, danger: true }))) {
      return;
    }
    await run(() => actions.setDisabled.mutateAsync({ id: row.user.id, disabled }));
  };

  const makeReset = async (row: AdminUser) => {
    const reset = await run(() => actions.createReset.mutateAsync(row.user.id));
    if (reset) {
      setMade({ kind: "reset", reset });
    }
  };

  const loadError = users.error ?? invites.error ?? resets.error ?? limits.error;

  return (
    <>
      <PageHead title={a.title} lede={a.lede} />
      {failure ? <Notice kind="error">{errorText(failure, t.errors.network)}</Notice> : null}
      {loadError ? <Notice kind="error">{errorText(loadError, t.errors.network)}</Notice> : null}
      {made ? (
        <div ref={madeBox} tabIndex={-1} className="made">
          {made.kind === "invite" ? (
            <>
              <Notice kind="ok">
                <p>
                  <strong>{a.inviteMadeStrong}</strong>
                  {a.inviteMade(localTime(made.invite.expires_at))}
                </p>
              </Notice>
              {made.invite.link ? <CopyField value={made.invite.link} label={a.inviteLinkLabel} /> : null}
            </>
          ) : (
            <>
              <Notice kind="ok">
                <p>
                  <strong>{a.resetMadeStrong}</strong>
                  {a.resetMade(made.reset.username)}
                </p>
              </Notice>
              <CopyField value={made.reset.link} label={a.resetLinkLabel(made.reset.username)} />
            </>
          )}
        </div>
      ) : null}

      <section aria-labelledby={`${id}-invite`}>
        <h2 className="section-title" id={`${id}-invite`}>
          {a.inviteTitle}
        </h2>
        <p className="muted">{a.inviteText}</p>
        <form className="invite-form" onSubmit={createInvite}>
          <FormField
            id={`${id}-note`}
            label={
              <>
                {a.noteLabel}
                <span className="muted">{a.optional}</span>
              </>
            }
            name="note"
            type="text"
            maxLength={200}
            autoComplete="off"
            value={note}
            onChange={(event) => setNote(event.target.value)}
          />
          <FormField
            id={`${id}-days`}
            label={a.daysLabel}
            name="days"
            type="number"
            min={INVITE_DAYS.min}
            max={INVITE_DAYS.max}
            required
            value={days}
            onChange={(event) => setDays(event.target.value)}
          />
          <div className="field">
            <button type="submit" className="button primary" disabled={actions.createInvite.isPending}>
              <Icon name="plus" />
              <span>{a.createInvite}</span>
            </button>
          </div>
        </form>
      </section>

      {invites.data?.items.length ? (
        <section aria-labelledby={`${id}-invites`}>
          <h2 className="section-title" id={`${id}-invites`}>
            {a.invitesTitle}
          </h2>
          <RowList>
            {invites.data.items.map((invite) => (
              <InviteRow key={invite.id} invite={invite} onRevoke={() => revoke(invite)} />
            ))}
          </RowList>
        </section>
      ) : null}

      <section aria-labelledby={`${id}-people`}>
        <h2 className="section-title" id={`${id}-people`}>
          {a.peopleTitle}
        </h2>
        {users.isPending ? <PageLoading /> : null}
        {users.data ? (
          <PeopleTable
            rows={users.data.items}
            onDisable={(row, disabled) => setDisabled(row, disabled)}
            onReset={makeReset}
            onUnlock={(row) => run(() => actions.unlock.mutateAsync(row.user.id))}
          />
        ) : null}
      </section>

      {resets.data?.items.length ? (
        <section aria-labelledby={`${id}-resets`}>
          <h2 className="section-title" id={`${id}-resets`}>
            {a.resetsTitle}
          </h2>
          <RowList>
            {resets.data.items.map((reset) => (
              <RowCard key={reset.user_id} title={reset.username} meta={a.resetWorksUntil(localTime(reset.expires_at))}>
                <CopyField value={reset.link} label={a.resetLinkLabel(reset.username)} />
              </RowCard>
            ))}
          </RowList>
        </section>
      ) : null}

      <section aria-labelledby={`${id}-limits`}>
        <h2 className="section-title" id={`${id}-limits`}>
          {a.limitsTitle}
        </h2>
        <p className="muted">{a.limitsText}</p>
        {limits.data ? <LimitsTable rows={limits.data.items} /> : null}
      </section>
    </>
  );
}

/**
 * @param props.invite one invite
 * @param props.onRevoke revokes it (after a confirmation)
 * @return its row card: name, status chip, times, and for an unused one its link and Revoke
 */
function InviteRow({ invite, onRevoke }: { invite: Invite; onRevoke: () => void }) {
  const a = useT().common.admin;
  const name = invite.note || a.inviteName(invite.id);
  const status = a.inviteStatus;
  const chip =
    invite.status === "unused" ? (
      <Chip tone="busy">{status.unused}</Chip>
    ) : invite.status === "used" ? (
      <Chip tone="ok">{status.used(invite.used_by ?? "")}</Chip>
    ) : invite.status === "expired" ? (
      <Chip tone="plain">{status.expired}</Chip>
    ) : (
      <Chip tone="plain">{status.revoked}</Chip>
    );
  const meta =
    a.made(localTime(invite.created_at)) +
    (invite.status === "used" && invite.used_at
      ? a.usedAt(localTime(invite.used_at))
      : invite.status === "unused"
        ? a.worksUntil(localTime(invite.expires_at))
        : "");
  const open = invite.status === "unused" && invite.link;
  return (
    <RowCard
      title={name}
      badge={chip}
      meta={meta}
      actions={
        open ? (
          <button type="button" className="button quiet" onClick={onRevoke}>
            {a.revoke}
          </button>
        ) : null
      }
    >
      {open && invite.link ? <CopyField value={invite.link} label={a.inviteLinkFor(invite.note || String(invite.id))} /> : null}
    </RowCard>
  );
}

/**
 * @param props.rows every account with today's usage
 * @param props.onDisable disables (true) or enables (false) a tester
 * @param props.onReset makes a reset link for a tester
 * @param props.onUnlock clears a sign-in lock
 * @return the People table
 */
function PeopleTable({
  rows,
  onDisable,
  onReset,
  onUnlock,
}: {
  rows: AdminUser[];
  onDisable: (row: AdminUser, disabled: boolean) => void;
  onReset: (row: AdminUser) => void;
  onUnlock: (row: AdminUser) => void;
}) {
  const a = useT().common.admin;
  const c = a.columns;
  const columns: Column<AdminUser>[] = [
    {
      header: c.name,
      cell: (row) => (
        <span className="person-name" id={`user-${row.user.id}`}>
          {row.user.username}
        </span>
      ),
    },
    { header: c.made, cell: (row) => <Day value={row.user.created_at} /> },
    { header: c.lastSeen, cell: (row) => (row.user.last_seen_at ? localTime(row.user.last_seen_at) : a.never) },
    { header: c.lessons, numeric: true, cell: (row) => number(row.lessons) },
    { header: c.setsToday, numeric: true, cell: (row) => number(row.jobs_today) },
    { header: c.ocrToday, numeric: true, cell: (row) => number(row.ocr_today) },
    { header: c.status, cell: (row) => <PersonStatus row={row} /> },
    {
      header: c.actions,
      cell: (row) =>
        row.status === "owner" ? (
          <div className="row-actions">
            <Link className="text-button" to="/account">
              {a.changeOwnPassword}
            </Link>
          </div>
        ) : (
          <div className="row-actions">
            {row.status === "disabled" ? (
              <button type="button" className="text-button" onClick={() => onDisable(row, false)}>
                {a.enable}
              </button>
            ) : (
              <button type="button" className="text-button" onClick={() => onDisable(row, true)}>
                {a.disable}
              </button>
            )}
            <button type="button" className="text-button" onClick={() => onReset(row)}>
              {a.resetPassword}
            </button>
            {row.status === "locked" ? (
              <button type="button" className="text-button" onClick={() => onUnlock(row)}>
                {a.unlock}
              </button>
            ) : null}
          </div>
        ),
    },
  ];
  return <DataTable className="people" columns={columns} rows={rows} rowKey={(row) => row.user.id} />;
}

/**
 * @param props.row one account
 * @return its status chip: Owner, Disabled, Locked until {time} or Active
 */
function PersonStatus({ row }: { row: AdminUser }) {
  const s = useT().common.admin.personStatus;
  switch (row.status) {
    case "owner":
      return (
        <Chip tone="plain" symbol="user">
          {s.owner}
        </Chip>
      );
    case "disabled":
      return <Chip tone="bad">{s.disabled}</Chip>;
    case "locked":
      return (
        <Chip tone="warn" symbol="lock">
          {s.locked(localTime(row.locked_until))}
        </Chip>
      );
    default:
      return <Chip tone="ok">{s.active}</Chip>;
  }
}

/**
 * @param props.rows the tester limits
 * @return the Limit | Now | Variable table
 */
function LimitsTable({ rows }: { rows: LimitRow[] }) {
  const c = useT().common.admin.limitColumns;
  const columns: Column<LimitRow>[] = [
    { header: c.limit, cell: (row) => row.label },
    { header: c.now, cell: (row) => row.display },
    { header: c.variable, cell: (row) => <code>{row.variable}</code> },
  ];
  return <DataTable columns={columns} rows={rows} rowKey={(row) => row.key} />;
}
