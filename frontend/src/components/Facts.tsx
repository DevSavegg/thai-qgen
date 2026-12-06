import { Fragment, type ReactNode } from "react";

/** One fact: what it is and its value. */
export interface Fact {
  term: ReactNode;
  value: ReactNode;
  lang?: string | null;
}

/**
 * @param props.facts the facts in order
 * @return a two-column definition list (one column on narrow screens)
 */
export function Facts({ facts }: { facts: Fact[] }) {
  return (
    <dl className="facts">
      {facts.map((fact, index) => (
        <Fragment key={index}>
          <dt>{fact.term}</dt>
          <dd lang={fact.lang ?? undefined}>{fact.value}</dd>
        </Fragment>
      ))}
    </dl>
  );
}
