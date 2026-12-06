import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from "react";

interface CalmApi {
  /** The element the glyph field keeps clear, or null for none. */
  element: Element | null;
  /** Registers an element (or clears it when it is the registered one and null is passed). */
  register: (element: Element | null, owner: Element | null) => void;
}

const CalmContext = createContext<CalmApi | null>(null);

/**
 * Holds the one calm element of the current page (the composer stage, the sign-in card, the
 * practice page) for the glyph field.
 *
 * @param props.children the app
 * @return the provider
 */
export function CalmProvider({ children }: { children: ReactNode }) {
  const [element, setElement] = useState<Element | null>(null);
  const register = useCallback((next: Element | null, owner: Element | null) => {
    setElement((current) => {
      if (next) {
        return next;
      }
      return current === owner ? null : current;
    });
  }, []);
  const api = useMemo(() => ({ element, register }), [element, register]);
  return <CalmContext.Provider value={api}>{children}</CalmContext.Provider>;
}

/** @return the registered calm element, or null */
export function useCalmElement(): Element | null {
  return useContext(CalmContext)?.element ?? null;
}

/**
 * Wraps the calm part of a page: the glyph field fades its glyphs out in a soft zone around it
 * and ignores clicks inside it. The field measures it again when it resizes and on scroll.
 * Outside a CalmProvider it is a plain wrapper.
 *
 * @param props.className the wrapper's classes
 * @param props.as the wrapper element (default div)
 * @param props.children the content
 * @return the wrapper with data-calm
 */
export function CalmBlock({
  className,
  as: Tag = "div",
  children,
}: {
  className?: string;
  as?: "div" | "section";
  children: ReactNode;
}) {
  const calm = useContext(CalmContext);
  const register = calm?.register;
  const ref = useCallback(
    (node: HTMLElement | null) => {
      if (!register || !node) {
        return undefined;
      }
      register(node, node);
      return () => register(null, node);
    },
    [register],
  );
  return (
    <Tag className={className} data-calm="" ref={ref}>
      {children}
    </Tag>
  );
}
