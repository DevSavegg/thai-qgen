import { StyledEngineProvider, ThemeProvider } from "@mui/material/styles";
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { readStored, writeStored } from "../lib/storage";
import { createAppTheme } from "./muiTheme";
import type { Scheme } from "./tokens";

/** What the theme switch offers: follow the system, or force one scheme. */
export type ThemeChoice = "auto" | "light" | "dark";

/** localStorage key of the theme choice (public/theme-init.js reads the same key). */
export const THEME_KEY = "qgen-theme";

/** The CustomEvent dispatched on document after the choice changes (the glyph field recolours). */
export const THEME_EVENT = "qgen:theme";

const DARK_QUERY = "(prefers-color-scheme: dark)";

interface ThemeMode {
  /** The stored choice. */
  choice: ThemeChoice;
  /** The scheme in effect after resolving auto against the system setting. */
  scheme: Scheme;
  /** Stores a new choice and applies it at once. */
  setChoice: (choice: ThemeChoice) => void;
}

const ThemeModeContext = createContext<ThemeMode | null>(null);

/**
 * @return the stored theme choice, auto when none or when the value is unknown
 */
export function storedChoice(): ThemeChoice {
  const value = readStored(THEME_KEY);
  return value === "light" || value === "dark" ? value : "auto";
}

/**
 * @param choice the choice to apply to <html>: data-theme for light and dark, none for auto
 */
export function applyChoice(choice: ThemeChoice): void {
  const root = document.documentElement;
  if (choice === "light" || choice === "dark") {
    root.setAttribute("data-theme", choice);
  } else {
    root.removeAttribute("data-theme");
  }
}

/**
 * @return true when the system asks for a dark scheme
 */
function systemDark(): boolean {
  return typeof window.matchMedia === "function" && window.matchMedia(DARK_QUERY).matches;
}

/**
 * Owns the colour theme: the auto, light or dark choice (kept in localStorage), the
 * data-theme attribute on <html>, and the MUI theme built for the scheme in effect. MUI's
 * Emotion styles are wrapped in @layer mui so the layer order in index.css holds.
 *
 * @param props.children the app
 * @return the providers
 */
export function ThemeModeProvider({ children }: { children: ReactNode }) {
  const [choice, setChoiceState] = useState<ThemeChoice>(storedChoice);
  const [dark, setDark] = useState<boolean>(systemDark);

  useEffect(() => {
    if (typeof window.matchMedia !== "function") {
      return undefined;
    }
    const query = window.matchMedia(DARK_QUERY);
    const onChange = () => setDark(query.matches);
    query.addEventListener("change", onChange);
    return () => query.removeEventListener("change", onChange);
  }, []);

  const setChoice = useCallback((next: ThemeChoice) => {
    writeStored(THEME_KEY, next);
    applyChoice(next);
    setChoiceState(next);
    document.dispatchEvent(new CustomEvent(THEME_EVENT));
  }, []);

  const scheme: Scheme = choice === "auto" ? (dark ? "dark" : "light") : choice;
  const theme = useMemo(() => createAppTheme(scheme), [scheme]);
  const value = useMemo(() => ({ choice, scheme, setChoice }), [choice, scheme, setChoice]);

  return (
    <ThemeModeContext.Provider value={value}>
      <StyledEngineProvider enableCssLayer>
        <ThemeProvider theme={theme}>{children}</ThemeProvider>
      </StyledEngineProvider>
    </ThemeModeContext.Provider>
  );
}

/**
 * @return the theme choice, the scheme in effect and the setter
 * @throws Error outside ThemeModeProvider
 */
export function useThemeMode(): ThemeMode {
  const value = useContext(ThemeModeContext);
  if (!value) {
    throw new Error("useThemeMode needs a ThemeModeProvider.");
  }
  return value;
}
