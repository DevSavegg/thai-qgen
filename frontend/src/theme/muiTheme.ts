import { createTheme, type Theme } from "@mui/material/styles";
import { resolveToken, shared, type Scheme } from "./tokens";

/**
 * Builds the MUI theme for one colour scheme from the design tokens. MUI needs concrete colours
 * (it computes tints with alpha()), so the palette holds resolved values, not var(--x). The
 * component overrides make MUI controls look like the app's own: pill buttons, no ripple, no
 * shadows except on menus, popovers and dialogs.
 *
 * @param scheme "light" or "dark"
 * @return the theme
 */
export function createAppTheme(scheme: Scheme): Theme {
  const t = (name: Parameters<typeof resolveToken>[1]) => resolveToken(scheme, name);
  const serif = shared["font-serif"];
  return createTheme({
    palette: {
      mode: scheme,
      primary: { main: t("primary-bg"), dark: t("primary-hover"), contrastText: t("primary-fg") },
      secondary: { main: t("accent"), contrastText: t("on-accent") },
      error: { main: t("bad") },
      warning: { main: t("warn") },
      success: { main: t("ok") },
      info: { main: t("accent") },
      background: { default: t("canvas"), paper: t("surface") },
      text: { primary: t("ink"), secondary: t("muted") },
      divider: t("line"),
      action: { hover: t("surface-2"), selected: t("surface-2") },
    },
    shape: { borderRadius: 10 },
    breakpoints: { values: { xs: 0, sm: 600, md: 900, lg: 1100, xl: 1440 } },
    typography: {
      fontFamily: shared["font-sans"],
      h1: { fontFamily: serif, fontWeight: 450, fontSize: "2rem", lineHeight: 1.2 },
      h2: { fontFamily: serif, fontWeight: 450, fontSize: "1.375rem", lineHeight: 1.3 },
      h3: { fontFamily: serif, fontWeight: 500, fontSize: "1.125rem", lineHeight: 1.35 },
      button: { textTransform: "none", fontWeight: 500, fontSize: "0.9375rem" },
    },
    components: {
      MuiButtonBase: { defaultProps: { disableRipple: true } },
      MuiButton: {
        defaultProps: { disableElevation: true },
        styleOverrides: {
          root: {
            borderRadius: 999,
            minHeight: 40,
            padding: "7px 18px",
            boxShadow: "none",
            border: `1px solid ${t("field-border")}`,
            backgroundImage: "none",
          },
          sizeSmall: { minHeight: 32, padding: "4px 12px" },
          containedPrimary: { minHeight: 44, borderColor: t("primary-bg"), fontWeight: 600 },
        },
      },
      MuiChip: {
        styleOverrides: {
          root: { borderRadius: 999, height: "auto", minHeight: 28, fontWeight: 500, fontSize: "0.8125rem" },
          colorSuccess: { backgroundColor: t("ok-bg"), color: t("ok") },
          colorWarning: { backgroundColor: t("warn-bg"), color: t("warn") },
          colorError: { backgroundColor: t("bad-bg"), color: t("bad") },
        },
      },
      MuiTabs: {
        styleOverrides: {
          root: { minHeight: 0, padding: 4, borderRadius: 999, backgroundColor: t("surface-2") },
          indicator: { display: "none" },
        },
      },
      MuiTab: {
        styleOverrides: {
          root: {
            minHeight: 32,
            borderRadius: 999,
            textTransform: "none",
            "&.Mui-selected": { backgroundColor: t("surface"), color: t("ink"), fontWeight: 600 },
          },
        },
      },
      MuiPopover: {
        styleOverrides: {
          paper: {
            backgroundColor: resolveToken(scheme, "glass-menu"),
            backdropFilter: t("glass-blur"),
            boxShadow: t("shadow-pop"),
            border: `1px solid ${t("line")}`,
          },
        },
      },
      MuiMenu: {
        styleOverrides: {
          paper: { backgroundColor: resolveToken(scheme, "glass-menu"), boxShadow: t("shadow-pop") },
        },
      },
      MuiDialog: {
        styleOverrides: {
          paper: { borderRadius: 10, backgroundColor: t("surface"), backgroundImage: "none", boxShadow: t("shadow-pop") },
        },
      },
      MuiLinearProgress: {
        styleOverrides: {
          root: { height: 8, borderRadius: 999, backgroundColor: t("surface-2") },
          bar: { borderRadius: 999, backgroundColor: t("accent") },
        },
      },
      MuiOutlinedInput: {
        styleOverrides: {
          root: {
            borderRadius: 8,
            backgroundColor: t("surface"),
            "& .MuiOutlinedInput-notchedOutline": { borderColor: t("field-border") },
            "&.Mui-focused .MuiOutlinedInput-notchedOutline": { borderColor: t("accent"), borderWidth: 1 },
          },
        },
      },
      MuiTooltip: {
        styleOverrides: {
          tooltip: { backgroundColor: t("toast-bg"), color: t("toast-fg"), fontSize: "0.8125rem" },
        },
      },
    },
  });
}
