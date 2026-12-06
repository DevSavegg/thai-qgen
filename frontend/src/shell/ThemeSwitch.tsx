import { useId } from "react";
import { Icon, type IconName } from "../components/Icon";
import { useT } from "../i18n";
import { useThemeMode, type ThemeChoice } from "../theme/ThemeModeProvider";

/**
 * The colour theme switch at the foot of the sidebar: three radios (Auto, Light, Dark) in a
 * pill track, with a visually hidden legend. Arrow keys move between them (native radios).
 *
 * @return the switch
 */
export function ThemeSwitch() {
  const t = useT().common.shell;
  const { choice, setChoice } = useThemeMode();
  const name = useId();
  const options: { value: ThemeChoice; label: string; icon: IconName }[] = [
    { value: "auto", label: t.themeAuto, icon: "auto" },
    { value: "light", label: t.themeLight, icon: "sun" },
    { value: "dark", label: t.themeDark, icon: "moon" },
  ];
  return (
    <fieldset className="theme-switch">
      <legend className="visually-hidden">{t.themeLegend}</legend>
      {options.map((option) => (
        <label key={option.value} className="theme-option" title={option.label}>
          <input
            type="radio"
            name={name}
            value={option.value}
            checked={choice === option.value}
            onChange={() => setChoice(option.value)}
          />
          <Icon name={option.icon} />
          <span>{option.label}</span>
        </label>
      ))}
    </fieldset>
  );
}
