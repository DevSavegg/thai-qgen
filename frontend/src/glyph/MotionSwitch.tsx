import { useT } from "../i18n";
import { useMotion } from "./MotionProvider";

/**
 * The Motion switch in the top right corner of every shell. It stays hidden until the glyph
 * field draws, so it never shows without the field. Under reduced motion it shows off, is
 * marked disabled, says why in its title, and clicks do nothing.
 *
 * @return the switch
 */
export function MotionSwitch() {
  const t = useT().common.motion;
  const { effective, reduced, started, toggle } = useMotion();
  return (
    <button
      type="button"
      role="switch"
      className="motion-switch"
      aria-checked={effective}
      aria-disabled={reduced ? true : undefined}
      title={reduced ? t.reducedTitle : undefined}
      hidden={!started}
      data-quiet=""
      onClick={toggle}
    >
      <span className="switch-track" aria-hidden="true">
        <span className="switch-thumb" />
      </span>
      <span className="switch-label">{t.label}</span>
    </button>
  );
}
