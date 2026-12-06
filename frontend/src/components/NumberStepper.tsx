/**
 * A number field with − and + buttons (44 px targets). Typing is allowed; the value is clamped
 * when a button is pressed and on blur.
 *
 * @param props.id the input id (its <label for> lives outside)
 * @param props.value the current value, or NaN while the field is being edited
 * @param props.min the lowest value
 * @param props.max the highest value
 * @param props.onChange called with the new value
 * @param props.lessLabel accessible name of the − button
 * @param props.moreLabel accessible name of the + button
 * @param props.describedBy the id of a hint
 * @param props.name the form field name
 * @return the stepper
 */
export function NumberStepper({
  id,
  value,
  min,
  max,
  onChange,
  lessLabel,
  moreLabel,
  describedBy,
  name,
}: {
  id: string;
  value: number;
  min: number;
  max: number;
  onChange: (value: number) => void;
  lessLabel: string;
  moreLabel: string;
  describedBy?: string;
  name?: string;
}) {
  const clamp = (n: number) => Math.max(min, Math.min(max, Math.round(n)));
  const current = Number.isFinite(value) ? value : min;
  return (
    <div className="stepper">
      <button
        type="button"
        className="stepper-button"
        aria-label={lessLabel}
        disabled={current <= min}
        onClick={() => onChange(clamp(current - 1))}
      >
        −
      </button>
      <input
        type="number"
        id={id}
        name={name}
        min={min}
        max={max}
        inputMode="numeric"
        value={Number.isFinite(value) ? value : ""}
        aria-describedby={describedBy}
        onChange={(event) => onChange(event.currentTarget.value === "" ? Number.NaN : Number(event.currentTarget.value))}
        onBlur={() => onChange(clamp(current))}
      />
      <button
        type="button"
        className="stepper-button"
        aria-label={moreLabel}
        disabled={current >= max}
        onClick={() => onChange(clamp(current + 1))}
      >
        +
      </button>
    </div>
  );
}
