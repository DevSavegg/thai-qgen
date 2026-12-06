import { useId, type ReactNode } from "react";

/** One choice of a segmented control. */
export interface Segment<Value extends string> {
  value: Value;
  label: ReactNode;
  hint?: ReactNode;
  disabled?: boolean;
}

/**
 * Real radio buttons drawn as a segmented control; arrow keys move between them natively.
 *
 * @param props.name the radio group name
 * @param props.legend the group's label
 * @param props.legendHidden true to keep the legend for screen readers only
 * @param props.options the choices
 * @param props.value the chosen value
 * @param props.onChange called with the new value
 * @param props.className variant classes, e.g. "stack-narrow" or "grid-narrow"
 * @return a fieldset with the control
 */
export function SegmentedControl<Value extends string>({
  name,
  legend,
  legendHidden = false,
  options,
  value,
  onChange,
  className,
}: {
  name: string;
  legend: ReactNode;
  legendHidden?: boolean;
  options: Segment<Value>[];
  value: Value;
  onChange: (value: Value) => void;
  className?: string;
}) {
  const id = useId();
  return (
    <fieldset className="field">
      <legend className={legendHidden ? "visually-hidden" : "field-label"}>{legend}</legend>
      <div className={`segmented${className ? ` ${className}` : ""}`}>
        {options.map((option) => (
          <label className="segment" key={option.value}>
            <input
              type="radio"
              name={`${name}-${id}`}
              value={option.value}
              checked={option.value === value}
              disabled={option.disabled}
              onChange={() => onChange(option.value)}
            />
            <span className="segment-body">
              <span className="segment-name">{option.label}</span>
              {option.hint ? <span className="segment-hint">{option.hint}</span> : null}
            </span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}
