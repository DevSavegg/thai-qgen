/**
 * The app's mark: an accent tile with a magnifier, drawn with the theme's own colours.
 *
 * @return the 28 px mark, hidden from assistive technology (the wordmark names the app)
 */
export function Mark() {
  return (
    <svg className="mark" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <rect className="mark-tile" x="1" y="1" width="30" height="30" rx="9" />
      <circle className="mark-line" cx="15" cy="15" r="7.2" />
      <path className="mark-line" d="M18.6 18.4l5.2 5.4" />
    </svg>
  );
}
