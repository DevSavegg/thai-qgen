import { errorText } from "../../../api/errors";
import type { Lang } from "../../../api/types";
import { Icon } from "../../../components/Icon";
import { useToast } from "../../../components/Toasts";
import { useT } from "../../../i18n";
import { useAddSample } from "../api";

/**
 * Buttons that add the bundled sample lesson, one per language that ships with the app.
 *
 * @param props.samples the languages with a sample lesson
 * @param props.languages language names from meta
 * @param props.onAdded called with the sample lesson's id once it is in the library
 * @return the buttons, or nothing when no sample ships
 */
export function SampleButtons({
  samples,
  languages,
  onAdded,
}: {
  samples: Lang[];
  languages: Record<string, string>;
  onAdded: (lessonId: string) => void;
}) {
  const t = useT();
  const add = useAddSample();
  const { toast } = useToast();
  if (!samples.length) {
    return null;
  }
  return (
    <div className="samples">
      {samples.map((lang) => (
        <button
          key={lang}
          type="button"
          className="button"
          disabled={add.isPending}
          onClick={() =>
            add.mutate(lang, {
              onSuccess: (result) => onAdded(result.lesson_id),
              onError: (error) => toast(errorText(error, t.common.errors.network)),
            })
          }
        >
          <Icon name="book" />
          <span>{t.library.uploads.sample(languages[lang] ?? lang)}</span>
        </button>
      ))}
    </div>
  );
}
