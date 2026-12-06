import { useId, useRef, useState, type DragEvent, type FormEvent } from "react";
import { errorText } from "../../../api/errors";
import type { Choice, Meta, UploadResult } from "../../../api/types";
import { Disclosure } from "../../../components/Disclosure";
import { FieldHint } from "../../../components/FieldHint";
import { Icon } from "../../../components/Icon";
import { Spinner } from "../../../components/Spinner";
import { useT } from "../../../i18n";
import { useUploadLessons } from "../api";
import { outcomeWords } from "./outcomes";

/** How PDFs are read: auto, always or never by OCR. */
type OcrMode = Meta["default_ocr"];

/** Shared settings of both drop zone kinds. */
interface ZoneProps {
  /** The file types the server reads, e.g. [".pdf", ".docx"]. */
  accept: string[];
  /** The upload limit in MB. */
  maxMb: number;
}

/**
 * @param files the chosen files
 * @return their names joined for a sentence
 */
function namesOf(files: File[]): string {
  return files.map((file) => file.name).join(", ");
}

/**
 * Tracks drag-over with an enter/leave depth counter, so moving over a child element does not
 * flicker the highlight.
 *
 * @param onFiles called with the dropped files
 * @return the drop handlers and whether files are over the zone
 */
function useDrop(onFiles: (files: File[]) => void) {
  const depth = useRef(0);
  const [over, setOver] = useState(false);
  const hasFiles = (event: DragEvent) => Array.from(event.dataTransfer?.types ?? []).includes("Files");
  return {
    over,
    handlers: {
      onDragEnter: (event: DragEvent) => {
        if (!hasFiles(event)) {
          return;
        }
        event.preventDefault();
        depth.current += 1;
        setOver(true);
      },
      onDragOver: (event: DragEvent) => {
        if (hasFiles(event)) {
          event.preventDefault();
        }
      },
      onDragLeave: () => {
        depth.current = Math.max(0, depth.current - 1);
        if (depth.current === 0) {
          setOver(false);
        }
      },
      onDrop: (event: DragEvent) => {
        event.preventDefault();
        depth.current = 0;
        setOver(false);
        const files = Array.from(event.dataTransfer?.files ?? []);
        if (files.length) {
          onFiles(files);
        }
      },
    },
  };
}

/**
 * The label of a drop zone: the upload icon, "Drop lesson files here or choose files" and the
 * size hint. The whole row is the file input's label, so pressing it opens the file picker.
 *
 * @param props.inputId the file input's id
 * @param props.maxMb the upload limit in MB
 * @return the label
 */
function ZoneLabel({ inputId, maxMb }: { inputId: string; maxMb: number }) {
  const t = useT().library.uploads;
  return (
    <label className="dropzone-label" htmlFor={inputId}>
      <Icon name="upload" />
      <span className="dropzone-text">
        <strong>{t.dropStrong}</strong>
        {t.dropOr}
        <span className="link-like">{t.choose}</span>
      </span>
      <FieldHint>{t.dropHint(maxMb)}</FieldHint>
    </label>
  );
}

/**
 * The composer's drop zone (auto mode): files upload as soon as they are dropped
 * or chosen, the status line says what happened to each, and the caller picks the new lessons.
 *
 * @param props.accept the file types the server reads
 * @param props.maxMb the upload limit in MB
 * @param props.onUploaded called with the outcomes of a finished upload
 * @return the drop zone
 */
export function AutoDropZone({ accept, maxMb, onUploaded }: ZoneProps & { onUploaded: (result: UploadResult) => void }) {
  const t = useT();
  const u = t.library.uploads;
  const inputId = useId();
  const input = useRef<HTMLInputElement>(null);
  const upload = useUploadLessons();
  const [status, setStatus] = useState("");

  const send = (files: File[]) => {
    if (!files.length || upload.isPending) {
      return;
    }
    setStatus(u.reading(namesOf(files)));
    upload.mutate(
      { files },
      {
        onSuccess: (result) => {
          setStatus(result.items.map((outcome) => outcomeWords(outcome, u)).join(" "));
          onUploaded(result);
        },
        onError: (error) => setStatus(u.couldNotAdd(errorText(error, t.common.errors.network))),
        onSettled: () => {
          if (input.current) {
            input.current.value = "";
          }
        },
      },
    );
  };
  const drop = useDrop(send);

  return (
    <div
      className={`dropzone${drop.over ? " is-over" : ""}${upload.isPending ? " is-busy" : ""}`}
      aria-busy={upload.isPending || undefined}
      {...drop.handlers}
    >
      <input
        ref={input}
        id={inputId}
        className="file-input"
        type="file"
        name="files"
        multiple
        accept={accept.join(",")}
        onChange={(event) => send(Array.from(event.currentTarget.files ?? []))}
      />
      <ZoneLabel inputId={inputId} maxMb={maxMb} />
      <p className="dropzone-status" aria-live="polite">
        {upload.isPending ? <Spinner /> : null}
        {status}
      </p>
    </div>
  );
}

/**
 * The lessons page's drop zone (form mode): dropped or chosen files wait until
 * "Add to lessons" is pressed, with a choice of how PDFs are read.
 *
 * @param props.accept the file types the server reads
 * @param props.maxMb the upload limit in MB
 * @param props.ocrChoices the OCR choices from meta
 * @param props.defaultOcr the default OCR choice
 * @param props.ocrModel the OCR model's name
 * @param props.onUploaded called with the outcomes of a finished upload
 * @param props.onRefused called with the sentence to show when the upload was refused
 * @return the drop zone form
 */
export function FormDropZone({
  accept,
  maxMb,
  ocrChoices,
  defaultOcr,
  ocrModel,
  onUploaded,
  onRefused,
}: ZoneProps & {
  ocrChoices: Choice[];
  defaultOcr: OcrMode;
  ocrModel: string;
  onUploaded: (result: UploadResult) => void;
  onRefused: (message: string) => void;
}) {
  const t = useT();
  const u = t.library.uploads;
  const inputId = useId();
  const input = useRef<HTMLInputElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const upload = useUploadLessons();
  const [files, setFiles] = useState<File[]>([]);
  const [ocr, setOcr] = useState<OcrMode>(defaultOcr);
  const [status, setStatus] = useState("");

  const take = (chosen: File[], focus: boolean) => {
    setFiles(chosen);
    setStatus(chosen.length ? u.ready(namesOf(chosen), chosen.length) : "");
    if (focus) {
      button.current?.focus();
    }
  };
  const drop = useDrop((dropped) => take(dropped, true));

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!files.length) {
      onRefused(u.chooseFirst);
      return;
    }
    setStatus(u.reading(namesOf(files)));
    upload.mutate(
      { files, ocr },
      {
        onSuccess: (result) => {
          setFiles([]);
          setStatus("");
          if (input.current) {
            input.current.value = "";
          }
          onUploaded(result);
        },
        onError: (error) => {
          setStatus("");
          onRefused(errorText(error, t.common.errors.network));
        },
      },
    );
  };

  return (
    <form
      className={`dropzone${drop.over ? " is-over" : ""}${upload.isPending ? " is-busy" : ""}`}
      aria-busy={upload.isPending || undefined}
      onSubmit={submit}
      {...drop.handlers}
    >
      <input
        ref={input}
        id={inputId}
        className="file-input"
        type="file"
        name="files"
        multiple
        accept={accept.join(",")}
        onChange={(event) => take(Array.from(event.currentTarget.files ?? []), false)}
      />
      <ZoneLabel inputId={inputId} maxMb={maxMb} />
      <Disclosure label={u.ocrToggle} className="dropzone-options">
        <fieldset className="radio-list">
          <legend className="visually-hidden">{u.ocrLegend}</legend>
          {ocrChoices.map((choice) => (
            <label className="radio-row" key={choice.key}>
              <input
                type="radio"
                name="ocr"
                value={choice.key}
                checked={ocr === choice.key}
                onChange={() => setOcr(choice.key as OcrMode)}
              />
              <span>
                <span className="radio-name">{choice.label}</span>
                {choice.hint ? <span className="field-hint">{choice.hint}</span> : null}
              </span>
            </label>
          ))}
        </fieldset>
        <FieldHint>{u.ocrHint(ocrModel)}</FieldHint>
      </Disclosure>
      <p className="dropzone-status" aria-live="polite">
        {upload.isPending ? <Spinner /> : null}
        {status}
      </p>
      <button ref={button} type="submit" className="button primary dropzone-submit" disabled={upload.isPending}>
        <Icon name="upload" />
        <span>{u.addButton}</span>
      </button>
    </form>
  );
}
