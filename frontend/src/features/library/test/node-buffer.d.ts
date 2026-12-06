/**
 * The one export of Node's buffer module the upload tests use. The app's type settings leave
 * out Node's types, so this declares just Node's File, typed as the DOM File it stands in for.
 */
declare module "node:buffer" {
  export const File: typeof globalThis.File;
}
