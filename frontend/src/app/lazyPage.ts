import type { ComponentType } from "react";

/**
 * @param load imports a page module
 * @param name the page component's export name
 * @return a route `lazy` function: the page's code is a separate chunk, loaded on first visit
 */
export function lazyPage<Name extends string>(
  load: () => Promise<Record<Name, ComponentType>>,
  name: Name,
): () => Promise<{ Component: ComponentType }> {
  return async () => ({ Component: (await load())[name] });
}
