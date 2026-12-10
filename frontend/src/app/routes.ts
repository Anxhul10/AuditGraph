/** Hash-based routes ("#/findings/F-1"). No router dependency is needed for six pages. */

export type Route =
  | { page: "overview" }
  | { page: "findings" }
  | { page: "finding"; findingId: string }
  | { page: "graph" }
  | { page: "cases" }
  | { page: "case"; caseId: string; findingId: string | null };

export const DEFAULT_ROUTE: Route = { page: "overview" };

function decode(part: string): string | null {
  try {
    const value = decodeURIComponent(part);
    return value.trim() ? value : null;
  } catch {
    return null;
  }
}

/** Parses a location hash; anything unknown or malformed yields ``null``. */
export function parseRoute(hash: string): Route | null {
  const path = hash.replace(/^#\/?/, "");
  const [section = "", id, ...rest] = path.split("/");
  if (section === "" || section === "overview") {
    return id === undefined ? { page: "overview" } : null;
  }
  if (section === "graph" || section === "cases" || section === "findings") {
    if (id === undefined) {
      return { page: section };
    }
    const decoded = decode(id);
    if (decoded === null) {
      return null;
    }
    if (section === "findings" && rest.length === 0) {
      return { page: "finding", findingId: decoded };
    }
    if (section === "cases" && rest.length === 0) {
      return { page: "case", caseId: decoded, findingId: null };
    }
    if (section === "cases" && rest.length === 2 && rest[0] === "findings") {
      const findingId = decode(rest[1] ?? "");
      return findingId === null ? null : { page: "case", caseId: decoded, findingId };
    }
  }
  return null;
}

export function routeHref(route: Route): string {
  switch (route.page) {
    case "overview":
      return "#/overview";
    case "findings":
    case "graph":
    case "cases":
      return `#/${route.page}`;
    case "finding":
      return `#/findings/${encodeURIComponent(route.findingId)}`;
    case "case":
      return route.findingId
        ? `#/cases/${encodeURIComponent(route.caseId)}/findings/${encodeURIComponent(route.findingId)}`
        : `#/cases/${encodeURIComponent(route.caseId)}`;
  }
}

/** Which sidebar section a route belongs to. */
export function sectionOf(route: Route): "overview" | "findings" | "graph" | "cases" {
  if (route.page === "finding") return "findings";
  if (route.page === "case") return "cases";
  return route.page;
}
