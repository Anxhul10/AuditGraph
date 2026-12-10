import { describe, expect, it } from "vitest";

import { parseRoute, routeHref, sectionOf, type Route } from "./routes";

describe("routes", () => {
  const routes: Route[] = [
    { page: "overview" },
    { page: "findings" },
    { page: "finding", findingId: "F-split_payments-abc" },
    { page: "graph" },
    { page: "cases" },
    { page: "case", caseId: "CASE-0123456789ab", findingId: null },
    { page: "case", caseId: "CASE-0123456789ab", findingId: "F-a/b c" },
  ];

  it.each(routes)("round-trips %o", (route) => {
    expect(parseRoute(routeHref(route))).toEqual(route);
  });

  it("treats an empty hash as the overview", () => {
    expect(parseRoute("")).toEqual({ page: "overview" });
    expect(parseRoute("#/")).toEqual({ page: "overview" });
  });

  it.each(["#/nowhere", "#/overview/x", "#/findings/%E0%A4%A", "#/findings/%20", "#/cases/C/x", "#/graph/1/2"])(
    "rejects %s",
    (hash) => {
      expect(parseRoute(hash)).toBeNull();
    },
  );

  it("maps detail pages to their sidebar section", () => {
    expect(sectionOf({ page: "finding", findingId: "F" })).toBe("findings");
    expect(sectionOf({ page: "case", caseId: "C", findingId: null })).toBe("cases");
    expect(sectionOf({ page: "graph" })).toBe("graph");
  });
});
