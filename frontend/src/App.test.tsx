import { act, cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { Dashboard } from "./App";
import { DatasetProvider } from "./app/DatasetContext";
import { fakeClient } from "./test/fakeApi";

beforeEach(() => {
  window.localStorage.clear();
  window.location.hash = "";
});
afterEach(cleanup);

function renderDashboard() {
  const { client } = fakeClient({ "GET /cases": [], "GET /reviews/summary": { finding_review_status_counts: {}, case_status_counts: {}, reviewed_finding_count: 0, case_finding_count: 0 }, "GET /activity": [] });
  render(
    <DatasetProvider runner={client}>
      <Dashboard client={client} />
    </DatasetProvider>,
  );
}

describe("Dashboard shell", () => {
  it("marks the current section in the sidebar and follows the hash", async () => {
    renderDashboard();
    const nav = screen.getByRole("navigation", { name: "Main" });
    expect(within(nav).getByRole("link", { current: "page" }).textContent).toContain("Overview");

    act(() => {
      window.location.hash = "#/cases";
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    });

    expect(within(nav).getByRole("link", { current: "page" }).textContent).toContain("Cases");
    expect(await screen.findByText("No cases yet")).toBeTruthy();
  });

  it("shows a not-found page for unknown routes", () => {
    window.location.hash = "#/nowhere";
    renderDashboard();

    expect(screen.getByText("Page not found", { selector: "strong" })).toBeTruthy();
  });

  it("toggles the navigation on small screens", () => {
    renderDashboard();

    act(() => screen.getByRole("button", { name: "Toggle navigation" }).click());
    expect(document.querySelector(".shell--nav-open")).not.toBeNull();
    act(() => screen.getByRole("button", { name: "Close navigation" }).click());
    expect(document.querySelector(".shell--nav-open")).toBeNull();
  });
});
