import { useMemo } from "react";

import { ApiClient } from "./api/client";
import { DatasetProvider, useDataset } from "./app/DatasetContext";
import { routeHref, sectionOf, type Route } from "./app/routes";
import { useRoute } from "./app/useRoute";
import { DatasetPicker } from "./components/DatasetPicker";
import { AppShell } from "./components/layout/AppShell";
import { Header } from "./components/layout/Header";
import { Sidebar, type NavigationItem } from "./components/layout/Sidebar";
import { EmptyState, ErrorState } from "./components/StatusMessage";
import { ConfigurationError, readApiBaseUrl } from "./config";
import { CasesPage } from "./pages/CasesPage";
import { CaseWorkspacePage } from "./pages/CaseWorkspacePage";
import { FindingDetailPage } from "./pages/FindingDetailPage";
import { FindingsExplorerPage } from "./pages/FindingsExplorerPage";
import { GraphPage } from "./pages/GraphPage";
import { OverviewPage } from "./pages/OverviewPage";

export const NAVIGATION: NavigationItem[] = [
  { id: "overview", label: "Overview", href: routeHref({ page: "overview" }), description: "Risk at a glance" },
  { id: "findings", label: "Findings", href: routeHref({ page: "findings" }), description: "Explore rule findings" },
  { id: "graph", label: "Vendor graph", href: routeHref({ page: "graph" }), description: "Relationships" },
  { id: "cases", label: "Cases", href: routeHref({ page: "cases" }), description: "Investigation workspace" },
];

const SECTION_TITLES = {
  overview: "Risk overview",
  findings: "Findings explorer",
  graph: "Vendor relationships",
  cases: "Investigation cases",
} as const;

export function App() {
  const configured = useMemo(() => {
    try {
      return { client: new ApiClient(readApiBaseUrl(import.meta.env.VITE_API_BASE_URL)), error: null };
    } catch (error) {
      if (error instanceof ConfigurationError) {
        return { client: null, error: error.message };
      }
      throw error;
    }
  }, []);

  if (!configured.client) {
    return (
      <main className="shell__main">
        <ErrorState title="Frontend is not configured" message={configured.error} />
      </main>
    );
  }
  return (
    <DatasetProvider runner={configured.client}>
      <Dashboard client={configured.client} />
    </DatasetProvider>
  );
}

export function Dashboard({ client }: { client: ApiClient }) {
  const route = useRoute();
  const { dataset, audit, chooseDataset } = useDataset();
  const section = route ? sectionOf(route) : "overview";

  return (
    <AppShell
      sidebar={(close) => <Sidebar items={NAVIGATION} activeId={section} onNavigate={close} />}
      header={(toggle) => (
        <Header
          title={route ? SECTION_TITLES[section] : "Page not found"}
          onToggleNavigation={toggle}
          actions={
            <DatasetPicker
              key={dataset ? JSON.stringify(dataset) : "none"}
              value={dataset}
              busy={audit.status === "loading"}
              onApply={chooseDataset}
            />
          }
        />
      )}
      footer="Findings are anomalies raised by deterministic rules for human review. They are not fraud determinations; AI output is advisory and every decision is made by a person."
    >
      {route ? <Page client={client} route={route} /> : <NotFound />}
    </AppShell>
  );
}

function Page({ client, route }: { client: ApiClient; route: Route }) {
  switch (route.page) {
    case "overview":
      return <OverviewPage client={client} />;
    case "findings":
      return <FindingsExplorerPage />;
    case "finding":
      return <FindingDetailPage key={route.findingId} client={client} findingId={route.findingId} />;
    case "graph":
      return <GraphPage client={client} />;
    case "cases":
      return <CasesPage client={client} />;
    case "case":
      return (
        <CaseWorkspacePage key={route.caseId} client={client} caseId={route.caseId} findingId={route.findingId} />
      );
  }
}

function NotFound() {
  return (
    <EmptyState title="Page not found">
      <a href={routeHref({ page: "overview" })}>Go to the overview</a>
    </EmptyState>
  );
}
