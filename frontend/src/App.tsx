import { useMemo } from "react";

import { ApiClient } from "./api/client";
import { Layout } from "./components/Layout";
import { ErrorState } from "./components/StatusMessage";
import { ConfigurationError, readApiBaseUrl } from "./config";
import { FindingsPage } from "./pages/FindingsPage";

export function App() {
  const configured = useMemo(() => {
    try {
      const baseUrl = readApiBaseUrl(import.meta.env.VITE_API_BASE_URL);
      return { client: new ApiClient(baseUrl), error: null };
    } catch (error) {
      if (error instanceof ConfigurationError) {
        return { client: null, error: error.message };
      }
      throw error;
    }
  }, []);

  return (
    <Layout>
      {configured.client ? (
        <FindingsPage client={configured.client} />
      ) : (
        <ErrorState title="Frontend is not configured" message={configured.error} />
      )}
    </Layout>
  );
}
