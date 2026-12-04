/** Runtime configuration read from Vite environment variables. */

export class ConfigurationError extends Error {
  override name = "ConfigurationError";
}

/**
 * The API base URL, without a trailing slash.
 *
 * Accepts a path on the same origin ("/api") or an absolute http(s) URL.
 * Throws when it is missing or malformed rather than guessing a default.
 */
export function readApiBaseUrl(value: string | undefined): string {
  const raw = value?.trim();
  if (!raw) {
    throw new ConfigurationError(
      "VITE_API_BASE_URL is not set. Copy frontend/.env.example to frontend/.env.local.",
    );
  }
  const isPath = raw.startsWith("/");
  const isHttpUrl = /^https?:\/\/[^/\s]+/.test(raw);
  if (!isPath && !isHttpUrl) {
    throw new ConfigurationError(
      `VITE_API_BASE_URL must be a path such as "/api" or an http(s) URL, got "${raw}".`,
    );
  }
  return raw.replace(/\/+$/, "");
}
