import { describe, expect, it } from "vitest";

import { ConfigurationError, readApiBaseUrl } from "./config";

describe("readApiBaseUrl", () => {
  it.each([
    ["/api", "/api"],
    ["/api/", "/api"],
    ["  /api  ", "/api"],
    ["http://localhost:8000", "http://localhost:8000"],
    ["https://audit.example.org/v1//", "https://audit.example.org/v1"],
  ])("accepts %j", (value, expected) => {
    expect(readApiBaseUrl(value)).toBe(expected);
  });

  it.each([undefined, "", "   "])("rejects a missing value (%j)", (value) => {
    expect(() => readApiBaseUrl(value)).toThrow(ConfigurationError);
    expect(() => readApiBaseUrl(value)).toThrow(/VITE_API_BASE_URL is not set/);
  });

  it.each(["api", "localhost:8000", "ftp://host", "javascript:alert(1)"])(
    "rejects a malformed value (%j)",
    (value) => {
      expect(() => readApiBaseUrl(value)).toThrow(/must be a path/);
    },
  );
});
