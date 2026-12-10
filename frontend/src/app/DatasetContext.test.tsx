import { describe, expect, it } from "vitest";

import { datasetKey, readStoredDataset } from "./DatasetContext";

describe("stored dataset", () => {
  it("reads valid references", () => {
    expect(readStoredDataset('{"source":"database"}')).toEqual({ source: "database" });
    expect(readStoredDataset('{"source":"generated","seed":7,"size":"small"}')).toEqual({
      source: "generated",
      seed: 7,
      size: "small",
    });
  });

  it.each([
    null,
    "",
    "not json",
    "[]",
    "null",
    '{"source":"generated","seed":-1,"size":"small"}',
    '{"source":"generated","seed":1.5,"size":"small"}',
    '{"source":"generated","seed":7,"size":"huge"}',
    '{"source":"spreadsheet"}',
  ])("ignores %s", (raw) => {
    expect(readStoredDataset(raw)).toBeNull();
  });

  it("keys datasets for caching", () => {
    expect(datasetKey(null)).toBeNull();
    expect(datasetKey({ source: "database" })).toBe("database");
    expect(datasetKey({ source: "generated", seed: 7 })).toBe("generated:7:small");
  });
});
