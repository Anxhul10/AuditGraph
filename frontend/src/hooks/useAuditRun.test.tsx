import { act, renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import { ApiError } from "../api/client";
import type { AuditRunResponse } from "../api/types";
import { useAuditRun } from "./useAuditRun";

function result(datasetId: string): AuditRunResponse {
  return { dataset_id: datasetId, source: "generated", rule_summaries: [], finding_count: 0, findings: [] };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((res) => {
    resolve = res;
  });
  return { promise, resolve };
}

describe("useAuditRun", () => {
  it("keeps the newest request's result when an older one finishes later", async () => {
    const older = deferred<AuditRunResponse>();
    const newer = deferred<AuditRunResponse>();
    const runAudit = vi.fn().mockReturnValueOnce(older.promise).mockReturnValueOnce(newer.promise);
    const { result: hook } = renderHook(() => useAuditRun({ runAudit }));

    let first!: Promise<void>;
    let second!: Promise<void>;
    act(() => {
      first = hook.current.run({ source: "generated", seed: 1 });
    });
    act(() => {
      second = hook.current.run({ source: "generated", seed: 2 });
    });
    await act(async () => {
      newer.resolve(result("newer"));
      await second;
    });
    await act(async () => {
      older.resolve(result("older"));
      await first;
    });

    expect(hook.current.state).toMatchObject({ status: "success", result: { dataset_id: "newer" } });
  });

  it("wraps unexpected errors as ApiError with status 0", async () => {
    const runAudit = vi.fn().mockRejectedValue(new Error("boom"));
    const { result: hook } = renderHook(() => useAuditRun({ runAudit }));

    await act(async () => hook.current.run({ source: "database" }));

    const state = hook.current.state;
    expect(state.status).toBe("error");
    if (state.status === "error") {
      expect(state.error).toBeInstanceOf(ApiError);
      expect(state.error.status).toBe(0);
      expect(state.error.message).toBe("boom");
    }
  });

  it("does not update state after unmounting", async () => {
    const pending = deferred<AuditRunResponse>();
    const runAudit = vi.fn().mockReturnValue(pending.promise);
    const { result: hook, unmount } = renderHook(() => useAuditRun({ runAudit }));

    let running!: Promise<void>;
    act(() => {
      running = hook.current.run({ source: "database" });
    });
    unmount();
    pending.resolve(result("late"));
    await running;

    expect(hook.current.state.status).toBe("loading");
  });
});
