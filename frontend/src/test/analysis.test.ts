import { describe, expect, it } from "vitest";

import { toCounterfactuals, toShapValues } from "@/lib/analysis";

describe("toShapValues", () => {
  it("returns an empty array for non-array input", () => {
    expect(toShapValues(undefined)).toEqual([]);
    expect(toShapValues({ feature: "Age" })).toEqual([]);
  });

  it("drops malformed entries and coerces missing numbers to zero", () => {
    const result = toShapValues([null, { feature: "Age", value: 0.12 }, { feature: 3 }, { value: "x" }]);

    expect(result).toEqual([
      { feature: "Age", value: 0.12 },
      { feature: "", value: 0 },
      { feature: "", value: 0 },
    ]);
  });
});

describe("toCounterfactuals", () => {
  it("returns an empty array for non-array input", () => {
    expect(toCounterfactuals(null)).toEqual([]);
  });

  it("keeps entries with a feature name and defaults numeric fields", () => {
    const result = toCounterfactuals([
      { feature: "MMSE", current_value: 20, target_value: 24, risk_delta: -0.05, interpretation: "Improve" },
      { feature: "BMI" },
      { current_value: 1 },
    ]);

    expect(result).toEqual([
      { feature: "MMSE", current_value: 20, target_value: 24, risk_delta: -0.05, interpretation: "Improve" },
      { feature: "BMI", current_value: 0, target_value: 0, risk_delta: 0, interpretation: undefined },
    ]);
  });
});
