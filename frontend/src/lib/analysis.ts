/**
 * Boundary normalisers for the analysis payload.
 *
 * The analysis endpoint, the demo generator and the offline fallback do not
 * emit identical shapes, and any field can be missing. Components receive these
 * normalised values so they never call `.toFixed` or `.map` on `undefined`.
 */

export interface ShapValue {
  feature: string;
  value: number;
}

export interface Counterfactual {
  feature: string;
  current_value: number;
  target_value: number;
  risk_delta: number;
  interpretation?: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function asString(value: unknown): string {
  return typeof value === "string" ? value : "";
}

function asFiniteNumber(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? value : 0;
}

export function toShapValues(raw: unknown): ShapValue[] {
  if (!Array.isArray(raw)) return [];
  return raw.filter(isRecord).map((entry) => ({
    feature: asString(entry.feature),
    value: asFiniteNumber(entry.value),
  }));
}

export function toCounterfactuals(raw: unknown): Counterfactual[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .filter(isRecord)
    .filter((entry) => asString(entry.feature) !== "")
    .map((entry) => ({
      feature: asString(entry.feature),
      current_value: asFiniteNumber(entry.current_value),
      target_value: asFiniteNumber(entry.target_value),
      risk_delta: asFiniteNumber(entry.risk_delta),
      interpretation: typeof entry.interpretation === "string" ? entry.interpretation : undefined,
    }));
}
