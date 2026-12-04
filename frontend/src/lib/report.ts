/**
 * Adapter between the analysis API's report payload and the SOAP report the
 * ClinicalReportViewer renders.
 *
 * The analysis endpoint (and the demo generator / fallback inference) returns
 * `{ sections, generated_at, word_count }`, while the viewer needs a full SOAP
 * report with ICD-10 codes. Normalising at this boundary means the viewer never
 * receives a partially-populated object.
 */

export interface Icd10Code {
  code: string;
  description: string;
  confidence: number;
}

export interface SoapReport {
  format: string;
  soap: {
    subjective: string;
    objective: string;
    assessment: string;
    plan: string;
  };
  icd10_codes: Icd10Code[];
  generated_at: string;
  report_id: string;
  word_count: number;
  patient_id: string;
}

type SoapKey = keyof SoapReport["soap"];

const SOAP_KEYS: readonly SoapKey[] = ["subjective", "objective", "assessment", "plan"];

/** Keyword buckets used to route free-form report sections into SOAP slots. */
const SECTION_BUCKETS: ReadonlyArray<readonly [SoapKey, RegExp]> = [
  ["plan", /interven|monitor|lifestyle|recommend|\bplan\b|follow/i],
  ["objective", /biomarker|forecast|progression|trajectory|finding|objective/i],
  ["subjective", /summary|history|complaint|subjective/i],
];

const DEFAULT_BUCKET: SoapKey = "assessment";

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function asString(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function bucketFor(title: string): SoapKey {
  const match = SECTION_BUCKETS.find(([, pattern]) => pattern.test(title));
  return match ? match[0] : DEFAULT_BUCKET;
}

function soapFromSections(sections: Record<string, unknown>, rawText: string): SoapReport["soap"] {
  const grouped = Object.entries(sections).reduce<Record<SoapKey, string[]>>(
    (acc, [title, body]) => {
      const text = asString(body).trim();
      if (!text) return acc;
      const key = bucketFor(title);
      return { ...acc, [key]: [...acc[key], text] };
    },
    { subjective: [], objective: [], assessment: [], plan: [] },
  );

  const hasSections = SOAP_KEYS.some((key) => grouped[key].length > 0);
  return {
    subjective: grouped.subjective.join("\n\n"),
    objective: grouped.objective.join("\n\n"),
    assessment: hasSections ? grouped.assessment.join("\n\n") : rawText.trim(),
    plan: grouped.plan.join("\n\n"),
  };
}

function normaliseSoap(value: unknown): SoapReport["soap"] {
  const source = isRecord(value) ? value : {};
  return SOAP_KEYS.reduce<SoapReport["soap"]>(
    (acc, key) => ({ ...acc, [key]: asString(source[key]) }),
    { subjective: "", objective: "", assessment: "", plan: "" },
  );
}

function normaliseIcd10(value: unknown): Icd10Code[] {
  if (!Array.isArray(value)) return [];
  return value
    .filter(isRecord)
    .filter((entry) => asString(entry.code) !== "")
    .map((entry) => ({
      code: asString(entry.code),
      description: asString(entry.description),
      confidence: typeof entry.confidence === "number" ? entry.confidence : 0,
    }));
}

/**
 * Convert whatever report shape the API produced into a complete SoapReport,
 * or `null` when there is no report to show.
 */
export function toSoapReport(raw: unknown, patientId: string): SoapReport | null {
  if (!isRecord(raw)) return null;

  const soap = isRecord(raw.soap)
    ? normaliseSoap(raw.soap)
    : soapFromSections(isRecord(raw.sections) ? raw.sections : {}, asString(raw.raw_text));

  return {
    format: asString(raw.format, "SOAP"),
    soap,
    icd10_codes: normaliseIcd10(raw.icd10_codes),
    generated_at: asString(raw.generated_at),
    report_id: asString(raw.report_id, `R-${patientId}`),
    word_count: typeof raw.word_count === "number" ? raw.word_count : 0,
    patient_id: asString(raw.patient_id, patientId),
  };
}
