// @vitest-environment jsdom
import { describe, expect, test } from 'vitest';
import { render, screen } from '@testing-library/react';
import { ClinicalReportViewer } from '../figma-system/app/components/v2/ClinicalReportViewer';
import { toSoapReport } from '../lib/report';

/** Exact shape returned by makeDemoAnalysis() and the backend fallback inference. */
const sectionsOnlyReport = {
  sections: {
    '1. EXECUTIVE SUMMARY': 'Estimated risk is 42.0% (Moderate).',
    '2. RISK ASSESSMENT & INTERPRETATION': 'Risk is driven by cognitive burden.',
    '6. MODIFIABLE RISK FACTORS & INTERVENTIONS': 'Improve sleep quality.',
    '7. MONITORING PROTOCOL': 'Repeat assessment every 3 months.',
  },
  generated_at: '2026-12-04T00:00:00.000Z',
  word_count: 170,
};

describe('ClinicalReportViewer', () => {
  test('renders a sections-only analysis report without crashing', () => {
    const report = toSoapReport(sectionsOnlyReport, 'P-001');

    render(<ClinicalReportViewer report={report} />);

    expect(screen.getByText('ICD-10 Codes (0)')).toBeTruthy();
  });

  test('returns null when no report is present', () => {
    expect(toSoapReport(null, 'P-001')).toBeNull();
    expect(toSoapReport(undefined, 'P-001')).toBeNull();
  });

  test('passes through a full backend SOAP report unchanged', () => {
    const full = {
      format: 'SOAP',
      soap: { subjective: 's', objective: 'o', assessment: 'a', plan: 'p' },
      icd10_codes: [{ code: 'G30.9', description: 'Alzheimer disease', confidence: 0.8 }],
      generated_at: 'x',
      report_id: 'R-1',
      word_count: 4,
      patient_id: 'P-9',
    };

    expect(toSoapReport(full, 'P-001')).toMatchObject({ icd10_codes: full.icd10_codes, patient_id: 'P-9' });
  });

  test('drops ICD-10 entries that have no code', () => {
    const report = toSoapReport(
      { soap: {}, icd10_codes: [{ description: 'orphan' }, { code: 'G20', description: 'Parkinson disease', confidence: 0.7 }] },
      'P-001',
    );

    expect(report?.icd10_codes.map((c) => c.code)).toEqual(['G20']);
  });

  test('routes sections to plan only on the whole word "plan"', () => {
    const report = toSoapReport({ sections: { 'EXPLANATION OF DRIVERS': 'Cognitive burden.', '8. CARE PLAN': 'Review in 3 months.' } }, 'P-001');

    expect(report?.soap.plan).toBe('Review in 3 months.');
    expect(report?.soap.assessment).toBe('Cognitive burden.');
  });

  test('falls back to raw_text as the assessment when no sections exist', () => {
    const report = toSoapReport({ raw_text: 'Free-form narrative.' }, 'P-001');

    expect(report?.soap.assessment).toBe('Free-form narrative.');
  });

  test('renders without "Invalid Date" when generated_at is missing', () => {
    render(<ClinicalReportViewer report={toSoapReport({ sections: { SUMMARY: 'x' } }, 'P-001')} />);

    expect(screen.queryByText(/Invalid Date/)).toBeNull();
  });
});
