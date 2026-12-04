import { describe, expect, test } from 'vitest';
import { biomarkerHistory, generateBiomarkerData, generateForecastData } from '../figma-system/app/data/mock-data';

const stripTime = <T extends { time: string }>(rows: readonly T[]) => rows.map(({ time: _time, ...rest }) => rest);

describe('demo data determinism', () => {
  test('generateForecastData returns identical values on every call', () => {
    expect(stripTime(generateForecastData())).toEqual(stripTime(generateForecastData()));
  });

  test('generateBiomarkerData returns identical values on every call', () => {
    expect(generateBiomarkerData()).toEqual(generateBiomarkerData());
  });

  test('biomarkerHistory vitals stay inside physiological ranges', () => {
    for (const reading of biomarkerHistory) {
      expect(reading.heartRate).toBeGreaterThan(50);
      expect(reading.heartRate).toBeLessThan(100);
      expect(reading.spo2).toBeGreaterThanOrEqual(95);
    }
  });
});
