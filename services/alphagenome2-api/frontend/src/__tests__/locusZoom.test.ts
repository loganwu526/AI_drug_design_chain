import { describe, it, expect } from 'vitest';
import { clampGenomicDomain, computeZoomedDomain } from '../utils/locusZoom';

describe('locusZoom math helpers', () => {
  const WIN_START = 38_600_000;
  const WIN_END = 39_600_000;

  it('clamps panned domain within 1 Mb window bounds', () => {
    expect(clampGenomicDomain(38_500_000, 38_700_000, WIN_START, WIN_END)).toEqual([
      38_600_000, 38_800_000,
    ]);
    expect(clampGenomicDomain(39_500_000, 39_800_000, WIN_START, WIN_END)).toEqual([
      39_300_000, 39_600_000,
    ]);
  });

  it('enforces minimum zoom span', () => {
    const [s, e] = clampGenomicDomain(39_000_000, 39_001_000, WIN_START, WIN_END, 20_000);
    expect(e - s).toBe(20_000);
  });

  it('zooms in around midpoint anchor while preserving anchor coordinate', () => {
    const [s, e] = computeZoomedDomain(WIN_START, WIN_END, WIN_START, WIN_END, 0.5, 0.5);
    expect(e - s).toBe(500_000);
    expect((s + e) / 2).toBe(39_100_000);
  });

  it('zooms out smoothly back to full 1 Mb window without exceeding bounds', () => {
    const [s, e] = computeZoomedDomain(38_900_000, 39_300_000, WIN_START, WIN_END, 0.5, 5.0);
    expect([s, e]).toEqual([WIN_START, WIN_END]);
  });
});
