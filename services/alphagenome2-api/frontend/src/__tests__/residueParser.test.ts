import { describe, it, expect } from 'vitest';
import { parseResidueRange, parseResidueSelection } from '../utils/residueParser';

describe('residueParser', () => {
  it('parses simple range "120-124"', () => {
    expect(parseResidueRange('120-124')).toEqual([120, 121, 122, 123, 124]);
  });

  it('parses chain-prefixed range "A:120-123"', () => {
    const res = parseResidueSelection('A:120-123');
    expect(res.chain).toBe('A');
    expect(res.residues).toEqual([120, 121, 122, 123]);
  });

  it('parses mixed amino acid labels and comma-separated ranges', () => {
    const res = parseResidueSelection('Arg120, Tyr145-147');
    expect(res.chain).toBeUndefined();
    expect(res.residues).toEqual([120, 145, 146, 147]);
  });

  it('handles reversed ranges and empty strings safely', () => {
    expect(parseResidueRange('15-12')).toEqual([12, 13, 14, 15]);
    expect(parseResidueRange('')).toEqual([]);
  });
});
