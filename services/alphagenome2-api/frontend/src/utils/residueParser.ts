export interface ParsedResidueSelection {
  chain?: string;
  residues: number[];
}

/**
 * Parse residue range strings such as:
 * - "120-165"
 * - "A:120-165"
 * - "A:120-125, A:140, B:55-58"
 * - "Arg120, Tyr145-148"
 */
export function parseResidueSelection(text: string, maxRangeLength = 400): ParsedResidueSelection {
  const set = new Set<number>();
  let detectedChain: string | undefined;

  const trimmed = (text || '').trim();
  if (!trimmed) return { residues: [] };

  // Extract optional leading chain prefix like "A:120-165"
  const chainRangePattern = /(?:([A-Za-z])\s*:\s*)?(\d+)\s*(?:[-–]\s*(\d+))?/g;
  let match: RegExpExecArray | null;
  while ((match = chainRangePattern.exec(trimmed)) !== null) {
    const [, chainTok, startStr, endStr] = match;
    if (chainTok && !detectedChain) {
      detectedChain = chainTok.toUpperCase();
    }
    const start = parseInt(startStr, 10);
    if (!Number.isFinite(start)) continue;
    if (endStr) {
      const end = parseInt(endStr, 10);
      if (!Number.isFinite(end)) continue;
      const lo = Math.min(start, end);
      const hi = Math.min(Math.max(start, end), lo + maxRangeLength);
      for (let r = lo; r <= hi; r++) set.add(r);
    } else {
      set.add(start);
    }
  }

  return {
    chain: detectedChain,
    residues: Array.from(set).sort((a, b) => a - b),
  };
}

export function parseResidueRange(text: string): number[] {
  return parseResidueSelection(text).residues;
}
