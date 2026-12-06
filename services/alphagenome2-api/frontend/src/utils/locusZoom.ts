export function clampGenomicDomain(
  start: number,
  end: number,
  winStart: number,
  winEnd: number,
  minSpan = 20_000
): [number, number] {
  const fullSpan = Math.max(1, winEnd - winStart);
  const clampedMin = Math.min(minSpan, fullSpan);
  const span = Math.max(clampedMin, Math.min(fullSpan, end - start));
  let s = Math.max(winStart, start);
  let e = s + span;
  if (e > winEnd) {
    e = winEnd;
    s = Math.max(winStart, e - span);
  }
  return [Math.round(s), Math.round(e)];
}

export function computeZoomedDomain(
  currentStart: number,
  currentEnd: number,
  winStart: number,
  winEnd: number,
  anchorRatio: number,
  zoomFactor: number,
  minSpan = 25_000
): [number, number] {
  const fullSpan = Math.max(1, winEnd - winStart);
  const currentSpan = Math.max(1, currentEnd - currentStart);
  const rel = Math.max(0, Math.min(1, anchorRatio));
  const anchorPos = currentStart + rel * currentSpan;
  const nextSpan = Math.max(Math.min(minSpan, fullSpan), Math.min(fullSpan, currentSpan * zoomFactor));
  const nextStart = anchorPos - rel * nextSpan;
  return clampGenomicDomain(nextStart, nextStart + nextSpan, winStart, winEnd, minSpan);
}
