function resolveCssVarsInSvg(svgEl: SVGSVGElement): string {
  const clone = svgEl.cloneNode(true) as SVGSVGElement;
  const computed = window.getComputedStyle(document.documentElement);
  const varNames = [
    '--svg-bg',
    '--svg-track-bg',
    '--svg-grid',
    '--svg-axis',
    '--svg-text-primary',
    '--svg-text-muted',
    '--svg-text-accent',
  ];

  // Ensure explicit xmlns & background rect for publication export
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  const viewBox = clone.getAttribute('viewBox') ?? '0 0 800 500';
  const [, , vbW, vbH] = viewBox.split(/\s+/).map(Number);
  const bg = computed.getPropertyValue('--svg-bg').trim() || '#0B1120';

  const bgRect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
  bgRect.setAttribute('x', '0');
  bgRect.setAttribute('y', '0');
  bgRect.setAttribute('width', String(vbW || 800));
  bgRect.setAttribute('height', String(vbH || 500));
  bgRect.setAttribute('fill', bg);
  clone.insertBefore(bgRect, clone.firstChild);

  let serialized = new XMLSerializer().serializeToString(clone);
  for (const name of varNames) {
    const val = computed.getPropertyValue(name).trim();
    if (val) {
      serialized = serialized.split(`var(${name})`).join(val);
    }
  }
  return serialized;
}

export async function exportSvgElement(
  svgEl: SVGSVGElement | null,
  filenameBase: string,
  format: 'svg' | 'png'
): Promise<void> {
  if (!svgEl) return;
  const svgString = resolveCssVarsInSvg(svgEl);

  if (format === 'svg') {
    const blob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${filenameBase}.svg`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    return;
  }

  const viewBox = svgEl.getAttribute('viewBox') ?? '0 0 1120 600';
  const [, , vbW, vbH] = viewBox.split(/\s+/).map(Number);
  const scale = 2; // 2x Retina PNG for publication quality
  const width = Math.round((vbW || svgEl.clientWidth || 1000) * scale);
  const height = Math.round((vbH || svgEl.clientHeight || 600) * scale);

  const svgBlob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' });
  const svgUrl = URL.createObjectURL(svgBlob);

  try {
    await new Promise<void>((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        const canvas = document.createElement('canvas');
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext('2d');
        if (!ctx) {
          reject(new Error('Canvas context unavailable'));
          return;
        }
        ctx.drawImage(img, 0, 0, width, height);
        canvas.toBlob((pngBlob) => {
          if (!pngBlob) {
            reject(new Error('PNG export failed'));
            return;
          }
          const pngUrl = URL.createObjectURL(pngBlob);
          const a = document.createElement('a');
          a.href = pngUrl;
          a.download = `${filenameBase}.png`;
          document.body.appendChild(a);
          a.click();
          document.body.removeChild(a);
          URL.revokeObjectURL(pngUrl);
          resolve();
        }, 'image/png');
      };
      img.onerror = () => reject(new Error('SVG rasterization failed'));
      img.src = svgUrl;
    });
  } finally {
    URL.revokeObjectURL(svgUrl);
  }
}

export function openHtmlPrintReport(htmlContent: string): void {
  const blob = new Blob([htmlContent], { type: 'text/html;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const win = window.open(url, '_blank', 'noopener,noreferrer');
  if (!win) {
    // Fallback to direct download if popup blocked
    const a = document.createElement('a');
    a.href = url;
    a.download = 'alphagenome2_target_briefing.html';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  }
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}
