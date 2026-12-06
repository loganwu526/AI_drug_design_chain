declare module '3dmol' {
  export interface AtomSpec {
    b?: number;
    resi?: number;
    resn?: string;
    chain?: string;
    atom?: string;
  }

  export interface GLViewer {
    clear: () => void;
    addModel: (data: string, format: string) => unknown;
    setStyle: (sel: Record<string, unknown>, style: Record<string, unknown>) => void;
    addStyle: (sel: Record<string, unknown>, style: Record<string, unknown>) => void;
    addSurface: (
      type: unknown,
      style: Record<string, unknown>,
      atomSel?: Record<string, unknown>
    ) => unknown;
    removeAllSurfaces: () => void;
    zoomTo: (sel?: Record<string, unknown>, animationDuration?: number) => void;
    render: () => void;
    resize: () => void;
    spin: (dir: string | boolean) => void;
    destroy?: () => void;
  }

  export const SurfaceType: {
    VDW: unknown;
    MS?: unknown;
    SAS?: unknown;
    SES?: unknown;
  };

  export function createViewer(
    element: HTMLElement,
    config?: Record<string, unknown>
  ): GLViewer;
}
