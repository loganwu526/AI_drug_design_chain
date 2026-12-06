import React, { createContext, useCallback, useContext, useState } from 'react';
import { CheckCircle2, Info, AlertTriangle, XCircle, X } from 'lucide-react';

export type ToastVariant = 'info' | 'success' | 'warning' | 'error';

interface ToastItem {
  id: string;
  message: string;
  variant: ToastVariant;
}

interface ToastContextValue {
  showToast: (message: string, variant?: ToastVariant, durationMs?: number) => void;
}

const ToastContext = createContext<ToastContextValue>({
  showToast: () => undefined,
});

export const useToast = () => useContext(ToastContext);

export const ToastProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const dismiss = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const showToast = useCallback(
    (message: string, variant: ToastVariant = 'info', durationMs = 3500) => {
      const id = `toast_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
      setToasts((prev) => [...prev.slice(-3), { id, message, variant }]);
      window.setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, durationMs);
    },
    []
  );

  const variantStyle = (v: ToastVariant) => {
    switch (v) {
      case 'success':
        return {
          cls: 'border-emerald-500/50 bg-[#0F172A]/95 text-emerald-200',
          icon: <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />,
        };
      case 'warning':
        return {
          cls: 'border-amber-500/50 bg-[#0F172A]/95 text-amber-200',
          icon: <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />,
        };
      case 'error':
        return {
          cls: 'border-rose-500/50 bg-[#0F172A]/95 text-rose-200',
          icon: <XCircle className="h-4 w-4 shrink-0 text-rose-400" />,
        };
      default:
        return {
          cls: 'border-cyan-500/50 bg-[#0F172A]/95 text-cyan-200',
          icon: <Info className="h-4 w-4 shrink-0 text-cyan-400" />,
        };
    }
  };

  return (
    <ToastContext.Provider value={{ showToast }}>
      {children}
      <div
        aria-live="polite"
        aria-atomic="true"
        className="pointer-events-none fixed bottom-4 right-4 z-[60] flex max-w-sm flex-col gap-2"
      >
        {toasts.map((t) => {
          const st = variantStyle(t.variant);
          return (
            <div
              key={t.id}
              role="status"
              className={`pointer-events-auto flex items-center gap-2.5 rounded-xl border px-3.5 py-2.5 text-xs shadow-2xl backdrop-blur-md ${st.cls}`}
            >
              {st.icon}
              <span className="flex-1 leading-relaxed">{t.message}</span>
              <button
                type="button"
                onClick={() => dismiss(t.id)}
                aria-label="關閉通知"
                className="rounded p-0.5 opacity-70 hover:opacity-100"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          );
        })}
      </div>
    </ToastContext.Provider>
  );
};
