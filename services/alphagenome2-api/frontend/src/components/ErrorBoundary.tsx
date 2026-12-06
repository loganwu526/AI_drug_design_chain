import React from 'react';
import { AlertTriangle, RotateCcw } from 'lucide-react';

interface ErrorBoundaryProps {
  children: React.ReactNode;
  fallbackTitle?: string;
  resetKey?: string | number | null;
}

interface ErrorBoundaryState {
  hasError: boolean;
  errorMessage: string;
}

export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, errorMessage: '' };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      errorMessage: error?.message || '未知的元件渲染錯誤',
    };
  }

  componentDidUpdate(prevProps: ErrorBoundaryProps) {
    if (this.state.hasError && prevProps.resetKey !== this.props.resetKey) {
      this.setState({ hasError: false, errorMessage: '' });
    }
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    console.error('[ErrorBoundary]', error, info.componentStack);
  }

  handleReset = () => {
    this.setState({ hasError: false, errorMessage: '' });
  };

  render() {
    if (this.state.hasError) {
      return (
        <div
          role="alert"
          className="flex flex-col items-center justify-center rounded-2xl border border-rose-500/40 bg-rose-500/10 p-6 text-center"
        >
          <AlertTriangle className="h-7 w-7 text-rose-400" />
          <h3 className="mt-2.5 text-sm font-bold text-rose-200">
            {this.props.fallbackTitle ?? '此工作台區塊發生渲染異常'}
          </h3>
          <p className="mt-1 max-w-lg font-genomic text-xs text-rose-300/90">
            {this.state.errorMessage}
          </p>
          <button
            type="button"
            onClick={this.handleReset}
            className="mt-4 inline-flex items-center gap-1.5 rounded-lg border border-rose-400/50 bg-rose-500/20 px-3.5 py-1.5 text-xs font-semibold text-rose-100 transition hover:bg-rose-500/30"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>重新載入區塊</span>
          </button>
        </div>
      );
    }

    return this.props.children;
  }
}
