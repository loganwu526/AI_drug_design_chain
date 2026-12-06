import React, { useState } from 'react';
import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { ErrorBoundary } from '../components/ErrorBoundary';

const Bomb: React.FC<{ shouldThrow: boolean }> = ({ shouldThrow }) => {
  if (shouldThrow) {
    throw new Error('Simulated chart crash');
  }
  return <div>正常渲染內容</div>;
};

describe('ErrorBoundary', () => {
  it('catches child render errors and recovers on reset click', () => {
    const spy = vi.spyOn(console, 'error').mockImplementation(() => undefined);

    const Harness: React.FC = () => {
      const [broken, setBroken] = useState(true);
      return (
        <div>
          <button type="button" onClick={() => setBroken(false)}>
            修復狀態
          </button>
          <ErrorBoundary fallbackTitle="測試工作台異常">
            <Bomb shouldThrow={broken} />
          </ErrorBoundary>
        </div>
      );
    };

    render(<Harness />);
    expect(screen.getByRole('alert')).toBeInTheDocument();
    expect(screen.getByText('測試工作台異常')).toBeInTheDocument();
    expect(screen.getByText('Simulated chart crash')).toBeInTheDocument();

    fireEvent.click(screen.getByText('修復狀態'));
    fireEvent.click(screen.getByText('重新載入區塊'));
    expect(screen.getByText('正常渲染內容')).toBeInTheDocument();

    spy.mockRestore();
  });
});
