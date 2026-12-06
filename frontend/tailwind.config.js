/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        obsidian: '#060a13',
        panel: '#0d1424',
        card: '#111b2e',
        borderline: '#1e2d4a',
        cyanbio: '#22d3ee',
        emeraldok: '#10b981',
        amberwarn: '#f59e0b',
        crimsonrisk: '#ef4444',
      },
      fontFamily: {
        sans: ['Inter', 'Noto Sans TC', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
    },
  },
  plugins: [],
};
