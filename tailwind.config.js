/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    colors: {
      transparent: 'transparent',
      current: 'currentColor',
      paper: '#F4EFE6',
      ink: '#0B1B2B',
      signal: '#E8590C',
      sky: '#6B8FA8',
    },
    fontFamily: {
      serif: ['"Fraunces"'],
      mono: ['"JetBrains Mono"'],
      sans: ['"Fraunces"'],
    },
    screens: {
      obs: '700px',
      lg: '1080px',
      xl: '1280px',
    },
  },
  plugins: [],
};
