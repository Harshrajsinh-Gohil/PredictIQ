/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        brand: {
          50: "#eef4ff",
          100: "#dce6ff",
          200: "#bfd2ff",
          300: "#93b4ff",
          400: "#608cff",
          500: "#3b66f6",
          600: "#2848e3",
          700: "#2138c0",
          800: "#20329b",
          900: "#1f2f7a",
        },
      },
      fontFamily: {
        sans: ["Inter", "Segoe UI", "system-ui", "-apple-system", "sans-serif"],
      },
    },
  },
  plugins: [],
};
