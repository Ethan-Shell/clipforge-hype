/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        studio: {
          bg: "#09090b",
          panel: "#111115",
          card: "#18181d",
          border: "#27272f",
          accent: "#6366f1",
          accentHover: "#4f46e5",
        },
      },
    },
  },
  plugins: [],
};
