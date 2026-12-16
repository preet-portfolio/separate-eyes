import type { Viewport } from "next";
import "./globals.css";

export const viewport: Viewport = { colorScheme: "light" };

export default function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en-GB">
      <body>{children}</body>
    </html>
  );
}
