import type { Metadata } from "next";
import { Inter, JetBrains_Mono, Space_Grotesk } from "next/font/google";
import "./globals.css";
import { PreferencesProvider } from "@/providers/preferences-provider";
import { TopHeader } from "@/components/layout/top-header";
import { AppDock } from "@/components/navigation/app-dock";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const spaceGrotesk = Space_Grotesk({
  subsets: ["latin"],
  variable: "--font-space-grotesk",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "HAYSTACK — Knowledge Intelligence Platform",
  description:
    "Intelligent document search, ML relevance ranking, and extractive question answering powered by Haystack AI.",
};

const themeInitScript = `
(function() {
  try {
    var saved = localStorage.getItem('haystack-theme');
    var allowed = ['violet-studio', 'obsidian-luxe', 'olive-matrix', 'crimson-noir', 'arctic-glass'];
    var t = allowed.indexOf(saved) >= 0 ? saved : 'violet-studio';
    document.documentElement.setAttribute('data-theme', t);
  } catch (e) {
    document.documentElement.setAttribute('data-theme', 'violet-studio');
  }
})();
`;

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      data-theme="violet-studio"
      suppressHydrationWarning
      className={`${inter.variable} ${spaceGrotesk.variable} ${jetbrainsMono.variable}`}
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeInitScript }} />
      </head>
      <body className="ambient-backdrop min-h-screen font-sans antialiased">
        <PreferencesProvider>
          <TopHeader />
          <main className="min-h-[calc(100vh-4.5rem)] pb-28">{children}</main>
          <AppDock />
        </PreferencesProvider>
      </body>
    </html>
  );
}
