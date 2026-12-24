"use client";

import { usePathname } from "next/navigation";
import Link from "next/link";
import {
  BarChart3,
  BookOpen,
  Cpu,
  Database,
  Home,
  MessageSquareText,
  Orbit,
  Search,
  Settings,
} from "lucide-react";
import { FloatingDock } from "@/components/aceternity/floating-dock";
import { cn } from "@/lib/utils";

const NAV_ITEMS = [
  { title: "Home", href: "/", icon: Home },
  { title: "Search", href: "/search", icon: Search },
  { title: "Ask Haystack", href: "/ask", icon: MessageSquareText },
  { title: "Library", href: "/knowledge", icon: Database },
  { title: "Knowledge Galaxy", href: "/galaxy", icon: Orbit },
  { title: "Analytics", href: "/analytics", icon: BarChart3 },
  { title: "System Flow", href: "/architecture", icon: Cpu },
  { title: "Docs", href: "/documentation", icon: BookOpen },
  { title: "Settings", href: "/settings", icon: Settings },
];

export function AppDock() {
  const pathname = usePathname();

  const dockItems = NAV_ITEMS.map(({ title, href, icon: Icon }) => {
    const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
    return {
      title,
      href,
      icon: (
        <Icon
          className={cn(
            "h-full w-full transition-colors duration-200",
            active ? "text-[var(--accent-primary)]" : "text-[var(--text-muted)]"
          )}
        />
      ),
    };
  });

  return (
    <nav
      aria-label="Primary application navigation"
      className="pointer-events-none fixed inset-x-0 bottom-3.5 z-40 flex justify-center px-3"
    >
      {/* Desktop: Official Aceternity FloatingDock with macOS icon magnification */}
      <div className="pointer-events-auto hidden md:block">
        <FloatingDock
          items={dockItems}
          desktopClassName="surface-glass rounded-full border border-[var(--border-subtle)] bg-[var(--bg-glass)] px-3.5 pb-2.5 pt-2 h-[3.85rem] items-end gap-2.5 shadow-[0_14px_40px_rgba(0,0,0,0.28)]"
          mobileClassName="hidden"
        />
      </div>

      {/* Mobile: Compact scrollable glossy pill bar */}
      <div className="pointer-events-auto flex max-w-full items-center gap-1 overflow-x-auto rounded-full px-2 py-1.5 surface-glass md:hidden">
        {NAV_ITEMS.map(({ title, href, icon: Icon }) => {
          const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
          return (
            <Link
              key={href}
              href={href}
              aria-label={title}
              aria-current={active ? "page" : undefined}
              className={cn(
                "relative flex shrink-0 items-center justify-center rounded-full p-2.5 transition",
                active
                  ? "bg-[var(--bg-selected)] text-[var(--accent-primary)] ring-1 ring-[var(--border-strong)]"
                  : "text-[var(--text-muted)] hover:text-[var(--text-primary)]"
              )}
            >
              <Icon className="h-4 w-4" />
            </Link>
          );
        })}
      </div>
    </nav>
  );
}
