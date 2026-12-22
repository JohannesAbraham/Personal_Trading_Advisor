import {
  BarChart3,
  BookOpen,
  ClipboardList,
  LayoutDashboard,
  Newspaper,
  TrendingUp,
} from "lucide-react";
import type { ComponentType } from "react";
import type { PageTab } from "../types/market";

interface NavigationBarProps {
  activeTab: PageTab;
  onSelect: (tab: PageTab) => void;
}

const TABS: Array<{ id: PageTab; label: string; icon: ComponentType<{ className?: string }> }> = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "intraday", label: "Intraday Signals", icon: BarChart3 },
  { id: "swing", label: "Swing Signals", icon: TrendingUp },
  { id: "news", label: "News & Filings", icon: Newspaper },
  { id: "rag", label: "Annual Report RAG", icon: BookOpen },
  { id: "tracker", label: "Signal Tracker & Logs", icon: ClipboardList },
];

export function NavigationBar({ activeTab, onSelect }: NavigationBarProps) {
  return (
    <nav className="border-b border-slate-800/80 bg-slate-950 px-4">
      <div className="mx-auto flex max-w-7xl gap-1 overflow-x-auto py-2">
        {TABS.map((tab) => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => onSelect(tab.id)}
              className={`inline-flex shrink-0 items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-medium transition ${
                isActive
                  ? "bg-slate-800 text-white shadow-sm ring-1 ring-slate-700"
                  : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {tab.label}
            </button>
          );
        })}
      </div>
    </nav>
  );
}
