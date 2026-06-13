import { lazy, Suspense } from "react";
import { BrowserRouter, Routes, Route, NavLink } from "react-router-dom";
import { Graph, ChartScatter, SquaresFour } from "@phosphor-icons/react";
import { AIProvider } from "./context/AIContext";
import AIPanel from "./components/AIPanel";
import "./App.css";

const GraphPage = lazy(() => import("./pages/GraphPage"));
const EmbeddingPage = lazy(() => import("./pages/EmbeddingPage"));
const ClusterPage = lazy(() => import("./pages/ClusterPage"));

function PageLoading() {
  return (
    <div className="page-loading">
      <div className="loading-spinner" />
      <span>Loading...</span>
    </div>
  );
}

const NAV_ITEMS = [
  { to: "/", label: "Knowledge Graph", Icon: Graph },
  { to: "/embedding", label: "Semantic Space", Icon: ChartScatter },
  { to: "/cluster", label: "Cluster Analysis", Icon: SquaresFour },
];

function LogoMark() {
  return (
    <div className="logo-mark">
      <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
        <circle cx="9" cy="9" r="7.5" stroke="currentColor" strokeWidth="1.8" />
        <circle cx="9" cy="9" r="2.5" fill="currentColor" opacity="0.35" />
      </svg>
    </div>
  );
}

export default function App() {
  return (
    <AIProvider>
      <BrowserRouter>
        <div className="app-shell bg-surface-0 text-text-primary">

          <aside className="sidebar" aria-label="Main navigation">
            <div className="sidebar-header">
              <LogoMark />
              <div className="logo-text">
                <span className="logo-title">DiaWordEmb</span>
                <span className="logo-subtitle">Semantic Knowledge Graph</span>
              </div>
            </div>

            <nav className="sidebar-nav">
              {NAV_ITEMS.map(({ to, label, Icon }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={to === "/"}
                  className={({ isActive }) =>
                    `nav-item ${isActive ? "nav-item--active" : ""}`
                  }
                >
                  <Icon size={20} weight="duotone" />
                  <span>{label}</span>
                </NavLink>
              ))}
            </nav>
          </aside>

          <main className="main-content">
            <Suspense fallback={<PageLoading />}>
              <Routes>
                <Route path="/" element={<GraphPage />} />
                <Route path="/embedding" element={<EmbeddingPage />} />
                <Route path="/cluster" element={<ClusterPage />} />
              </Routes>
            </Suspense>
          </main>

          <AIPanel />
        </div>
      </BrowserRouter>
    </AIProvider>
  );
}
