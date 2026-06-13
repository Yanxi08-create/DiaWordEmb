import { Brain, Plus, X, Trash } from "@phosphor-icons/react";
import { useAI } from "../context/AIContext";
import "./AIPanel.css";

const TYPE_LABELS = {
  graph: "Subgraph Analysis",
  cluster: "Cluster Analysis",
  region: "Region Analysis",
  disease: "Disease Profile",
};

export default function AIPanel() {
  const { aiLoading, aiResult, aiHistory, aiVisible, setAiVisible, clearHistory } = useAI();

  if (!aiVisible) {
    return (
      <div className="ai-panel-trigger" onClick={() => setAiVisible(true)} title="Expand AI Panel">
        <Brain size={22} weight="duotone" />
        <span className="ai-panel-trigger__label">ANALYSIS</span>
      </div>
    );
  }

  return (
    <aside className="ai-panel" aria-label="AI Analysis Panel">
      <div className="ai-panel__header">
        <div className="ai-panel__header-left">
          <Brain size={20} weight="duotone" color="var(--color-accent)" />
          <h3 className="ai-panel__title">Semantic Analysis</h3>
        </div>

        <div className="ai-panel__actions">
          <button className="ai-panel__action-btn" onClick={clearHistory} title="Clear history">
            <Trash size={13} weight="bold" />
          </button>
          <button className="ai-panel__action-btn" onClick={() => setAiVisible(false)} title="Collapse panel">
            <X size={13} weight="bold" />
          </button>
        </div>
      </div>

      <div className="ai-panel__body">
        {aiLoading && (
          <div className="ai-panel__loading">
            <div className="ai-panel__spinner" />
            <p className="ai-panel__loading-text">Analyzing semantic structure...</p>
          </div>
        )}

        {!aiLoading && aiResult && (
          <div className="ai-panel__result">
            <div className="ai-panel__meta">
              {TYPE_LABELS[aiResult.type] || "Analysis"} &middot; {aiResult.timestamp}
            </div>

            {aiResult.error ? (
              <div className="ai-panel__error">{aiResult.error}</div>
            ) : (
              <div className="ai-panel__explanation">{aiResult.explanation}</div>
            )}
          </div>
        )}

        {!aiLoading && !aiResult && (
          <div className="ai-panel__empty">
            <Brain size={36} weight="duotone" color="var(--color-text-muted)" opacity={0.3} />
            <p className="ai-panel__empty-text">
              Select a node, brush a region, or click a cluster card to trigger semantic analysis.
            </p>
          </div>
        )}

        {aiHistory.length > 1 && (
          <div className="ai-panel__history">
            <div className="ai-panel__history-header">History ({aiHistory.length})</div>
            {aiHistory.slice(1).map((item, i) => (
              <div
                key={i}
                className="ai-panel__history-item"
                title={item.error || item.explanation?.substring(0, 200)}
              >
                <span className="ai-panel__history-time">{item.timestamp}</span>
                <span className="ai-panel__history-type">
                  {TYPE_LABELS[item.type] || "Analysis"}
                  {item.center_node && ` &middot; ${item.center_node}`}
                  {item.cluster_id !== undefined && ` &middot; Cluster ${item.cluster_id}`}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>
    </aside>
  );
}
