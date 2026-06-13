import { useEffect, useState } from "react";
import axios from "axios";
import { Sparkle } from "@phosphor-icons/react";
import { useAI } from "../context/AIContext";
import "./ClusterPage.css";

const DISEASES = ["diabetes", "lung_cancer", "hepatitis", "gastroenteritis", "hypertension"];
const CLUSTER_COLORS = ["#06b6d4", "#a78bfa", "#f59e0b", "#34d399", "#60a5fa"];

export default function ClusterPage() {
  const { triggerAnalysis } = useAI();
  const [clusters, setClusters] = useState([]);
  const [disease, setDisease] = useState("diabetes");

  useEffect(() => { loadClusters(); }, [disease]);

  const loadClusters = async () => {
    try {
      const res = await axios.get(`http://127.0.0.1:8000/embedding/${disease}`);
      const data = res.data;
      const map = {};
      data.forEach((item) => {
        if (!map[item.cluster]) map[item.cluster] = [];
        map[item.cluster].push(item.name);
      });
      const result = Object.keys(map)
        .map((cid) => ({
          cluster: parseInt(cid),
          words: map[cid].slice(0, 15),
          size: map[cid].length,
        }))
        .sort((a, b) => b.size - a.size);
      setClusters(result);
    } catch (e) { console.error(e); }
  };

  return (
    <div className="cluster-container">
      <header className="toolbar">
        <div className="toolbar__left">
          <h2 className="toolbar__title">Cluster Analysis</h2>
        </div>

        <div className="toolbar__right">
          <div className="disease-pills">
            {DISEASES.map((d) => (
              <button
                key={d}
                className={`disease-pill ${disease === d ? "disease-pill--active" : ""}`}
                onClick={() => setDisease(d)}
              >
                {d.replace("_", " ")}
              </button>
            ))}
          </div>
        </div>
      </header>

      <div className="cluster-content">
        <div className="cluster-summary">
          <span className="cluster-summary__count">{clusters.length}</span>
          <span className="cluster-summary__label">semantic clusters</span>
        </div>

        <div className="cluster-grid">
          {clusters.map((c, i) => {
            const accent = CLUSTER_COLORS[i % CLUSTER_COLORS.length];
            return (
              <article key={c.cluster} className="cluster-card">
                <div className="cluster-card__header">
                  <span className="cluster-card__badge" style={{ background: accent, color: "#080c12" }}>
                    Cluster {c.cluster}
                  </span>
                  <span className="cluster-card__size">{c.size} terms</span>
                </div>

                <div className="cluster-card__words">
                  {c.words.map((word) => (
                    <span key={word} className="cluster-card__word">{word}</span>
                  ))}
                </div>

                <button
                  className="cluster-card__btn"
                  onClick={() => triggerAnalysis({
                    type: "cluster", disease, cluster_id: c.cluster, terms: c.words,
                  })}
                >
                  <Sparkle size={14} weight="fill" />
                  Analyze Cluster
                </button>
              </article>
            );
          })}
        </div>
      </div>
    </div>
  );
}
