import { useEffect, useRef, useState } from "react";
import axios from "axios";
import { Selection, Lightning } from "@phosphor-icons/react";
import { useAI } from "../context/AIContext";

const DISEASES = ["diabetes", "lung_cancer", "hepatitis", "gastroenteritis", "hypertension"];
const CLUSTER_COLORS = ["#06b6d4", "#a78bfa", "#f59e0b", "#34d399", "#60a5fa"];

export default function EmbeddingView() {
  const chartRef = useRef(null);
  const chartInstance = useRef(null);

  const [echartsReady, setEchartsReady] = useState(false);
  const [disease, setDisease] = useState("diabetes");
  const rawDataRef = useRef([]);
  const [brushMode, setBrushMode] = useState(false);
  const brushedTermsRef = useRef([]);

  const { triggerAnalysis } = useAI();

  /* Dynamic ECharts import */
  useEffect(() => {
    let cancelled = false;
    import("echarts")
      .then(() => { if (!cancelled) setEchartsReady(true); })
      .catch(console.error);
    return () => { cancelled = true; };
  }, []);

  useEffect(() => {
    if (!echartsReady) return;

    let disposed = false;

    (async () => {
      const echarts = await import("echarts");
      if (disposed || !chartRef.current) return;

      chartInstance.current = echarts.init(chartRef.current);
      loadEmbedding(disease);

      chartInstance.current.on("brushEnd", () => {
        try {
          const opt = chartInstance.current.getOption();
          const data = opt.series?.[0]?.data || [];
          brushedTermsRef.current = data
            .filter((d) => d.selected || d.itemStyle?.colorAlpha !== 0.1)
            .map((d) => d.name);
        } catch { /* ignore */ }
      });
    })();

    const onResize = () => chartInstance.current?.resize();
    window.addEventListener("resize", onResize);

    return () => {
      disposed = true;
      window.removeEventListener("resize", onResize);
      chartInstance.current?.dispose();
    };
  }, [echartsReady]);

  useEffect(() => { loadEmbedding(disease); }, [disease]);

  const loadEmbedding = async (name) => {
    if (!chartInstance.current) return;
    try {
      chartInstance.current.showLoading();
      const res = await axios.get(`http://127.0.0.1:8000/embedding/${name}`);
      const data = res.data;
      rawDataRef.current = data;

      const mapped = data.map((item) => ({
        value: [item.x, item.y],
        name: item.name,
        cluster: item.cluster,
        symbolSize: item.symbolSize || 7,
        itemStyle: { color: CLUSTER_COLORS[item.cluster % CLUSTER_COLORS.length] },
        label: { show: true, formatter: item.name, color: "#e4ecf2", fontSize: 11, fontFamily: "Noto Sans" },
      }));

      const applyBrush = brushMode
        ? {
            brush: {
              toolbox: ["rect", "polygon", "clear"],
              brushLink: "all",
              throttleType: "debounce",
              throttleDelay: 300,
              outOfBrush: { colorAlpha: 0.06 },
            },
            toolbox: {
              feature: { brush: { type: ["rect", "polygon", "clear"] } },
              right: 16,
              top: 8,
              iconStyle: { borderColor: "#8899ab" },
            },
          }
        : { brush: { toolbox: [] }, toolbox: undefined };

      chartInstance.current.setOption({
        backgroundColor: "transparent",
        title: { show: false },
        tooltip: {
          backgroundColor: "rgba(14,19,27,0.96)",
          borderColor: "rgba(255,255,255,0.1)",
          textStyle: { color: "#e4ecf2", fontSize: 13, fontFamily: "Noto Sans" },
          formatter: (p) => `<b>${p.data.name}</b><br/><span style="color:#8899ab">Cluster ${p.data.cluster}</span>`,
        },
        ...applyBrush,
        xAxis: { show: false },
        yAxis: { show: false },
        series: [{ type: "scatter", emphasis: { focus: "series", scale: true }, data: mapped }],
      }, { notMerge: !brushMode });

      chartInstance.current.hideLoading();
    } catch (e) { console.error(e); }
  };

  const toggleBrush = () => {
    const next = !brushMode;
    setBrushMode(next);
    if (!chartInstance.current) return;

    if (next) {
      chartInstance.current.setOption({
        brush: { toolbox: ["rect", "polygon", "clear"], brushLink: "all", throttleType: "debounce", throttleDelay: 300, outOfBrush: { colorAlpha: 0.06 } },
        toolbox: { feature: { brush: { type: ["rect", "polygon", "clear"] } }, right: 16, top: 8, iconStyle: { borderColor: "#8899ab" } },
      });
    } else {
      chartInstance.current.dispatchAction({ type: "takeGlobalCursor", key: "brush", brushOption: { brushType: false } });
      chartInstance.current.setOption({ brush: { toolbox: [] }, toolbox: undefined });
    }
  };

  const handleAnalyze = () => {
    const terms = brushedTermsRef.current;
    if (!terms?.length) return;
    triggerAnalysis({ type: "region", disease, region_terms: terms });
  };

  return (
    <div className="graph-container">
      <header className="toolbar">
        <div className="toolbar__left">
          <h2 className="toolbar__title">Semantic Space</h2>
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

          <button className={`btn ${brushMode ? "btn--accent" : "btn--ghost"}`} onClick={toggleBrush}>
            <Selection size={16} weight="bold" />
            {brushMode ? "On" : "Box Select"}
          </button>

          {brushMode && (
            <button className="btn btn--primary" onClick={handleAnalyze}>
              <Lightning size={16} weight="fill" />
              Analyze Region
            </button>
          )}
        </div>
      </header>

      <div className="chart-area" ref={chartRef}>
        {!echartsReady && (
          <div className="chart-loading">
            <div className="loading-spinner" />
            <span>Loading visualization engine...</span>
          </div>
        )}
      </div>
    </div>
  );
}
