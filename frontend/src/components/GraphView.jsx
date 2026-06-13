import { useEffect, useRef, useState } from "react";
import axios from "axios";
import { MagnifyingGlass } from "@phosphor-icons/react";
import { useAI } from "../context/AIContext";
import "./GraphView.css";

const DISEASES = ["diabetes", "lung_cancer", "hepatitis", "gastroenteritis", "hypertension"];

export default function GraphView() {
  const chartRef = useRef(null);
  const chartInstance = useRef(null);

  const [echartsReady, setEchartsReady] = useState(false);
  const [disease, setDisease] = useState("diabetes");
  const diseaseRef = useRef(disease);
  const [searchWord, setSearchWord] = useState("");
  const [graphData, setGraphData] = useState(null);

  const { triggerAnalysis } = useAI();

  useEffect(() => { diseaseRef.current = disease; }, [disease]);

  /* Dynamic ECharts import */
  useEffect(() => {
    let cancelled = false;
    import("echarts")
      .then(() => { if (!cancelled) setEchartsReady(true); })
      .catch(console.error);
    return () => { cancelled = true; };
  }, []);

  /* Init chart after ECharts loads */
  useEffect(() => {
    if (!echartsReady || !chartRef.current) return;

    let disposed = false;

    (async () => {
      const echarts = await import("echarts");
      if (disposed || !chartRef.current) return;

      chartInstance.current = echarts.init(chartRef.current);
      loadGraph(disease);

      chartInstance.current.on("click", handleNodeClick);
      chartInstance.current.on("dblclick", handleNodeDblClick);
    })();

    const onResize = () => chartInstance.current?.resize();
    window.addEventListener("resize", onResize);

    return () => {
      disposed = true;
      window.removeEventListener("resize", onResize);
      chartInstance.current?.dispose();
    };
  }, [echartsReady]);

  /* Disease change */
  useEffect(() => { loadGraph(disease); }, [disease]);

  /* Handlers */
  const handleNodeClick = async (params) => {
    if (params.dataType !== "node") return;
    try {
      const res = await axios.get(`http://127.0.0.1:8000/similar/${diseaseRef.current}/${params.data.name}`);
      const newGraph = res.data;
      const opt = chartInstance.current.getOption();
      const nodes = opt.series[0].data;
      const links = opt.series[0].links;
      const existing = new Set(nodes.map((n) => n.id));
      newGraph.nodes.forEach((n) => { if (!existing.has(n.id)) nodes.push(n); });
      newGraph.links.forEach((l) => links.push(l));
      chartInstance.current.setOption({ series: [{ data: nodes, links }] });
    } catch (e) { console.error(e); }
  };

  const handleNodeDblClick = (params) => {
    if (params.dataType !== "node") return;
    const clicked = params.data.name;
    const opt = chartInstance.current.getOption();
    const allNodes = opt.series[0].data || [];
    const allLinks = opt.series[0].links || [];

    const nameOf = (v) => (typeof v === "string" ? v : v?.name || v?.id || "");
    const related = allLinks.filter((l) => nameOf(l.source) === clicked || nameOf(l.target) === clicked);
    const neighbors = new Set([clicked]);
    related.forEach((e) => { neighbors.add(nameOf(e.source)); neighbors.add(nameOf(e.target)); });

    triggerAnalysis({
      type: "graph",
      disease: diseaseRef.current,
      center_node: clicked,
      nodes: allNodes.filter((n) => neighbors.has(n.id || n.name)).map((n) => n.name),
      edges: related.map((e) => ({ source: nameOf(e.source), target: nameOf(e.target), value: e.value || 0 })),
    });
  };

  const loadGraph = async (diseaseName) => {
    if (!chartInstance.current) return;
    try {
      chartInstance.current.showLoading();
      const res = await axios.get(`http://127.0.0.1:8000/graph/${diseaseName}`);
      const graph = res.data;
      setGraphData(graph);

      chartInstance.current.setOption({
        backgroundColor: "transparent",
        title: { show: false },
        tooltip: {
          trigger: "item",
          backgroundColor: "rgba(14,19,27,0.96)",
          borderColor: "rgba(255,255,255,0.1)",
          textStyle: { color: "#e4ecf2", fontSize: 13, fontFamily: "Noto Sans" },
          formatter: (p) =>
            p.dataType === "node"
              ? `<b>${p.data.name}</b><br/><span style="color:#8899ab">Category ${p.data.category}</span>`
              : `${p.data.source} &rarr; ${p.data.target}<br/><span style="color:#8899ab">Similarity: ${p.data.value.toFixed(3)}</span>`,
        },
        legend: [{
          data: ["Disease", "Primary", "Secondary"],
          textStyle: { color: "#8899ab", fontSize: 11, fontFamily: "Figtree" },
          top: 10,
          left: "center",
          itemWidth: 10,
          itemHeight: 10,
        }],
        animationDuration: 1000,
        animationEasingUpdate: "cubicInOut",
        series: [{
          name: "MedicalGraph",
          type: "graph",
          layout: "force",
          roam: true,
          draggable: true,
          focusNodeAdjacency: true,
          data: graph.nodes,
          links: graph.links,
          categories: [{ name: "Disease" }, { name: "Primary" }, { name: "Secondary" }],
          label: {
            show: true,
            color: "#e4ecf2",
            fontSize: 13,
            fontFamily: "Noto Sans",
            position: "right",
            distance: 5,
          },
          labelLayout: {
            hideOverlap: true,
            moveOverlap: "shiftY",
          },
          force: {
            repulsion: 600,
            edgeLength: [100, 280],
            gravity: 0.12,
            layoutAnimation: true,
          },
          lineStyle: { color: "source", curveness: 0.2, opacity: 0.45, width: 1.2 },
          emphasis: { focus: "adjacency", lineStyle: { width: 5, opacity: 1 } },
          itemStyle: { borderColor: "rgba(255,255,255,0.18)", borderWidth: 1 },
          symbolSize: (_, p) => p.data.symbolSize,
        }],
      });

      chartInstance.current.hideLoading();
    } catch (e) { console.error(e); }
  };

  const searchNode = () => {
    if (!graphData) return;
    const kw = searchWord.toLowerCase();
    const idx = graphData.nodes.findIndex((n) => n.name.toLowerCase().includes(kw));
    if (idx === -1) return;
    chartInstance.current.dispatchAction({ type: "focusNodeAdjacency", seriesIndex: 0, dataIndex: idx });
  };

  return (
    <div className="graph-container">
      <header className="toolbar">
        <div className="toolbar__left">
          <h2 className="toolbar__title">Knowledge Graph</h2>
        </div>

        <div className="toolbar__center">
          <div className="search-wrap">
            <MagnifyingGlass size={15} weight="bold" className="search-icon" />
            <input
              type="text"
              placeholder="Search terms..."
              value={searchWord}
              onChange={(e) => setSearchWord(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && searchNode()}
              className="search-input"
            />
          </div>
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

      <div className="chart-area" ref={chartRef}>
        {!echartsReady && (
          <div className="chart-loading">
            <div className="loading-spinner" />
            <span>Loading visualization engine...</span>
          </div>
        )}
      </div>

      {graphData && (
        <div className="graph-info-popover">
          {graphData.nodes.length} nodes &middot; {graphData.links.length} edges &middot; {disease.replace("_", " ")}
        </div>
      )}
    </div>
  );
}
