import { createContext, useContext, useState, useCallback } from "react";
import axios from "axios";

const AIContext = createContext(null);

/** API 基础地址 */
const API_BASE = "http://127.0.0.1:8000";

export function AIProvider({ children }) {
  const [aiLoading, setAiLoading] = useState(false);
  const [aiResult, setAiResult] = useState(null);
  const [aiHistory, setAiHistory] = useState([]);
  const [aiVisible, setAiVisible] = useState(true);

  /**
   * 统一的 AI 分析触发函数
   * @param {{ type: string, disease: string, [key: string]: any }} params
   */
  const triggerAnalysis = useCallback(async (params) => {
    setAiLoading(true);
    setAiResult(null);

    try {
      let response;

      switch (params.type) {
        case "graph":
          response = await axios.post(`${API_BASE}/ai/explain-graph`, {
            disease: params.disease,
            center_node: params.center_node,
            nodes: params.nodes,
            edges: params.edges,
          });
          break;

        case "cluster":
          response = await axios.post(`${API_BASE}/ai/explain-cluster`, {
            disease: params.disease,
            cluster_id: params.cluster_id,
            terms: params.terms,
          });
          break;

        case "region":
          response = await axios.post(`${API_BASE}/ai/explain-region`, {
            disease: params.disease,
            region_terms: params.region_terms,
          });
          break;

        case "disease":
          response = await axios.post(`${API_BASE}/ai/explain-disease`, {
            disease: params.disease,
          });
          break;

        default:
          throw new Error(`未知分析类型: ${params.type}`);
      }

      const data = response.data;

      if (data.success) {
        const result = {
          type: params.type,
          ...params,
          ...data.data,
          timestamp: new Date().toLocaleTimeString(),
        };

        setAiResult(result);

        // 追加到历史记录（保留最近 20 条）
        setAiHistory((prev) => [result, ...prev].slice(0, 20));
      } else {
        setAiResult({
          type: params.type,
          error: data.error || "AI 分析失败",
          timestamp: new Date().toLocaleTimeString(),
        });
      }
    } catch (error) {
      console.error("AI analysis error:", error);
      setAiResult({
        type: params.type,
        error: error.message || "请求失败，请检查后端服务",
        timestamp: new Date().toLocaleTimeString(),
      });
    } finally {
      setAiLoading(false);
    }
  }, []);

  const clearHistory = useCallback(() => {
    setAiHistory([]);
    setAiResult(null);
  }, []);

  const value = {
    aiLoading,
    aiResult,
    aiHistory,
    aiVisible,
    setAiVisible,
    triggerAnalysis,
    clearHistory,
  };

  return <AIContext.Provider value={value}>{children}</AIContext.Provider>;
}

/** Hook：在子组件中获取 AI Context */
export function useAI() {
  const ctx = useContext(AIContext);
  if (!ctx) {
    throw new Error("useAI 必须在 AIProvider 内部使用");
  }
  return ctx;
}

export default AIContext;
