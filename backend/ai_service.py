"""
AI 语义分析服务 —— 多 LLM 提供商支持

通过环境变量配置，支持所有 OpenAI 兼容接口：
  - DeepSeek：  LLM_BASE_URL=https://api.deepseek.com      LLM_MODEL=deepseek-chat
  - 硅基流动：  LLM_BASE_URL=https://api.siliconflow.cn/v1  LLM_MODEL=deepseek-ai/DeepSeek-V3
  - Ollama：    LLM_BASE_URL=http://localhost:11434/v1      LLM_MODEL=qwen2.5:7b
  - OpenAI：    LLM_BASE_URL=https://api.openai.com/v1      LLM_MODEL=gpt-4o

环境变量：
  LLM_API_KEY   — API 密钥（必填）
  LLM_BASE_URL  — API 地址（必填）
  LLM_MODEL     — 模型名称（必填）
"""

import os
from openai import AsyncOpenAI

# =========================================
# LLM 客户端配置（通过环境变量，不绑定任何特定厂商）
# =========================================

_client: AsyncOpenAI | None = None
_config: dict | None = None


def _get_config() -> dict:
    """读取 LLM 配置"""
    global _config
    if _config is None:
        api_key = os.getenv("LLM_API_KEY")
        base_url = os.getenv("LLM_BASE_URL")
        model = os.getenv("LLM_MODEL")

        if not api_key:
            raise RuntimeError("未设置环境变量 LLM_API_KEY")
        if not base_url:
            raise RuntimeError("未设置环境变量 LLM_BASE_URL")
        if not model:
            raise RuntimeError("未设置环境变量 LLM_MODEL")

        _config = {
            "api_key": api_key,
            "base_url": base_url,
            "model": model,
        }
    return _config


def _get_client() -> AsyncOpenAI:
    """延迟初始化客户端"""
    global _client
    if _client is None:
        cfg = _get_config()
        _client = AsyncOpenAI(
            api_key=cfg["api_key"],
            base_url=cfg["base_url"],
            timeout=60.0,
        )
    return _client


def _get_model() -> str:
    """获取当前模型名"""
    return _get_config()["model"]

# =========================================
# System Prompt
# =========================================

SYSTEM_PROMPT = (
    "You are a Biomedical Semantic Analyst specializing in interpreting "
    "word embedding structures derived from PubMed medical literature.\n\n"
    "Your role is NOT to generate medical knowledge from scratch. "
    "Instead, you interpret semantic structures that NLP algorithms "
    "have already discovered in medical text corpora.\n\n"
    "Guidelines:\n"
    "1. Identify the unifying medical theme of the given terms\n"
    "2. Explain why these terms are semantically close in the embedding space\n"
    "3. Describe potential clinical or pathological relationships\n"
    "4. Use precise biomedical terminology\n"
    "5. Be concise but insightful (2-4 paragraphs)\n"
    "6. If terms clearly belong to multiple sub-themes, point them out\n"
    "7. Never fabricate medical facts — focus on interpreting the "
    "semantic proximity revealed by the embedding model\n\n"
    "Respond in Chinese (中文)."
)

# =========================================
# Prompt 模板
# =========================================

GRAPH_PROMPT = (
    "疾病上下文：{disease}\n"
    "中心术语：{center_node}\n\n"
    "子图节点：\n"
    "{nodes}\n\n"
    "边（含余弦相似度）：\n"
    "{edges}\n\n"
    "请分析：\n"
    "1. 这些术语围绕什么医学主题？\n"
    "2. 相似度分值揭示了哪些关键关系？\n"
    "3. 这个语义簇的临床意义是什么？"
)

CLUSTER_PROMPT = (
    "疾病上下文：{disease}\n"
    "聚类大小：{size} 个术语\n\n"
    "聚类中的术语：\n"
    "{terms}\n\n"
    "请分析：\n"
    "1. 为这个聚类起一个简洁的主题标签（3-5 个词，中文）\n"
    "2. 这个聚类代表什么医学领域？\n"
    "3. 这些术语与 {disease} 有什么关系？"
)

REGION_PROMPT = (
    "疾病上下文：{disease}\n\n"
    "从 embedding 空间中选中的术语：\n"
    "{terms}\n\n"
    "请分析：\n"
    "1. 这个区域的主导医学主题是什么？\n"
    "2. 是否有多个子主题？如有请一一指出\n"
    "3. 这个区域与 {disease} 整体语义空间的关系是什么？"
)

DISEASE_PROMPT = (
    "疾病：{disease}\n\n"
    "语义空间概览：\n"
    "- 总词汇量：{vocab_size}\n"
    "- 聚类数量：{cluster_count}\n"
    "- 聚类摘要：\n"
    "{clusters_summary}\n\n"
    "- Top 术语（全局）：\n"
    "{top_terms}\n\n"
    "请提供一份完整的疾病语义画像：\n"
    "1. 该疾病语义结构的总体概述\n"
    "2. 主要语义区域及其医学意义\n"
    "3. 语义空间揭示的关键共病、机制或并发症\n"
    "4. 语义空间中值得注意的空白或缺口"
)

# =========================================
# 统一调用封装
# =========================================


async def _llm_chat(system_prompt: str, user_prompt: str) -> str:
    """调用 LLM API，返回模型回复文本"""
    client = _get_client()
    model = _get_model()

    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
        max_tokens=1024,
    )

    return response.choices[0].message.content.strip()


# =========================================
# 顶层调用函数
# =========================================


async def explain_graph(
    disease: str,
    center_node: str,
    nodes: list[str],
    edges: list[dict],
) -> str:
    """解释知识图谱子图的语义关系"""
    nodes_text = "\n".join(f"  - {n}" for n in nodes)

    edges_text = "\n".join(
        f"  {e['source']} -> {e['target']} (相似度: {e['value']})"
        for e in edges
    )

    user_prompt = GRAPH_PROMPT.format(
        disease=disease,
        center_node=center_node,
        nodes=nodes_text,
        edges=edges_text,
    )

    return await _llm_chat(SYSTEM_PROMPT, user_prompt)


async def explain_cluster(
    disease: str,
    cluster_id: int,
    terms: list[str],
) -> str:
    """解释 KMeans 聚类的医学主题"""
    terms_text = "\n".join(f"  - {t}" for t in terms)

    user_prompt = CLUSTER_PROMPT.format(
        disease=disease,
        size=len(terms),
        terms=terms_text,
    )

    return await _llm_chat(SYSTEM_PROMPT, user_prompt)


async def explain_region(
    disease: str,
    region_terms: list[str],
) -> str:
    """解释 t-SNE embedding 空间中某个区域的语义"""
    terms_text = "\n".join(f"  - {t}" for t in region_terms)

    user_prompt = REGION_PROMPT.format(
        disease=disease,
        terms=terms_text,
    )

    return await _llm_chat(SYSTEM_PROMPT, user_prompt)


async def explain_disease(
    disease: str,
    profile_data: dict,
) -> str:
    """总结整个疾病的语义结构画像"""
    clusters = profile_data.get("top_clusters", [])
    clusters_text = "\n".join(
        f"  聚类 {c['cluster']}（{c['size']} 词）：{', '.join(c['words'][:8])}"
        for c in clusters
    )

    top_terms = profile_data.get("top_terms", [])
    top_terms_text = ", ".join(top_terms[:30])

    stats = profile_data.get("semantic_statistics", {})

    user_prompt = DISEASE_PROMPT.format(
        disease=disease,
        vocab_size=stats.get("vocabulary_size", "未知"),
        cluster_count=stats.get("cluster_count", len(clusters)),
        clusters_summary=clusters_text,
        top_terms=top_terms_text,
    )

    return await _llm_chat(SYSTEM_PROMPT, user_prompt)
