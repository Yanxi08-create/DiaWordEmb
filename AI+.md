# AI Semantic Copilot 功能设计文档（Vibe Coding Prompt）

你正在开发一个：

# AI Medical Semantic Discovery Platform

系统基于：

* Word2Vec 医学术语向量
* 知识图谱（Graph）
* t-SNE 语义空间
* KMeans 聚类

目标不是普通聊天机器人，而是：

# AI 驱动的医学语义理解与知识发现系统

系统中的 AI 不负责直接回答医学知识，而是：

# 解释系统已经发现的语义结构

即：

```text id="l72wtv"
Semantic Structure → Natural Language Interpretation
```

AI 作为：

# Semantic Copilot（语义副驾驶）

辅助用户理解：

* 医学术语关系
* 聚类主题
* embedding 空间
* 疾病语义结构
* 潜在知识模式

---

# 一、核心设计思想

传统 AI：

```text id="9v8vpf"
用户输入问题
→ AI从文档找答案
```

本系统：

```text id="rbqmg4"
系统先通过NLP算法发现语义结构
→ AI再解释这些结构
```

即：

# AI 不是知识来源

而是：

# 语义解释器（Semantic Interpreter）

---

# 二、AI 功能总目标

系统中的 AI 需要具备：

---

# 1. 局部语义解释能力

解释：

* 某个节点
* 某条边
* 某个子图

之间的医学语义关系。

---

# 2. 聚类语义解释能力

解释：

* 某个 KMeans cluster
* cluster 的主题
* cluster 的医学意义

---

# 3. 全局疾病语义画像能力

总结：

* 某种疾病整体语义结构
* 主要语义区域
* 主要并发症
* 主要代谢机制

---

# 4. 交互式 AI 分析能力

用户：

* 点击节点
* 框选区域
* 拖拽 embedding 区域

AI：

自动分析用户选择的语义结构。

---

# 三、系统架构

整体架构：

```text id="t0u2mg"
Medical Corpus
      ↓
Word2Vec Embedding
      ↓
Semantic Structure Extraction
(Graph / t-SNE / KMeans)
      ↓
Frontend Interactive Selection
      ↓
Structured Semantic JSON
      ↓
LLM Semantic Reasoning
      ↓
AI Natural Language Explanation
```

---

# 四、AI 功能模块

---

# 模块1：Graph Relation Explanation

---

# 功能目标

解释：

* 节点之间为什么相关
* 某个局部 graph 的语义主题
* 某个节点周围的医学含义

---

# 用户交互

用户：

* 点击节点
* Hover节点
* 框选 graph 子区域

---

# 前端发送的数据

```json id="1nh3pw"
{
  "type": "subgraph",

  "center_node": "diabetes",

  "nodes": [
    "diabetes",
    "insulin",
    "glucose",
    "obesity"
  ],

  "edges": [
    ["diabetes","insulin",0.82],
    ["diabetes","glucose",0.79],
    ["diabetes","obesity",0.74]
  ]
}
```

---

# AI 目标

AI 需要：

* 识别这些术语的共同医学主题
* 推断它们之间的潜在关系
* 生成自然语言解释

---

# AI 输出示例

```text id="8u58dq"
该语义子图主要反映糖尿病相关代谢异常，
涉及胰岛素调控、血糖失衡以及肥胖风险因素。
这些术语在医学语义空间中高度接近，
表明它们在临床与病理机制中存在强关联。
```

---

# 模块2：Cluster Semantic Explanation

---

# 功能目标

解释：

* 某个 cluster 的主题
* cluster 的医学语义
* cluster 代表的疾病子领域

---

# 用户交互

用户：

* 点击 Cluster
* Hover Cluster
* 在 Cluster Analysis 页面点击某个簇

---

# 前端发送的数据

```json id="kdhbd1"
{
  "cluster_id": 2,

  "terms": [
    "stroke",
    "hypertension",
    "atherosclerosis",
    "vascular",
    "cardiovascular"
  ]
}
```

---

# AI 目标

AI 需要：

* 自动识别 cluster 主题
* 生成 cluster 标签
* 解释 cluster 的医学意义

---

# AI 输出示例

```text id="k2ut0z"
该语义簇主要表示心脑血管疾病相关语义群，
涉及高血压、动脉硬化以及卒中风险。
这些术语在 embedding 空间中聚集，
说明它们具有较强的临床关联性。
```

---

# 模块3：Semantic Region Explanation

---

# 功能目标

解释：

* t-SNE 空间中的某个区域
* embedding 中的语义聚集区域

---

# 用户交互

用户：

* 在 embedding 空间框选区域
* Brush selection

---

# 前端发送的数据

```json id="e8kqfe"
{
  "region_terms": [
    "glucose",
    "insulin",
    "metformin",
    "obesity",
    "lipid"
  ]
}
```

---

# AI 输出示例

```text id="gub8gq"
该区域主要聚集糖代谢与代谢综合征相关术语，
涉及胰岛素调控、脂质代谢以及肥胖相关机制。
```

---

# 模块4：Disease Semantic Profile

---

# 功能目标

让 AI 总结：

# 整个疾病语义结构

---

# 用户交互

用户点击：

```text id="2v8v4s"
Analyze Disease
```

---

# 后端发送的数据

```json id="y7e8jr"
{
  "disease": "diabetes",

  "top_clusters": [...],

  "top_terms": [...],

  "semantic_statistics": {...}
}
```

---

# AI 输出示例

```text id="p3oglh"
糖尿病的语义空间主要由：

1. 胰岛素调控
2. 葡萄糖代谢
3. 心血管并发症
4. 炎症与肥胖

四个主要语义区域构成。

这些区域共同反映了糖尿病在代谢异常、
血管风险以及慢性炎症中的复杂病理机制。
```

---

# 五、核心交互理念

系统中的 AI：

# 不直接读取截图

而是：

# 接收结构化语义数据

例如：

* nodes
* edges
* cluster terms
* semantic neighbors
* embedding statistics

这比普通截图理解更高级。

---

# 六、前端设计要求

系统需要：

---

# 1. AI Side Panel

右侧 AI 分析面板：

```text id="m0dlqt"
Semantic AI Assistant
```

---

# 2. Interactive Selection

支持：

* 节点点击
* 子图框选
* embedding brush
* cluster click

---

# 3. AI Response UI

展示：

* AI explanation
* semantic summary
* biomedical interpretation

---

# 七、Prompt Engineering 要求

Prompt 必须：

# 强结构化

AI 的角色：

```text id="zgv0jf"
Biomedical Semantic Analyst
```

而不是：

```text id="pk7c25"
普通聊天助手
```

---

# Prompt 示例

```text id="9hqq7y"
You are a biomedical semantic analyst.

Analyze the following semantic cluster extracted from a medical Word2Vec embedding space.

Cluster Terms:
- insulin
- glucose
- metformin
- obesity

Explain:
1. Main biomedical topic
2. Disease relevance
3. Functional relationships
4. Possible clinical meaning
```

---

# 八、系统本质

本系统不是：

```text id="yjlwmg"
ChatPDF
```

也不是：

```text id="1u4mk0"
普通RAG
```

而是：

# AI-driven Semantic Knowledge Discovery System

即：

```text id="jlwmgp"
NLP Semantic Structure
+
LLM Semantic Reasoning
```

结合形成：

# 医学语义发现平台。
