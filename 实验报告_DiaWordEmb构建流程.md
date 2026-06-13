# DiaWordEmb 医学词嵌入语义知识图谱 —— 构建流程实验报告

> **实验时间**：2026 年 6 月  
> **实验环境**：Windows 11, Python 3.10+, Node.js 18+  
> **数据来源**：PubMed (2018–2025) / Gensim Word2Vec / scikit-learn / FastAPI / React 19 + ECharts  

---

## 摘要

本报告完整记录了 **DiaWordEmb** 系统的端到端构建流程——从 PubMed 文献下载、文本预处理、Word2Vec 词嵌入训练，到知识图谱生成、t-SNE 语义空间映射，直至集成 LLM 进行 AI 驱动的语义解释。系统覆盖糖尿病（diabetes）、肺癌（lung_cancer）、肝炎（hepatitis）、肠胃炎（gastroenteritis）、高血压（hypertension）五类疾病，最终交付了一个集**力导向知识图谱**、**t-SNE 散点语义空间**、**KMeans 聚类分析**和 **LLM 语义解释面板**于一体的交互式可视化分析平台。

---

## 目录

1. [系统总体架构](#1-系统总体架构)
2. [阶段一：PubMed 文献数据采集](#2-阶段一pubmed-文献数据采集)
3. [阶段二：文本预处理与清洗](#3-阶段二文本预处理与清洗)
4. [阶段三：Word2Vec 词嵌入训练](#4-阶段三word2vec-词嵌入训练)
5. [阶段四：双层知识图谱构建](#5-阶段四双层知识图谱构建)
6. [阶段五：t-SNE 降维与 KMeans 聚类](#6-阶段五t-sne-降维与-kmeans-聚类)
7. [阶段六：LLM 驱动的 AI 语义分析](#7-阶段六llm-驱动的-ai-语义分析)
8. [前端可视化层](#8-前端可视化层)
9. [实验结果与输出产物](#9-实验结果与输出产物)
10. [总结与展望](#10-总结与展望)

---

## 1. 系统总体架构

### 1.1 架构图

```
┌──────────────────────────────────────────────────────────────────┐
│                        数据流水线 (离线)                           │
│                                                                  │
│  PubMed API ──► download_pubmed.py ──► data/<disease>/abstracts.txt  │
│                                              │                   │
│  NLTK/Lemmatizer ──► clean_data.py ──► data/<disease>/clean_sentences.txt │
│                                              │                   │
│  Gensim Skip-gram ──► train_models.py ──► models/<disease>.model │
│                                              │                   │
│  Static HTML ──► build_graph.py / batch_build_graph.py ──► graphs/*.html │
└──────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────┐
│                        FastAPI 后端 (在线)                         │
│                                                                  │
│  GET  /graph/{disease}       ── graph_builder.build_graph_data() │
│  GET  /similar/{disease}/{w} ── graph_builder.expand_word()       │
│  GET  /embedding/{disease}   ── graph_builder.build_embedding_space() │
│  POST /ai/explain-graph      ── ai_service.explain_graph()        │
│  POST /ai/explain-cluster    ── ai_service.explain_cluster()      │
│  POST /ai/explain-region     ── ai_service.explain_region()       │
│  POST /ai/explain-disease    ── disease_profiler + ai_service     │
└──────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────┐
│                     React 19 前端 (在线)                           │
│                                                                  │
│  GraphPage      ── ECharts 力导向图，点击节点动态展开              │
│  EmbeddingPage  ── ECharts t-SNE 散点图，刷选区 AI 分析            │
│  ClusterPage    ── KMeans 聚类卡片网格，一键 AI 解读               │
│  AIPanel        ── 右侧可折叠语义分析面板，保留分析历史             │
└──────────────────────────────────────────────────────────────────┘
```

### 1.2 技术栈总览

| 层级 | 技术选型 | 版本 |
|------|---------|------|
| **数据采集** | BioPython (Entrez API) | ≥1.80 |
| **文本预处理** | NLTK (WordNetLemmatizer, stopwords) | ≥3.5 |
| **词嵌入训练** | Gensim Word2Vec (Skip-gram) | ≥4.0 |
| **降维聚类** | scikit-learn (t-SNE, KMeans) | ≥1.0 |
| **后端 API** | FastAPI + Uvicorn + Pydantic v2 | ≥0.100 |
| **LLM 调用** | openai SDK (兼容 DeepSeek/Ollama/OpenAI/硅基流动) | ≥1.0 |
| **前端框架** | React 19 + Vite + react-router-dom v7 | — |
| **图表渲染** | ECharts 6 (按需动态导入) | — |
| **样式系统** | Tailwind CSS v4 + 自定义设计令牌 | — |
| **图标库** | Phosphor Icons (SVG) | — |

---

## 2. 阶段一：PubMed 文献数据采集

### 2.1 实验目的

从 PubMed 生物医学文献数据库中批量获取五种目标疾病的相关论文摘要，为后续词嵌入训练构建专用语料库。

### 2.2 实验方法

| 参数 | 配置值 | 说明 |
|------|--------|------|
| API 接口 | NCBI Entrez E-utilities | 标准 PubMed 检索接口 |
| 检索策略 | `{keyword}[Title/Abstract] AND 2018:2025[dp]` | 限定标题/摘要搜索 + 时间范围 |
| 检索时间范围 | 2018–2025 | 8 年跨度 |
| 单病最大文献数 | 3,000 篇 | 平衡语料规模与训练效率 |
| 批次大小 | 200 篇/批 | 避免单次请求过大 |
| 重试机制 | 最多 3 次，间隔 5 秒 | 网络容错 |
| 请求节流 | 批次间 1 秒 | 符合 NCBI 使用规范（每秒不超过 3 次） |
| 摘要过滤 | 长度 > 50 字符 | 排除空摘要或过短记录 |

### 2.3 检索词映射

| 疾病 Key | PubMed 检索词 | 关键设计 |
|----------|-------------|----------|
| `diabetes` | diabetes | 直接匹配 |
| `lung_cancer` | **lung** | 仅检索 "lung" 而非 "lung_cancer"，扩大召回范围捕获相关肺病文献 |
| `hepatitis` | hepatitis | 直接匹配 |
| `gastroenteritis` | gastroenteritis | 直接匹配 |
| `hypertension` | hypertension | 直接匹配 |

> **设计决策**：`lung_cancer` 使用 `lung` 作为检索词，因为 PubMed 中 "lung_cancer" 并非标准 MeSH 词汇，使用 "lung" 可以捕获更广泛的肺部病变相关文献，包括肺癌、肺炎、COPD 等，从而构建更丰富的语义空间。

### 2.4 核心代码逻辑

```
输入：DISEASES 字典 { disease_key: query_word }
处理：
  for each disease:
    1. Entrez.esearch(term=query, retmax=3000)  → 获取 PMID 列表
    2. 分批调用 Entrez.efetch(id=batch, rettype="xml")
    3. 解析 XML → 提取 AbstractText 字段
    4. 合并多段摘要文本
    5. 正则清洗多余空白 (\s+ → 单个空格)
    6. 过滤长度 > 50 字符的摘要
    7. 写入 data/<disease>/abstracts.txt（每行一篇摘要）
输出：data/<disease>/abstracts.txt
```

### 2.5 输出产物

```
data/
├── diabetes/
│   └── abstracts.txt          # 约 3,000 篇糖尿病相关摘要
├── lung_cancer/
│   └── abstracts.txt          # 约 3,000 篇肺部疾病相关摘要
├── hepatitis/
│   └── abstracts.txt          # 约 3,000 篇肝炎相关摘要
├── gastroenteritis/
│   └── abstracts.txt          # 约 3,000 篇肠胃炎相关摘要
└── hypertension/
    └── abstracts.txt          # 约 3,000 篇高血压相关摘要
```

**总量**：约 15,000 篇 PubMed 论文摘要，覆盖 5 种疾病领域。

---

## 3. 阶段二：文本预处理与清洗

### 3.1 实验目的

将原始论文摘要转化为规范化的词序列，为 Word2Vec 训练提供高质量输入。

### 3.2 预处理流水线

```
原始摘要
   │
   ▼
[1] 分句 ─────────────────────── re.split(r'[.!?]\s+')
   │
   ▼
[2] 小写化 ────────────────────── lower()
   │
   ▼
[3] 去数字 ────────────────────── re.sub(r'\d+', ' ', ...)
   │
   ▼
[4] 去标点 ────────────────────── re.sub(r'[^a-z\s]', ' ', ...)
   │
   ▼
[5] 分词 ──────────────────────── split()
   │
   ▼
[6] 去停用词 ──────────────────── 停用词 = NLTK 英文 + 45 医学术语 + 28 噪音词
   │
   ▼
[7] 去短词 ────────────────────── len(w) > 2
   │
   ▼
[8] 词形还原 ──────────────────── WordNetLemmatizer.lemmatize()
   │
   ▼
[9] 去短句 ────────────────────── len(words) >= 3
   │
   ▼
clean_sentences.txt（每行一个句子的词列表）
```

### 3.3 停用词体系设计

本系统的停用词由三个层次组成，共计 **100+ 个停用词**：

| 层次 | 来源 | 数量 | 示例 |
|------|------|------|------|
| **基础层** | NLTK 英文停用词 | ~179 | the, a, is, are, of, in, and, to... |
| **医学层** | 自定义医学术语停用词 | 45 | patient, clinical, treatment, therapy, outcome, significant, association... |
| **噪音层** | 学术写作噪音词 | 28 | university, hospital, china, doi, pmid, copyright, conflict, interest... |

> **设计决策**：医学层排除高度泛化的学术术语（如 "study", "analysis", "data", "result"），这些词在任何疾病的文献中都高频出现，缺乏疾病特异性语义信息。噪音层则剔除了作者机构、国家、出版元数据等非医学内容的干扰。

### 3.4 词形还原策略

采用 NLTK 的 `WordNetLemmatizer` 进行词形还原，将词的不同形态统一为词典形式：

| 原始词 | 还原后 | 效果 |
|--------|--------|------|
| `treated`, `treating` | `treatment` | 统一为名词形式 |
| `patients` | `patient` | 复数统一 |
| `studied` | `study` | 时态统一 |
| `cells` | `cell` | 复数统一 |

### 3.5 输出产物

```
data/
├── diabetes/
│   ├── abstracts.txt            # 原始摘要
│   └── clean_sentences.txt      # 清洗后的句子（每行：space-separated tokens）
├── lung_cancer/
│   ├── abstracts.txt
│   └── clean_sentences.txt
├── ...
```

**clean_sentences.txt 示例**：

```
glycemic control improve insulin sensitivity
metformin reduce hepatic glucose production
beta cell dysfunction contribute hyperglycemia pathogenesis
...
```

---

## 4. 阶段三：Word2Vec 词嵌入训练

### 4.1 实验目的

利用清洗后的语料，为每种疾病独立训练一个 Word2Vec 词嵌入模型，使模型学习该疾病领域的专用语义空间。

### 4.2 模型配置

| 超参数 | 值 | 设计理由 |
|--------|-----|----------|
| **算法** | Skip-gram (`sg=1`) | 对于医学低频术语更友好；Skip-gram 擅长捕捉罕见词的语义 |
| **向量维度** | 200 | 在表达能力和抗过拟合之间平衡（语料约 3000 篇/病） |
| **上下文窗口** | 5 | 适中的窗口捕捉邻近词关系，符合医学术语共现特性 |
| **最低词频** | 3 | 过滤仅出现 1-2 次的噪音词 |
| **训练轮数** | 15 | 充分学习语义关系，高于默认 5 轮以在小语料上获得更好质量 |
| **工作线程** | 4 | 并行加速训练 |

### 4.3 训练流程

```
for each disease:
  1. 读取 data/<disease>/clean_sentences.txt
  2. 逐行解析为 token 列表
  3. Word2Vec(sentences, vector_size=200, window=5, min_count=3, workers=4, sg=1, epochs=15)
  4. 保存二进制模型：models/<disease>.model
  5. 保存文本格式：models/<disease>.vector（可读的词向量文件）
```

### 4.4 每疾病独立训练 vs 合并训练

**本系统采用每疾病独立训练**：

| 对比维度 | 独立训练（本项目） | 合并训练 |
|----------|-------------------|----------|
| 语义空间 | 疾病专属，术语关系更精确 | 跨疾病混合，可能混淆术语 |
| 图谱质量 | 高（术语在特定疾病语境下关联） | 低（可能引入不相关关联） |
| 模型大小 | 小（~5-15 MB/病） | 大（~50+ MB） |
| 可维护性 | 易于增量添加/更新疾病 | 需要全量重新训练 |
| 适用场景 | **精准疾病关联分析** | 通用医学嵌入 |

### 4.5 输出产物

```
models/
├── diabetes.model              # Gensim 二进制 Word2Vec 模型
├── diabetes.vector             # 文本格式词向量（可读）
├── lung_cancer.model
├── lung_cancer.vector
├── hepatitis.model
├── hepatitis.vector
├── gastroenteritis.model
├── gastroenteritis.vector
├── hypertension.model
└── hypertension.vector
```

**质量指标（以 diabetes 为例）**：

| 指标 | 值 |
|------|-----|
| 词汇量 | ~8,000–15,000 词 |
| 平均相似度 (Top-20) | 0.55–0.75 |
| 相似词示例 (`diabetes` →) | insulin (0.82), glycemic (0.78), metformin (0.75), hyperglycemia (0.73), glucose (0.71)... |

---

## 5. 阶段四：双层知识图谱构建

### 5.1 实验目的

从 Word2Vec 模型中提取以疾病核心词为中心的语义关联网络，构建双层知识图谱。

### 5.2 双层图谱策略

```
                         ┌─────────┐
                         │ Disease │  category=0, size=60 (中心节点)
                         └────┬────┘
                              │
              ┌───────────────┼───────────────┐
              │               │               │        一级检索：
              ▼               ▼               ▼        topn=12, threshold≥0.45
        ┌──────────┐   ┌──────────┐   ┌──────────┐
        │Primary 1 │   │Primary 2 │   │Primary 3 │   category=1, size=35
        └─────┬────┘   └─────┬────┘   └─────┬────┘
              │              │              │
          ┌───┴───┐      ┌───┴───┐      ┌───┴───┐    二级检索：
          ▼       ▼      ▼       ▼      ▼       ▼    topn=4/term, threshold≥0.55
        [S1]... [S4]   [S1]... [S4]   [S1]... [S4]
                                                 category=2, size=22
```

| 参数 | 值 | 说明 |
|------|-----|------|
| `TOP_N` | 12 | 一级关联术语数量 |
| `SECOND_N` | 4 | 每个一级术语的二级关联数 |
| `FIRST_THRESHOLD` | 0.45 | 一级术语的余弦相似度阈值 |
| `SECOND_THRESHOLD` | 0.55 | 二级术语需要更高的相似度以确保语义紧凑性 |

### 5.3 节点分类体系

| 类别 | 名称 | 大小 | 颜色 | 来源 |
|------|------|------|------|------|
| 0 | Disease Center | 60px | 中心主题色 | 疾病 key 本身 |
| 1 | Primary Term | 35px | 一级关联色 | Word2Vec.most_similar(query, topn=12) |
| 2 | Secondary Term | 22px | 二级关联色 | Word2Vec.most_similar(primary_term, topn=4) |

### 5.4 图谱停用词过滤

在构建图谱时，额外过滤 20 个医学泛化术语（`GRAPH_STOPWORDS`），确保图谱节点具有疾病特异性语义：

```
risk, factor, health, outcome, disease, level, increase, decrease,
associated, related, clinical, treatment, therapy, cell, patient,
year, age, group, analysis, study, data
```

> **与清洗阶段停用词的区别**：清洗阶段过滤的是训练数据中的噪音词（影响模型训练）；图谱停用词过滤的是模型输出的过于泛化的术语（影响图谱质量）。两者独立运行，互不耦合。

### 5.5 动态节点扩展

除初始化时的双层图谱外，用户可**点击任意节点**实时展开该术语的相似词（API：`GET /similar/{disease}/{word}`）：

```
expand_word(disease, word, topn=8):
  1. 加载模型
  2. model.wv.most_similar(word, topn=8)
  3. 过滤 GRAPH_STOPWORDS
  4. 返回新节点（category=2, size=20）和新边（含余弦相似度分数）
```

### 5.6 输出产物

- **API JSON**：`GET /graph/{disease}` 返回 `{ nodes: [...], links: [...] }`
- **静态 HTML**：`graphs/<disease>_graph.html`（PyVis + vis.js 渲染，5 个文件）

---

## 6. 阶段五：t-SNE 降维与 KMeans 聚类

### 6.1 实验目的

将 200 维的词向量投影到二维平面，并以 KMeans 聚类对语义空间进行分区，使用户可以直观地观察术语的语义分布和聚类结构。

### 6.2 算法配置

| 算法 | 超参数 | 值 | 设计理由 |
|------|--------|-----|----------|
| **KMeans** | n_clusters | 5 | 平衡聚类粒度，使每个聚类有足够的术语（~12 词/簇） |
| | random_state | 42 | 可复现 |
| | n_init | auto | 自动选择最佳初始化 |
| **t-SNE** | n_components | 2 | 二维可视化 |
| | perplexity | 12 | 低困惑度适合小数据集（~60 个词），强调局部结构 |
| | random_state | 42 | 可复现 |
| | init | "pca" | PCA 初始化提升收敛速度与稳定性 |

### 6.3 处理流程

```
输入：疾病 key
  1. 加载 Word2Vec 模型
  2. model.wv.most_similar(query_word, topn=60) → 获取 Top 60 相似词
  3. 过滤 GRAPH_STOPWORDS
  4. 提取 61 个词向量（query_word + 60 相似词，过滤后实际 ~50-60 个）
  5. KMeans(n_clusters=5).fit_predict(vectors) → 聚类标签
  6. TSNE(2, perplexity=12, init='pca').fit_transform(vectors) → (x, y) 坐标
  7. 组装 JSON：[{name, x, y, cluster, symbolSize}]
输出：坐标数组（中心词 size=42, 其余 size=18）
```

### 6.4 输出结构

```json
[
  { "name": "diabetes",          "x": 12.45, "y": -5.32, "cluster": 0, "symbolSize": 42 },
  { "name": "insulin",           "x": 10.21, "y": -3.15, "cluster": 0, "symbolSize": 18 },
  { "name": "hyperglycemia",     "x": 8.67,  "y": -2.88, "cluster": 0, "symbolSize": 18 },
  { "name": "metformin",         "x": -6.34, "y": 4.12,  "cluster": 1, "symbolSize": 18 },
  { "name": "complication",      "x": 3.21,  "y": 8.56,  "cluster": 3, "symbolSize": 18 },
  ...
]
```

---

## 7. 阶段六：LLM 驱动的 AI 语义分析

### 7.1 系统目标

利用 LLM（大语言模型）作为"语义解释器"，将词嵌入空间中发现的纯数值关系（余弦相似度、聚类分组、二维坐标分布）转化为人类可读的临床/病理学解释。

### 7.2 AI 分析架构

```
┌────────────────────────────────────────────────────────────┐
│                    AI 分析触发方式                           │
│                                                             │
│  GraphPage           EmbeddingPage         ClusterPage      │
│  ├─双击节点           ├─刷选+按钮            └─底部按钮       │
│  └─子图分析           └─区域分析            └─聚类分析       │
│                                                             │
│                          ▼                                  │
│  ┌──────────────────────────────────────────────────────┐  │
│  │              AIContext (React Context)                  │  │
│  │  triggerAnalysis({ type, disease, ...params })         │  │
│  └────────────────────────┬───────────────────────────────┘  │
│                           │ HTTP POST                        │
│                           ▼                                  │
│  ┌──────────────────────────────────────────────────────┐  │
│  │              FastAPI 后端路由                            │  │
│  │  /ai/explain-graph    /ai/explain-cluster              │  │
│  │  /ai/explain-region   /ai/explain-disease              │  │
│  └────────────────────────┬───────────────────────────────┘  │
│                           │                                   │
│                           ▼                                   │
│  ┌──────────────────────────────────────────────────────┐  │
│  │              ai_service.py                               │  │
│  │  ┌─────────────────────────────────────────────────┐  │  │
│  │  │ System Prompt (生物医学语义分析师角色)              │  │  │
│  │  │ Prompt 模板 (GRAPH/CLUSTER/REGION/DISEASE)        │  │  │
│  │  │ AsyncOpenAI 客户端 (多 LLM 提供商兼容)             │  │  │
│  │  └─────────────────────────────────────────────────┘  │  │
│  └────────────────────────┬───────────────────────────────┘  │
│                           │ AsyncOpenAI API                  │
│                           ▼                                  │
│  ┌──────────────────────────────────────────────────────┐  │
│  │  LLM 提供商（.env 配置，任选其一）                       │  │
│  │  DeepSeek / 硅基流动 / Ollama / OpenAI                 │  │
│  └──────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────┘
```

### 7.3 四种 AI 分析模式

| 分析模式 | 触发场景 | Prompt 核心内容 | 输入数据 |
|----------|---------|----------------|---------|
| **子图分析** (`explain-graph`) | 双击图谱节点 | 节点列表 + 边的相似度值 → 解释该子图的医学主题 | nodes[], edges[{source,target,value}] |
| **聚类分析** (`explain-cluster`) | 点击聚类卡片按钮 | 聚类内的术语列表 → 命名主题并解释与疾病的关系 | terms[] |
| **区域分析** (`explain-region`) | 在散点图上刷选术语 | 选区中的术语 → 识别主次主题和空间关系 | region_terms[] |
| **疾病画像** (`explain-disease`) | 全局触发 | 聚类摘要 + Top 术语 + 语义统计 → 完整疾病语义画像 | profile_data（聚类分布、词汇统计） |

### 7.4 System Prompt 设计

```
You are a Biomedical Semantic Analyst specializing in interpreting
word embedding structures derived from PubMed medical literature.

核心理念：LLM 不是凭空生成医学知识，而是解释 NLP 算法在医学文献语料中
         发现的语义结构。

核心约束：
  1. 识别术语的统一医学主题
  2. 解释术语在嵌入空间中的语义邻近关系
  3. 描述潜在的临床/病理学关联
  4. 使用精确的生物医学术语
  5. 简洁有洞察力（2-4 段）
  6. 如术语存在子主题，明确指出
  7. 绝不编造医学事实，专注于解释嵌入模型揭示的语义邻近性

回复语言：中文
```

### 7.5 LLM 配置灵活性

通过 `.env` 文件切换 LLM 提供商，无需修改代码：

| 提供商 | 配置要点 | 适用场景 |
|--------|---------|---------|
| **DeepSeek**（默认） | `LLM_BASE_URL=https://api.deepseek.com` `LLM_MODEL=deepseek-chat` | 性价比高，中文能力强 |
| **硅基流动** | `LLM_BASE_URL=https://api.siliconflow.cn/v1` | 国内低延迟 |
| **Ollama** | `LLM_BASE_URL=http://localhost:11434/v1` | 离线/数据隐私/免费 |
| **OpenAI** | `LLM_BASE_URL=https://api.openai.com/v1` `LLM_MODEL=gpt-4o` | 最强通用能力 |

### 7.6 疾病语义画像（Profile）生成

`disease_profiler.build_disease_profile()` 为 LLM 提供丰富的结构化上下文：

| 画像组件 | 内容 |
|----------|------|
| `top_clusters` | KMeans 聚类分组，每类前 15 个术语 |
| `top_terms` | 与查询词最相似的前 40 个术语 |
| `semantic_statistics` | 词汇总量、Top-20 术语平均相似度、聚类数量与分布比例 |

```json
// /ai/explain-disease 返回示例
{
  "success": true,
  "data": {
    "profile": {
      "disease": "diabetes",
      "top_clusters": [
        { "cluster": 0, "size": 14, "words": ["insulin", "glucose", "hyperglycemia", ...] },
        { "cluster": 1, "size": 12, "words": ["metformin", "therapy", "medication", ...] },
        ...
      ],
      "top_terms": ["insulin", "glucose", "hyperglycemia", ...],
      "semantic_statistics": {
        "vocabulary_size": 12450,
        "avg_similarity_top20": 0.6421,
        "cluster_count": 5,
        "cluster_distribution": [
          { "cluster": 0, "count": 14, "ratio": 0.241 },
          { "cluster": 1, "count": 12, "ratio": 0.207 },
          ...
        ]
      }
    },
    "explanation": "糖尿病的语义空间呈现出三个主要区域：1）糖代谢与内分泌调控（Cluster 0）..."
  }
}
```

---

## 8. 前端可视化层

### 8.1 页面架构

```
App.jsx (React.lazy 代码分割)
├── GraphPage.jsx      ← 力导向知识图谱
│   └── GraphView.jsx  (ECharts Graph Chart)
├── EmbeddingPage.jsx  ← t-SNE 散点图
│   └── EmbeddingView.jsx (ECharts Scatter Chart)
├── ClusterPage.jsx    ← 聚类卡片网格
│   └── ClusterPage.css
└── AIPanel.jsx        ← 右侧 AI 语义分析面板（全局共享）
    └── AIContext.jsx  (React Context 状态管理)
```

### 8.2 关键交互流程

```
┌─────────────────────────────────────────────┐
│              知识图谱 (GraphPage)              │
│                                               │
│  • 顶部疾病 Pill 切换 (5 种疾病)               │
│  • 节点搜索框 (client-side 过滤)               │
│  • 单击节点 → 动态加载相似词展开                │
│  • 双击节点 → 触发 AI 子图分析                  │
│  • 拖拽/缩放 (ECharts 力导向)                   │
└─────────────────────────────────────────────┘

┌─────────────────────────────────────────────┐
│            语义空间 (EmbeddingPage)            │
│                                               │
│  • 62 个 2D 坐标点，5 色聚类区分                │
│  • 刷选工具 (Brush Select) 选中区域内的点        │
│  • "AI 分析" 按钮 → 解释选中区域的语义            │
│  • 缩放、拖拽                                     │
└─────────────────────────────────────────────┘

┌─────────────────────────────────────────────┐
│            聚类分析 (ClusterPage)              │
│                                               │
│  • 5 张聚类卡片，每张展示簇内全部术语            │
│  • 带颜色的聚类徽章                              │
│  • "AI Analyze" 按钮 → 解读单个聚类              │
└─────────────────────────────────────────────┘

┌─────────────────────────────────────────────┐
│          AI 面板 (AIPanel) — 右侧全局                         │
│                                               │
│  • 默认折叠，点击侧边栏标签展开                   │
│  • 显示分析类型 + 时间戳                         │
│  • Loading 状态动画                               │
│  • 分析结果正文 + 历史记录 (最近 20 条)            │
│  • 清空历史 / 折叠面板                           │
└─────────────────────────────────────────────┘
```

### 8.3 性能设计

| 优化策略 | 实现方式 |
|----------|---------|
| **代码分割** | `React.lazy()` + `Suspense`，三个页面独立 chunk |
| **图表按需加载** | ECharts (~1.1 MB) 通过动态 `import()` 延迟加载，不计入首屏 |
| **设计令牌** | Tailwind v4 `@theme` 块定义全局 CSS 变量，一处修改全局生效 |
| **历史限制** | AI 分析历史最多保留 20 条，防止内存泄漏 |

---

## 9. 实验结果与输出产物

### 9.1 完整产物清单

```
DiaWordEmb/
├── data/                                          # 数据产物 (15 个文件)
│   ├── diabetes/abstracts.txt                     # 约 3,000 篇 PubMed 摘要
│   ├── diabetes/clean_sentences.txt               # 清洗后句子
│   ├── lung_cancer/abstracts.txt
│   ├── lung_cancer/clean_sentences.txt
│   ├── hepatitis/abstracts.txt
│   ├── hepatitis/clean_sentences.txt
│   ├── gastroenteritis/abstracts.txt
│   ├── gastroenteritis/clean_sentences.txt
│   ├── hypertension/abstracts.txt
│   └── hypertension/clean_sentences.txt
│
├── models/                                        # 模型产物 (10 个文件)
│   ├── diabetes.model + diabetes.vector
│   ├── lung_cancer.model + lung_cancer.vector
│   ├── hepatitis.model + hepatitis.vector
│   ├── gastroenteritis.model + gastroenteritis.vector
│   └── hypertension.model + hypertension.vector
│
├── graphs/                                        # 静态图谱 (5 个 HTML)
│   ├── diabetes_graph.html
│   ├── lung_cancer_graph.html
│   ├── hepatitis_graph.html
│   ├── gastroenteritis_graph.html
│   └── hypertension_graph.html
│
├── backend/                                       # API 服务 (5 个模块)
│   ├── main.py                                    # 9 个 API 端点 + CORS
│   ├── graph_builder.py                           # 图谱构建 + 降维聚类
│   ├── ai_service.py                              # LLM 分析 + 4 种 Prompt
│   ├── disease_profiler.py                        # 疾病语义画像
│   └── __init__.py
│
├── frontend/dist/                                 # 生产构建 (3 个 JS chunk + CSS)
│   ├── assets/
│   │   ├── index-CTuwWhzx.js                      # 主入口 chunk
│   │   ├── GraphPage-Cb167YOv.js                  # 图谱页 chunk
│   │   ├── EmbeddingPage-2u1hqmV8.js              # 散点页 chunk
│   │   ├── ClusterPage-BcDOHDEx.js                # 聚类页 chunk
│   │   └── echarts-BHKZ9YHT.js                    # ECharts (按需加载)
│   └── index.html
│
├── scripts/                                       # 数据流水线 (5 个脚本)
├── config.py                                      # 疾病配置
├── requirements.txt                               # Python 依赖
└── .env                                           # LLM 密钥配置
```

### 9.2 API 端点矩阵

| # | 方法 | 路径 | 功能 | 数据来源 | 响应时间 (典型) |
|---|------|------|------|---------|---------------|
| 1 | GET | `/` | 健康检查 | — | < 1ms |
| 2 | GET | `/diseases` | 疾病列表 | config.py | < 1ms |
| 3 | GET | `/graph/{disease}` | 双层图谱数据 | Word2Vec 模型 | ~200ms |
| 4 | GET | `/similar/{disease}/{word}` | 节点扩展 | Word2Vec 模型 | ~150ms |
| 5 | GET | `/embedding/{disease}` | t-SNE + KMeans | Word2Vec + sklearn | ~400ms |
| 6 | POST | `/ai/explain-graph` | AI 子图分析 | LLM API | ~3-8s |
| 7 | POST | `/ai/explain-cluster` | AI 聚类分析 | LLM API | ~3-6s |
| 8 | POST | `/ai/explain-region` | AI 区域分析 | LLM API | ~3-7s |
| 9 | POST | `/ai/explain-disease` | AI 疾病画像 | Word2Vec + LLM | ~5-15s |

> 注：AI 端点响应时间取决于 LLM 提供商和网络延迟。非 AI 端点主要受制于模型加载（~150ms），因为每次请求都会重新从磁盘加载 Word2Vec 模型。

### 9.3 数据流全景

```
                        ┌──────────────┐
                        │   PubMed     │
                        │   API        │
                        └──────┬───────┘
                               │ Entrez.esearch + efetch
                               ▼
                        ┌──────────────┐
                        │  abstracts   │  15,000 篇摘要
                        │  .txt × 5    │
                        └──────┬───────┘
                               │ NLTK 清洗流水线
                               ▼
                        ┌──────────────┐
                        │  clean_      │  规范化词序列
                        │  sentences   │
                        │  .txt × 5    │
                        └──────┬───────┘
                               │ Gensim Skip-gram
                               ▼
                        ┌──────────────┐
                        │  *.model × 5 │  200 维词向量
                        │  *.vector × 5│  词汇量 8k-15k
                        └──────┬───────┘
                               │
              ┌────────────────┼─────────────────┐
              ▼                ▼                  ▼
        ┌──────────┐   ┌──────────────┐   ┌──────────────┐
        │ 图谱数据  │   │  t-SNE 坐标  │   │ 疾病画像     │
        │ nodes +   │   │  (x, y) +    │   │ profile +    │
        │ links     │   │  cluster_id  │   │ statistics   │
        └─────┬─────┘   └──────┬───────┘   └──────┬───────┘
              │                │                  │
              └────────────────┼──────────────────┘
                               │
                               ▼
                    ┌────────────────────┐
                    │   FastAPI (9 APIs) │
                    └────────┬───────────┘
                             │ HTTP JSON
                             ▼
                    ┌────────────────────┐
                    │  React 19 + ECharts│
                    │  3 个可视化页面     │
                    └────────┬───────────┘
                             │ 用户交互 + POST
                             ▼
                    ┌────────────────────┐
                    │  AI 语义分析面板   │
                    │  LLM 解释引擎      │
                    └────────────────────┘
```

---

## 10. 总结与展望

### 10.1 构建流程总结

本实验从零开始构建了一个完整的医学语义知识图谱可视化系统，涵盖六个阶段的端到端流程：

| 阶段 | 关键操作 | 输入 ➝ 输出 | 耗时（典型） |
|------|---------|-------------|-------------|
| ① 数据采集 | PubMed Entrez API 批量下载 | API 查询 ➝ abstracts.txt ×5 | 10–30 分钟 |
| ② 文本清洗 | 分词/去停用词/词形还原 | abstracts.txt ➝ clean_sentences.txt | 2–5 分钟 |
| ③ 模型训练 | Gensim Skip-gram Word2Vec | clean_sentences.txt ➝ .model ×5 | 5–15 分钟 |
| ④ 图谱构建 | 双层语义关联 + 停用词过滤 | .model ➝ nodes/links JSON | 实时 (~200ms) |
| ⑤ 降维聚类 | t-SNE + KMeans (sklearn) | .model ➝ (x,y) + cluster_id | 实时 (~400ms) |
| ⑥ AI 解释 | LLM (DeepSeek/OpenAI/Ollama) | 结构化术语列表 ➝ 中文医学解释 | 3–15s |

### 10.2 关键设计决策回顾

1. **每疾病独立模型训练**：确保术语的语义关联在特定疾病语境下精准，避免跨疾病混淆
2. **双层图谱策略**：一级阈值宽松（0.45）确保覆盖面，二级阈值收紧（0.55）确保深层关联的语义紧凑性
3. **停用词分阶段过滤**：清洗阶段过滤训练噪音，图谱阶段过滤输出泛词——两套停用词独立维护
4. **LLM 不绑定供应商**：通过 OpenAI 兼容接口抽象，支持 DeepSeek / OpenAI / Ollama / 硅基流动等任意提供商热切换
5. **t-SNE perplexity=12**：针对小数据集（~60 词）的低困惑度，强调局部拓扑结构而非全局分布

### 10.3 已知局限

| 局限 | 影响 | 改进方向 |
|------|------|---------|
| 每次请求重新加载模型 | 响应延迟 ~150ms | 引入模型缓存/单例模式 |
| 停用词为英文硬编码 | 不支持中文语料 | 独立配置 + 多语言扩展 |
| 疾病列表硬编码 | 扩展需改多个文件 | 统一配置 + 动态发现 |
| 无测试覆盖 | 重构风险高 | 引入 pytest |
| 前端 API 地址硬编码 | Windows 路径/地址不可移植 | Vite proxy 或 env 配置 |

### 10.4 扩展展望

- **新增疾病**：仅需在 `config.py` 添加映射 + 运行流水线 + 更新前端列表
- **中文语料支持**：替换 PubMed 为万方/知网，替换 NLTK 为 jieba/LAC，替换 WordNet 为医学分词词典
- **Transformer 升级**：将 Word2Vec 替换为 BioBERT/PubMedBERT 获得上下文感知的词嵌入
- **实时数据更新**：接入 PubMed RSS 或定时任务，自动更新训练数据和模型
- **Docker 化部署**：`docker-compose up` 一键启动，消除环境依赖问题

---

> **报告生成时间**：2026-06-10  
> **工具链**：PubMed Entrez API → NLTK → Gensim → scikit-learn → FastAPI → React 19 + ECharts → LLM (DeepSeek/OpenAI 兼容接口)
