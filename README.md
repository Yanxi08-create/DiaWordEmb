# DiaWordEmb - 医学词嵌入交互式知识图谱

基于 PubMed 文献的医学语义知识图谱可视化系统。利用 Word2Vec 词嵌入技术挖掘医学术语之间的语义关系，并通过交互式力导向图、t-SNE 散点图和聚类分析进行可视化探索。集成 LLM 驱动的 AI 语义分析面板，自动解释语义结构。

---

## 快速开始

### 环境要求

| 组件 | 最低版本 |
|------|----------|
| Python | 3.10+ |
| Node.js | 18+ |
| npm | 9+ |

### 1. 克隆项目

```bash
git clone <repo-url>
cd DiaWordEmb
```

### 2. Python 后端

```bash
# 创建虚拟环境
python -m venv .venv

# 激活（Windows）
.venv\Scripts\activate

# 激活（macOS/Linux）
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt

# 下载 NLTK 数据（首次运行需要）
python -c "import nltk; nltk.download('wordnet'); nltk.download('stopwords')"
```

### 3. 配置 LLM（可选）

项目内置 AI 语义分析功能，通过面板中的按钮触发。需要配置 `.env` 文件：

```bash
# 复制示例配置
cp .env.example .env   # 如果没有 .env 文件的话

# 编辑 .env，填入你的 API 密钥
# 支持 DeepSeek、硅基流动、Ollama、OpenAI 等任意 OpenAI 兼容接口
```

当前 `.env` 默认使用 **DeepSeek**。不配置 LLM 也不影响图谱和散点图的核心功能。

### 4. 前端

```bash
cd frontend
npm install
```

### 5. 数据准备

如果 `data/` 和 `models/` 目录下已有数据，可跳过此步骤。否则按顺序运行：

```bash
# 1. 从 PubMed 下载论文摘要（耗时较长，约 10-30 分钟）
python scripts/download_pubmed.py

# 2. 文本清洗：分词、词形还原、去停用词
python scripts/clean_data.py

# 3. 训练 Word2Vec 模型（Skip-gram）
python scripts/train_models.py
```

每步完成后都会在 `data/<disease>/` 和 `models/` 目录下产生中间文件。

### 6. 启动

```bash
# 终端 1：启动 Python 后端（端口 8000）
uvicorn backend.main:app --reload

# 终端 2：启动前端开发服务器（端口 5173）
cd frontend
npm run dev
```

浏览器访问 `http://localhost:5173` 即可使用。

---

## 项目架构

```
DiaWordEmb/
├── backend/                  # FastAPI 后端
│   ├── main.py               # API 路由定义
│   ├── graph_builder.py      # 词嵌入图谱构建核心逻辑
│   ├── ai_service.py         # LLM 语义分析服务
│   ├── disease_profiler.py   # 疾病语义画像组装
│   └── readme.md
│
├── frontend/                 # React 19 + Vite 前端
│   ├── src/
│   │   ├── App.jsx           # 布局骨架 + 路由
│   │   ├── App.css           # 全局布局样式
│   │   ├── index.css         # 全局重置 + 基础样式
│   │   ├── styles/           # 设计令牌
│   │   │   └── design-tokens.css
│   │   ├── components/
│   │   │   ├── GraphView.jsx      # 力导向知识图谱
│   │   │   ├── EmbeddingView.jsx  # t-SNE 语义散点图
│   │   │   ├── AIPanel.jsx        # AI 语义分析面板
│   │   │   └── GraphView.css
│   │   ├── pages/
│   │   │   ├── GraphPage.jsx
│   │   │   ├── EmbeddingPage.jsx
│   │   │   └── ClusterPage.jsx    # 聚类卡片视图
│   │   └── context/
│   │       └── AIContext.jsx       # AI 面板状态管理
│   ├── public/
│   │   ├── favicon.svg
│   │   └── robots.txt
│   ├── package.json
│   └── vite.config.js
│
├── scripts/                  # 数据流水线（按顺序执行）
│   ├── download_pubmed.py    # 1. PubMed 论文下载
│   ├── clean_data.py         # 2. 文本清洗与预处理
│   ├── train_models.py       # 3. Word2Vec 模型训练
│   ├── build_graph.py        # 4. 生成静态 HTML 图谱
│   └── batch_build_graph.py  # 4. 批量生成所有疾病图谱
│
├── data/                     # 数据目录（流水线生成）
│   ├── diabetes/
│   ├── lung_cancer/
│   ├── hepatitis/
│   ├── gastroenteritis/
│   └── hypertension/
│
├── models/                   # 预训练模型（流水线生成）
│   ├── diabetes.model
│   ├── lung_cancer.model
│   ├── hepatitis.model
│   ├── gastroenteritis.model
│   └── hypertension.model
│
├── config.py                 # 疾病配置
├── requirements.txt          # Python 依赖
└── .env                      # LLM 密钥配置（不入 git）
```

---

## 功能页面

### 1. 知识图谱（Knowledge Graph）

- **力导向布局**：展示疾病中心术语及其语义相关词的网络结构
- **节点分级**：Disease（中心）、Primary（一级关联）、Secondary（二级关联）
- **点击扩展**：单击节点动态加载相似词，展开局部语义网络
- **双击分析**：双击节点触发 AI 语义分析
- **搜索定位**：顶部搜索框定位到图中任意术语
- **疾病切换**：顶部 pill 按钮切换 5 种疾病

### 2. 语义空间（Semantic Space）

- **t-SNE 二维映射**：将 200 维词向量降维到 2D 平面
- **KMeans 聚类着色**：5 个语义簇，每个簇独立颜色
- **框选分析**：刷选工具选中区域内的术语，点击 AI 分析按钮解读区域语义
- **交互缩放**：支持缩放、拖拽

### 3. 聚类分析（Cluster Analysis）

- **卡片网格**：每个聚类一张卡片，显示簇内术语
- **聚类标签**：带颜色的聚类编号徽章
- **一键分析**：每张卡片底部按钮触发 AI 对单个聚类的解读

### 4. AI 语义分析面板（右侧边栏）

- **折叠/展开**：默认折叠，点击展开
- **三种分析模式**：子图分析、聚类分析、区域分析
- **分析历史**：保留多次分析记录，可清空
- **多 LLM 支持**：通过 `.env` 配置，支持 DeepSeek、硅基流动、Ollama、OpenAI 等

---

## 技术栈

| 层 | 技术 | 用途 |
|----|------|------|
| **NLP / ML** | Gensim Word2Vec (Skip-gram) | 词嵌入训练 |
| | scikit-learn (t-SNE, KMeans) | 降维与聚类 |
| | NLTK, BioPython | 文本预处理 |
| **后端** | FastAPI + Uvicorn | REST API |
| | Pydantic | 请求验证 |
| | openai SDK | 多 LLM 兼容调用 |
| **前端** | React 19 | UI 框架 |
| | Vite | 构建工具 |
| | ECharts 6 | 图表渲染 |
| | Tailwind CSS v4 | 样式系统 |
| | Phosphor Icons | SVG 图标库 |
| | react-router-dom v7 | 路由 |

---

## API 端点

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/` | 健康检查 |
| `GET` | `/diseases` | 支持的疾病列表 |
| `GET` | `/graph/{disease}` | 力导向图谱数据（nodes + links） |
| `GET` | `/similar/{disease}/{word}` | 按需扩展节点的相似词 |
| `GET` | `/embedding/{disease}` | t-SNE 2D 坐标 + KMeans 聚类 ID |
| `POST` | `/ai/explain-graph` | AI 解释图谱子图 |
| `POST` | `/ai/explain-cluster` | AI 解释聚类 |
| `POST` | `/ai/explain-region` | AI 解释 embedding 空间区域 |
| `POST` | `/ai/explain-disease` | AI 生成完整疾病语义画像 |

---

## 支持的疾病

| 疾病 Key | 中文 | PubMed 搜索词 | 说明 |
|----------|------|---------------|------|
| `diabetes` | 糖尿病 | diabetes | 查询词与 key 相同 |
| `lung_cancer` | 肺癌 | lung | 注意：搜索 "lung" 而非 "lung_cancer" |
| `hepatitis` | 肝炎 | hepatitis | |
| `gastroenteritis` | 肠胃炎 | gastroenteritis | |
| `hypertension` | 高血压 | hypertension | |

> 疾病配置在 `config.py` 中。新增疾病需同时更新 `config.py` 和前端 `GraphView.jsx` / `EmbeddingView.jsx` / `ClusterPage.jsx` 中的疾病列表。

---

## 数据流水线详解

### 1. `download_pubmed.py`

通过 PubMed Entrez API 批量检索论文摘要。

- 查询词来自 `config.py` 的 `DISEASES` 字典
- 时间范围：2018-2025
- 每种疾病最多下载 3000 篇论文
- 有礼貌的请求节流（符合 NCBI 使用规范）
- 输出：`data/<disease>/abstracts.txt`

### 2. `clean_data.py`

文本预处理流水线。

- 小写化 → 去数字和标点 → 分词 → 词形还原（WordNet） → 去停用词
- 停用词 = NLTK 英文停用词 + 45 个医学术语停用词 + 28 个噪音词
- 输出：`data/<disease>/clean_sentences.txt`

### 3. `train_models.py`

训练 Word2Vec Skip-gram 模型。

- `vector_size=200`, `window=5`, `min_count=3`, `epochs=15`
- 输出：`models/<disease>.model`（二进制）和 `models/<disease>.vector`（文本）

### 4. `build_graph.py` / `batch_build_graph.py`

生成独立的静态 HTML 知识图谱（使用 PyVis + vis.js）。后端 API 提供实时图谱数据，这两个脚本用于导出独立 HTML 文件。

---

## LLM 配置指南

`.env` 文件中支持以下配置方案：

### DeepSeek（默认）

```env
LLM_API_KEY=sk-your-deepseek-key
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
```

### 硅基流动

```env
LLM_API_KEY=sk-your-siliconflow-key
LLM_BASE_URL=https://api.siliconflow.cn/v1
LLM_MODEL=deepseek-ai/DeepSeek-V3
```

### Ollama 本地模型

```env
LLM_API_KEY=ollama
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen2.5:7b
```

### OpenAI

```env
LLM_API_KEY=sk-your-openai-key
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o
```

---

## 生产构建

```bash
cd frontend
npm run build        # 输出到 frontend/dist/
npm run preview      # 本地预览生产构建（端口 4173）
```

后端生产部署建议使用 Gunicorn：

```bash
gunicorn backend.main:app -k uvicorn.workers.UvicornWorker -w 4
```

---

## 关键设计决策

- **双层图谱**：一级词（Top 12，相似度 >= 0.45）和二级词（每一级词 Top 4，相似度 >= 0.55），过滤停用词
- **ECharts 按需加载**：1.1MB 的 ECharts 库通过动态 `import()` 延迟加载，不影响首屏
- **页面代码分割**：三个页面通过 `React.lazy` 独立打包
- **设计令牌系统**：Tailwind v4 `@theme` 块定义全局颜色/间距/排版变量，一处修改全局生效
- **Phosphor Icons**：统一 SVG 图标库，统一的 `strokeWidth` 和视觉风格
- **无硬编码路径**：`MODEL_DIR` 通过 `os.path.dirname(__file__)` 动态计算

---

## 常见问题

**Q: 前端图表不显示？**
A: 确认后端已启动（`http://localhost:8000/` 可访问），前端通过 127.0.0.1:8000 直连后端。

**Q: AI 分析按钮点不了？**
A: 检查 `.env` 文件中的 LLM 配置是否正确，API key 是否有效。

**Q: 数据下载太慢？**
A: 修改 `scripts/download_pubmed.py` 中的 `PAPER_NUM` 减少论文数量，或在 `BATCH_SIZE` 中调整每批大小。

**Q: 如何添加新疾病？**
A: 在 `config.py` 中添加 key-query 映射，然后重新运行数据流水线的 3 个脚本，并更新前端 3 个页面组件中的疾病列表。

---

## 许可

MIT License
