from gensim.models import Word2Vec
from pyvis.network import Network
import os

# =========================================
# 配置
# =========================================

DISEASE = "diabetes"

MODEL_PATH = f"models/{DISEASE}.model"
OUTPUT_HTML = f"graphs/{DISEASE}_graph.html"

TOP_N = 12
SECOND_N = 4

FIRST_THRESHOLD = 0.45
SECOND_THRESHOLD = 0.55

# =========================================
# 创建目录
# =========================================

os.makedirs("graphs", exist_ok=True)

# =========================================
# 加载模型
# =========================================

print("🚀 正在加载模型...")

model = Word2Vec.load(MODEL_PATH)

print("✅ 模型加载完成")

# =========================================
# 创建 PyVis
# =========================================

net = Network(
    height="900px",
    width="100%",
    bgcolor="#000000",
    font_color="white"
)

# =========================================
# 添加中心节点
# =========================================

net.add_node(
    DISEASE,
    label=DISEASE,
    color="red",
    size=40,
    title=f"<b>{DISEASE}</b><br>中心疾病节点"
)
# =========================================
# 医学语义停用词
# =========================================

GRAPH_STOPWORDS = {

    "risk",
    "factor",
    "health",
    "outcome",
    "disease",
    "level",
    "increase",
    "decrease",
    "associated",
    "related",
    "clinical",
    "treatment",
    "therapy",
    "cell",
    "patient",
    "year",
    "age",
    "group",
    "analysis",
    "study",
    "data",
}
# =========================================
# 一级术语
# =========================================

print("\n📊 一级术语：\n")

first_words = model.wv.most_similar(
    DISEASE,
    topn=TOP_N
)

for word, score in first_words:

    if score < FIRST_THRESHOLD:
        continue
    if word in GRAPH_STOPWORDS:
        continue
    print(word, round(score, 4))

    # 一级节点
    net.add_node(
        word,
        label=word,
        color="#66ccff",
        size=25,
        title=f"""
        <b>{word}</b><br>
        与 {DISEASE} 相似度:
        {score:.4f}
        """
    )

    # 一级边
    net.add_edge(
        DISEASE,
        word,

        value=score * 10,

        title=f"""
        {DISEASE} ↔ {word}
        <br>
        相似度: {score:.4f}
        """,

        color="red"
    )

    # =====================================
    # 二级术语
    # =====================================

    try:

        second_words = model.wv.most_similar(
            word,
            topn=SECOND_N
        )

        for sub_word, sub_score in second_words:
          
            if sub_word in GRAPH_STOPWORDS:
                continue
            if sub_word == DISEASE:
                continue

            if sub_score < SECOND_THRESHOLD:
                continue

            # 避免重复添加节点
            existing_nodes = [
                n["id"] for n in net.nodes
            ]

            if sub_word not in existing_nodes:

                net.add_node(
                    sub_word,
                    label=sub_word,
                    color="#99ff99",
                    size=16,
                    title=f"""
                    <b>{sub_word}</b><br>
                    与 {word} 相似度:
                    {sub_score:.4f}
                    """
                )

            # 二级边
            net.add_edge(
                word,
                sub_word,

                value=sub_score * 6,

                title=f"""
                {word} ↔ {sub_word}
                <br>
                相似度: {sub_score:.4f}
                """,

                color="#87CEFA"
            )

    except:
        continue

# =========================================
# 物理布局（非常关键）
# =========================================

net.barnes_hut(
    gravity=-2500,
    central_gravity=0.15,
    spring_length=180,
    spring_strength=0.02,
    damping=0.95
)

# =========================================
# 高级交互设置
# =========================================

net.set_options("""
{
  "nodes": {
    "shape": "dot",
    "font": {
      "size": 18,
      "color": "white"
    },
    "borderWidth": 2
  },

  "edges": {
    "smooth": {
      "type": "dynamic"
    },
    "scaling": {
      "min": 1,
      "max": 10
    }
  },

  "interaction": {
    "hover": true,
    "navigationButtons": true,
    "keyboard": true
  },

  "physics": {
    "enabled": true
  }
}
""")

# =========================================
# 保存
# =========================================

net.save_graph(OUTPUT_HTML)

print("\n🎉 图谱生成完成")
print(f"📁 已保存: {OUTPUT_HTML}")