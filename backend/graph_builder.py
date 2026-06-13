import sys
import os

sys.path.append(
    os.path.dirname(
        os.path.dirname(__file__)
    )
)

from gensim.models import Word2Vec

from sklearn.manifold import TSNE
from sklearn.cluster import KMeans

import numpy as np

# =========================================
# 配置
# =========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(__file__)
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

TOP_N = 12
SECOND_N = 4

FIRST_THRESHOLD = 0.45
SECOND_THRESHOLD = 0.55

# =========================================
# 查询词
# =========================================

DISEASE_QUERY = {

    "diabetes": "diabetes",

    "lung_cancer": "lung",

    "hepatitis": "hepatitis",

    "gastroenteritis": "gastroenteritis",

    "hypertension": "hypertension"
}

# =========================================
# 停用词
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
# 构建图谱 JSON
# =========================================

def build_graph_data(disease):

    model_path = f"{MODEL_DIR}/{disease}.model"

    if not os.path.exists(model_path):

        return {
            "error": f"模型不存在: {model_path}"
        }

    model = Word2Vec.load(model_path)

    query_word = DISEASE_QUERY[disease]

    nodes = []
    links = []

    existing_nodes = set()

    # 中心节点
    nodes.append({
        "id": disease,
        "name": disease,
        "symbolSize": 60,
        "category": 0
    })

    existing_nodes.add(disease)

    # 一级术语
    first_words = model.wv.most_similar(
        query_word,
        topn=TOP_N
    )

    for word, score in first_words:

        if score < FIRST_THRESHOLD:
            continue

        if word in GRAPH_STOPWORDS:
            continue

        if word not in existing_nodes:

            nodes.append({
                "id": word,
                "name": word,
                "symbolSize": 35,
                "category": 1
            })

            existing_nodes.add(word)

        links.append({
            "source": disease,
            "target": word,
            "value": round(score, 4)
        })

        try:

            second_words = model.wv.most_similar(
                word,
                topn=SECOND_N
            )

            for sub_word, sub_score in second_words:

                if sub_word in GRAPH_STOPWORDS:
                    continue

                if sub_word == disease:
                    continue

                if sub_score < SECOND_THRESHOLD:
                    continue

                if sub_word not in existing_nodes:

                    nodes.append({
                        "id": sub_word,
                        "name": sub_word,
                        "symbolSize": 22,
                        "category": 2
                    })

                    existing_nodes.add(sub_word)

                links.append({
                    "source": word,
                    "target": sub_word,
                    "value": round(sub_score, 4)
                })

        except:
            continue

    return {
        "nodes": nodes,
        "links": links
    }

# =========================================
# 动态扩展
# =========================================

def expand_word(
    disease,
    word,
    topn=8
):

    model_path = os.path.join(
        MODEL_DIR,
        f"{disease}.model"
    )

    if not os.path.exists(model_path):

        return {
            "error": "Model not found"
        }

    model = Word2Vec.load(model_path)

    try:

        similar_words = model.wv.most_similar(
            word,
            topn=topn
        )

    except:

        return {
            "error": "Word not found"
        }

    nodes = []
    links = []

    for w, score in similar_words:

        if w in GRAPH_STOPWORDS:
            continue

        nodes.append({

            "id": w,

            "name": w,

            "symbolSize": 20,

            "category": 2
        })

        links.append({

            "source": word,

            "target": w,

            "value": round(score, 4)
        })

    return {

        "nodes": nodes,

        "links": links
    }

# =========================================
# t-SNE + KMeans 聚类
# =========================================

def build_embedding_space(

    disease,

    topn=60,

    n_clusters=5
):

    model_path = os.path.join(
        MODEL_DIR,
        f"{disease}.model"
    )

    if not os.path.exists(model_path):

        return {
            "error": "Model not found"
        }

    model = Word2Vec.load(model_path)

    query_word = DISEASE_QUERY[disease]

    try:

        similar_words = model.wv.most_similar(
            query_word,
            topn=topn
        )

    except:

        return {
            "error": "Query word not found"
        }

    words = []
    vectors = []

    # 中心词
    words.append(query_word)

    vectors.append(
        model.wv[query_word]
    )

    # 相似词
    for word, score in similar_words:

        if word in GRAPH_STOPWORDS:
            continue

        words.append(word)

        vectors.append(
            model.wv[word]
        )

    vectors = np.array(vectors)

    # =====================================
    # KMeans 聚类
    # =====================================

    kmeans = KMeans(

        n_clusters=n_clusters,

        random_state=42,

        n_init="auto"
    )

    cluster_ids = kmeans.fit_predict(
        vectors
    )

    # =====================================
    # t-SNE 降维
    # =====================================

    tsne = TSNE(

        n_components=2,

        perplexity=12,

        random_state=42,

        init="pca"
    )

    coords = tsne.fit_transform(
        vectors
    )

    result = []

    for i, word in enumerate(words):

        result.append({

            "name": word,

            "x": float(coords[i][0]),

            "y": float(coords[i][1]),

            "cluster": int(cluster_ids[i]),

            "symbolSize":
                42 if i == 0 else 18
        })

    return result