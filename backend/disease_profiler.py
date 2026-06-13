"""
疾病语义画像组装器

复用 graph_builder 的功能，为 AI 疾病语义画像（模块 4）组装完整的结构化数据。
"""

import os
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from gensim.models import Word2Vec
from config import DISEASES
from backend.graph_builder import (
    MODEL_DIR,
    DISEASE_QUERY,
    GRAPH_STOPWORDS,
)


def build_disease_profile(disease: str, topn: int = 80) -> dict:
    """
    组装疾病的完整语义画像数据。

    返回:
        {
            "disease": str,
            "top_clusters": [{cluster, size, words}],
            "top_terms": [str],
            "semantic_statistics": {
                "vocabulary_size": int,
                "avg_similarity_top20": float,
                "cluster_count": int,
                "cluster_distribution": [{cluster, count, ratio}]
            }
        }
    """
    model_path = os.path.join(MODEL_DIR, f"{disease}.model")

    if not os.path.exists(model_path):
        return {"error": f"模型不存在: {model_path}"}

    model = Word2Vec.load(model_path)
    query_word = DISEASE_QUERY.get(disease, disease)

    # --------------------------------------------------
    # 获取 top-N 相似词及其向量
    # --------------------------------------------------
    try:
        similar_words = model.wv.most_similar(query_word, topn=topn)
    except KeyError:
        return {"error": f"查询词 '{query_word}' 不在模型中"}

    words = [query_word]
    vectors = [model.wv[query_word]]

    for word, score in similar_words:
        if word in GRAPH_STOPWORDS:
            continue
        words.append(word)
        vectors.append(model.wv[word])

    vectors = np.array(vectors)

    # --------------------------------------------------
    # KMeans 聚类（与 graph_builder 保持一致）
    # --------------------------------------------------
    from sklearn.cluster import KMeans

    n_clusters = min(5, len(words))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    cluster_ids = kmeans.fit_predict(vectors)

    # --------------------------------------------------
    # 组装聚类数据
    # --------------------------------------------------
    cluster_map: dict[int, list[str]] = {}
    for i, word in enumerate(words):
        cid = int(cluster_ids[i])
        if cid not in cluster_map:
            cluster_map[cid] = []
        cluster_map[cid].append(word)

    total_words = len(words)
    top_clusters = []
    for cid in sorted(cluster_map.keys()):
        cluster_words = cluster_map[cid]
        top_clusters.append(
            {
                "cluster": cid,
                "size": len(cluster_words),
                "words": cluster_words[:15],  # 每个聚类最多 15 个词
            }
        )

    cluster_distribution = []
    for cid in sorted(cluster_map.keys()):
        count = len(cluster_map[cid])
        cluster_distribution.append(
            {
                "cluster": cid,
                "count": count,
                "ratio": round(count / total_words, 3),
            }
        )

    # --------------------------------------------------
    # 全局语义统计
    # --------------------------------------------------
    # Top-20 词的平均相似度
    top20_words = words[:20]
    avg_sim = 0.0
    pair_count = 0
    for i in range(len(top20_words)):
        for j in range(i + 1, len(top20_words)):
            try:
                sim = model.wv.similarity(top20_words[i], top20_words[j])
                avg_sim += sim
                pair_count += 1
            except KeyError:
                continue
    avg_sim = round(avg_sim / pair_count, 4) if pair_count > 0 else 0.0

    # 模型总词汇量
    vocab_size = len(model.wv)

    return {
        "disease": disease,
        "top_clusters": top_clusters,
        "top_terms": words[:40],
        "semantic_statistics": {
            "vocabulary_size": vocab_size,
            "avg_similarity_top20": avg_sim,
            "cluster_count": n_clusters,
            "cluster_distribution": cluster_distribution,
        },
    }
