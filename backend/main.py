import sys
import os

sys.path.append(
    os.path.dirname(
        os.path.dirname(__file__)
    )
)

# 加载 .env 中的环境变量（DEEPSEEK_API_KEY 等）
try:
    from dotenv import load_dotenv
    load_dotenv(
        os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            ".env"
        )
    )
except ImportError:
    pass

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import DISEASES
BASE_DIR = os.path.dirname(
    os.path.dirname(__file__)
)
from backend.graph_builder import (
    build_graph_data,
    expand_word,
    build_embedding_space
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

app = FastAPI()

# =========================================
# 允许前端跨域
# =========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================================
# 首页
# =========================================

@app.get("/")
def home():

    return {
        "message": "DiaWordEmb Medical NLP API"
    }

# =========================================
# 获取疾病列表
# =========================================

@app.get("/diseases")
def get_diseases():

    return {
        "diseases": list(DISEASES.keys())
    }

# =========================================
# 获取图谱
# =========================================

@app.get("/graph/{disease}")
def get_graph(disease: str):

    if disease not in DISEASES:

        return {
            "error": "疾病不存在"
        }

    graph_data = build_graph_data(disease)

    return graph_data

# =========================================
# 动态扩展获得相似词
# =========================================
@app.get("/similar/{disease}/{word}")
def get_similar_words(
    disease: str,
    word: str
):
    from backend.graph_builder import expand_word

    return expand_word(
        disease,
        word
    )

# =========================================
# t-SNE 语义空间
# =========================================

@app.get("/embedding/{disease}")
def get_embedding(
    disease: str
):

    return build_embedding_space(
        disease
    )

# =========================================
# AI 语义分析端点
# =========================================

class GraphExplainRequest(BaseModel):
    disease: str
    center_node: str
    nodes: list[str]
    edges: list[dict]

class ClusterExplainRequest(BaseModel):
    disease: str
    cluster_id: int
    terms: list[str]

class RegionExplainRequest(BaseModel):
    disease: str
    region_terms: list[str]

class DiseaseExplainRequest(BaseModel):
    disease: str

@app.post("/ai/explain-graph")
async def ai_explain_graph(req: GraphExplainRequest):
    """AI 解释知识图谱子图的语义关系"""
    try:
        from backend.ai_service import explain_graph
        explanation = await explain_graph(
            disease=req.disease,
            center_node=req.center_node,
            nodes=req.nodes,
            edges=req.edges,
        )
        return {"success": True, "data": {"explanation": explanation}}
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.post("/ai/explain-cluster")
async def ai_explain_cluster(req: ClusterExplainRequest):
    """AI 解释聚类的医学主题"""
    try:
        from backend.ai_service import explain_cluster
        explanation = await explain_cluster(
            disease=req.disease,
            cluster_id=req.cluster_id,
            terms=req.terms,
        )
        return {"success": True, "data": {"explanation": explanation}}
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.post("/ai/explain-region")
async def ai_explain_region(req: RegionExplainRequest):
    """AI 解释 embedding 空间区域的语义"""
    try:
        from backend.ai_service import explain_region
        explanation = await explain_region(
            disease=req.disease,
            region_terms=req.region_terms,
        )
        return {"success": True, "data": {"explanation": explanation}}
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.post("/ai/explain-disease")
async def ai_explain_disease(req: DiseaseExplainRequest):
    """AI 生成完整疾病语义画像"""
    try:
        from backend.ai_service import explain_disease
        from backend.disease_profiler import build_disease_profile

        profile = build_disease_profile(req.disease)
        if "error" in profile:
            return {"success": False, "error": profile["error"]}

        explanation = await explain_disease(
            disease=req.disease,
            profile_data=profile,
        )
        return {
            "success": True,
            "data": {
                "profile": profile,
                "explanation": explanation,
            },
        }
    except Exception as e:
        return {"success": False, "error": str(e)}