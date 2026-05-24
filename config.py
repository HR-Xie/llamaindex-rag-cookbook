"""
共享配置模块 - 所有脚本从此处导入 LLM / Embedding / Milvus 设置
使用前请:
  1. 启动 Milvus Docker: docker run -d --name milvus-standalone -p 19530:19530 -p 9091:9091 milvusdb/milvus:latest
  2. 在 .env 文件中设置 DEEPSEEK_API_KEY=你的key
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# DeepSeek API 配置 (OpenAI 兼容接口)
# 需要 DeepSeek API Key: 在 .env 文件中设置 DEEPSEEK_API_KEY=sk-xxx
# 申请地址: https://platform.deepseek.com/api_keys
# ============================================================
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"  # DeepSeek-V3, 性价比高

# ============================================================
# Embedding 模型 (本地运行, 无需 API Key)
# BGE-small 英文模型, 384维, 轻量快速
# 首次使用会自动从 HuggingFace 下载 (~130MB)
# ============================================================
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384

# ============================================================
# Milvus 向量数据库 (需要本地 Docker 运行)
# 启动命令: docker run -d --name milvus-standalone -p 19530:19530 -p 9091:9091 milvusdb/milvus:latest
# ============================================================
MILVUS_HOST = "localhost"
MILVUS_PORT = 19530
MILVUS_URI = f"http://{MILVUS_HOST}:{MILVUS_PORT}"

def get_llm(temperature=0, max_tokens=4000):
    """
    获取 DeepSeek LLM 实例
    首次调用时检查 DEEPSEEK_API_KEY 是否已配置
    Args:
        temperature: 生成温度, 0=确定性输出
        max_tokens: 最大生成长度
    Returns:
        llama_index.llms.openai.OpenAI 实例
    """
    if not DEEPSEEK_API_KEY:
        raise ValueError(
            "请在 .env 文件中设置 DEEPSEEK_API_KEY=你的key\n"
            "申请地址: https://platform.deepseek.com/api_keys"
        )
    from llama_index.llms.openai import OpenAI
    return OpenAI(
        model=DEEPSEEK_MODEL,
        api_key=DEEPSEEK_API_KEY,
        api_base=DEEPSEEK_BASE_URL,  # DeepSeek 兼容 OpenAI 接口
        temperature=temperature,
        max_tokens=max_tokens,
    )


def get_embed_model():
    """
    获取本地 HuggingFace Embedding 模型实例
    Returns:
        llama_index.embeddings.huggingface.HuggingFaceEmbedding 实例
    """
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    return HuggingFaceEmbedding(
        model_name=EMBEDDING_MODEL_NAME,
        embed_batch_size=32,  # 批量处理大小
        trust_remote_code=True,  # 允许加载自定义模型代码
    )


def get_milvus_vector_store(collection_name: str, overwrite: bool = True):
    """
    获取 Milvus 向量存储实例
    Args:
        collection_name: 集合名称, 每个脚本使用不同的名字避免冲突
        overwrite: 是否覆盖已有同名集合
    Returns:
        llama_index.vector_stores.milvus.MilvusVectorStore 实例
    """
    from llama_index.vector_stores.milvus import MilvusVectorStore
    return MilvusVectorStore(
        uri=MILVUS_URI,
        collection_name=collection_name,
        dim=EMBEDDING_DIM,
        overwrite=overwrite,
    )


def print_api_info():
    """打印当前使用的 API 配置信息"""
    print(f"LLM: DeepSeek ({DEEPSEEK_MODEL}) via {DEEPSEEK_BASE_URL}")
    print(f"Embedding: {EMBEDDING_MODEL_NAME} (本地, {EMBEDDING_DIM}维)")
    print(f"Vector Store: Milvus @ {MILVUS_URI}")
