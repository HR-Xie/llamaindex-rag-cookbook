"""
==============================================================================
01 - Simple RAG (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心流程:
  1. 加载 PDF 文档
  2. 文本分块 (SentenceSplitter)
  3. 本地 BGE 模型向量化 (无需 API Key)
  4. 存入 Milvus 向量数据库
  5. 用户查询 → 检索最相似的 Top-K 块 → 展示原文

API Key 需求: DeepSeek (仅用于 LLM 回答生成, 可选)
运行方式: python 01_simple_rag.py --query "你的问题"
==============================================================================
"""
import os
import sys
import argparse
import time

# 将父目录加入路径, 以便导入共享配置
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import get_llm, get_embed_model, get_milvus_vector_store, print_api_info
from llama_index.core import (
    VectorStoreIndex,           # 向量索引: 自动完成 embedding + 向量入库
    SimpleDirectoryReader,      # 文档加载器: 支持 PDF/TXT/CSV 等
    Settings,                   # 全局配置: 设置默认 LLM 和 Embedding 模型
    StorageContext,             # 存储上下文: 管理向量库和文档存储
)
from llama_index.core.node_parser import SentenceSplitter  # 文本分块器

# ============================================================
# 全局设置
# ============================================================
# 配置全局 LLM (DeepSeek) 和 Embedding 模型 (BGE 本地)
Settings.llm = get_llm()                   # 获取 DeepSeek LLM 实例
Settings.embed_model = get_embed_model()   # 获取本地 BGE Embedding 实例
Settings.chunk_size = 1000                 # 默认分块大小 (字符数)
Settings.chunk_overlap = 200               # 默认分块重叠 (字符数)


def build_index(pdf_path: str, collection_name: str = "simple_rag"):
    """
    构建向量索引: 加载 PDF → 分块 → 向量化 → 存入 Milvus
    Args:
        pdf_path: PDF 文件路径
        collection_name: Milvus 集合名称
    Returns:
        VectorStoreIndex: 已构建好的向量索引 (可直接用于查询)
    """
    print(f"\n{'='*60}")
    print(f"正在加载文档: {pdf_path}")
    print(f"{'='*60}")

    # ---------- 步骤1: 加载文档 ----------
    # SimpleDirectoryReader 自动检测文件类型, 加载 PDF/CSV/TXT 等
    start_time = time.time()
    documents = SimpleDirectoryReader(input_files=[pdf_path]).load_data()
    load_time = time.time() - start_time
    print(f"文档加载完成 ({load_time:.1f}s), 共 {len(documents)} 页")

    # ---------- 步骤2: 创建分块器 ----------
    # SentenceSplitter: 按句子边界切分, 保证语义完整性
    # chunk_size=1000: 每块约 1000 字符
    # chunk_overlap=200: 相邻块重叠 200 字符, 避免信息在边界处丢失
    splitter = SentenceSplitter(
        chunk_size=Settings.chunk_size,      # 每块最大字符数
        chunk_overlap=Settings.chunk_overlap, # 相邻块重叠字符数
    )

    # ---------- 步骤3: 创建 Milvus 向量存储 ----------
    # Milvus 是国产开源向量数据库, 支持十亿级向量检索
    vector_store = get_milvus_vector_store(
        collection_name=collection_name,  # 集合名, 不同脚本用不同名避免冲突
        overwrite=True,                   # 如果集合已存在则覆盖
    )

    # ---------- 步骤4: 构建存储上下文 ----------
    # StorageContext 将向量库和文档库绑定在一起
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # ---------- 步骤5: 构建向量索引 ----------
    # from_documents 会自动:
    #   ① 用 splitter 对文档分块
    #   ② 用 embed_model 对每个块生成向量
    #   ③ 将向量 + 原文存入 Milvus
    start_time = time.time()
    index = VectorStoreIndex.from_documents(
        documents,
        transformations=[splitter],          # 分块器作为转换步骤传入
        storage_context=storage_context,     # 指定 Milvus 作为存储后端
        show_progress=True,                  # 显示进度条
    )
    index_time = time.time() - start_time
    print(f"索引构建完成 ({index_time:.1f}s)")
    return index


def query_index(index, query: str, top_k: int = 2):
    """
    查询索引: 检索最相关的文档块并展示
    Args:
        index: VectorStoreIndex 实例
        query: 用户查询语句
        top_k: 返回的最相关块数量
    """
    print(f"\n{'='*60}")
    print(f"查询: {query}")
    print(f"{'='*60}")

    # ---------- 创建检索器 ----------
    # similarity_top_k=top_k: 返回相似度最高的 top_k 个文档节点
    retriever = index.as_retriever(similarity_top_k=top_k)

    # ---------- 执行检索 ----------
    start_time = time.time()
    nodes = retriever.retrieve(query)  # 返回 List[NodeWithScore]
    retrieve_time = time.time() - start_time

    # ---------- 展示结果 ----------
    print(f"\n检索完成 ({retrieve_time:.2f}s), 找到 {len(nodes)} 个相关块:\n")
    for i, node in enumerate(nodes, 1):
        score = node.score if node.score else 0.0  # 相似度分数 (越高越相关)
        text = node.node.text[:500]                 # 截取前 500 字符预览
        print(f"{'─'*60}")
        print(f"[块 {i}] 相似度: {score:.4f}")
        print(f"{'─'*60}")
        print(f"{text}...")
        print()

    return nodes


def generate_answer(index, query: str, top_k: int = 3):
    """
    使用检索到的上下文 + LLM 生成答案 (可选步骤)
    Args:
        index: VectorStoreIndex 实例
        query: 用户问题
        top_k: 检索的上下文块数
    Returns:
        str: LLM 生成的答案
    """
    # as_query_engine 封装了: 检索 → 拼接上下文 → 调 LLM → 返回答案
    # 这是一条完整的 RAG 问答链路
    query_engine = index.as_query_engine(similarity_top_k=top_k)
    response = query_engine.query(query)
    print(f"\n{'='*60}")
    print(f"LLM 答案:")
    print(f"{'='*60}")
    print(response)
    return response


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Simple RAG with LlamaIndex + Milvus + DeepSeek")
    parser.add_argument(
        "--path", type=str,
        default="../data/Understanding_Climate_Change.pdf",
        help="PDF 文件路径"
    )
    parser.add_argument(
        "--query", type=str,
        default="What is the main cause of climate change?",
        help="查询语句"
    )
    parser.add_argument(
        "--top_k", type=int, default=2,
        help="返回的最相关块数量"
    )
    parser.add_argument(
        "--generate", action="store_true",
        help="是否使用 LLM 生成答案 (需要 DeepSeek API Key)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_api_info()

    # 构建索引 (首次运行需要下载 BGE 模型 ~130MB)
    index = build_index(args.path)

    # 检索相关文档块
    nodes = query_index(index, args.query, top_k=args.top_k)

    # 如需 LLM 生成答案, 加 --generate 参数
    if args.generate:
        generate_answer(index, args.query, top_k=args.top_k)
