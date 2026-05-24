"""
==============================================================================
08 - Contextual Compression (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  普通检索返回整个 chunk, 里面可能有大量无关内容.
  上下文压缩: 检索后, 用 LLM 对每个 chunk "挤压" —
  只保留与 query 相关的部分, 丢掉无关内容.
  这样传给 LLM 的上下文更精炼, 回答更准确.

流程:
  query → 检索 Top-K chunk → LLM 压缩每个 chunk → 拼接精简上下文 → 生成答案

API Key 需求: DeepSeek (压缩 + 回答生成)
运行方式: python 08_contextual_compression.py --query "你的问题"
==============================================================================
"""
import os
import sys
import time
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import get_llm, get_embed_model, get_milvus_vector_store, print_api_info
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import LLMRerank           # LLM 重排序/压缩
from llama_index.core.query_engine import RetrieverQueryEngine  # 检索+问答引擎


class ContextCompressionRAG:
    """
    上下文压缩 RAG:
    1. 加载 PDF, 建索引
    2. 创建带压缩的查询引擎
    3. 查询: 检索 → LLM 压缩 → 生成答案
    """

    def __init__(self, pdf_path: str):
        """
        Args:
            pdf_path: PDF 文件路径
        """
        self.llm = get_llm()
        self.embed_model = get_embed_model()

        # ---------- 步骤1: 加载文档 ----------
        print(f"\n正在加载: {pdf_path}")
        documents = SimpleDirectoryReader(input_files=[pdf_path]).load_data()

        # ---------- 步骤2: 分块 ----------
        splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)

        # ---------- 步骤3: 建 Milvus 索引 ----------
        vector_store = get_milvus_vector_store("context_compress", overwrite=True)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        self.index = VectorStoreIndex.from_documents(
            documents,
            transformations=[splitter],
            storage_context=storage_context,
            show_progress=True,
        )

    def query(self, query: str, top_k=5, rerank_top_n=3):
        """
        执行带压缩的查询
        Args:
            query: 用户查询
            top_k: 初始检索数量
            rerank_top_n: 压缩后保留数量
        """
        print(f"\n{'='*60}")
        print(f"查询: {query}")
        print(f"{'='*60}")

        # ---------- 步骤1: 创建检索器 ----------
        retriever = self.index.as_retriever(similarity_top_k=top_k)

        # ---------- 步骤2: 创建 LLM 压缩器 ----------
        # LLMRerank: 对检索到的每个 chunk, 让 LLM 打分 "与 query 的相关性"
        # 只保留得分最高的 rerank_top_n 个 chunk
        reranker = LLMRerank(
            llm=self.llm,                     # DeepSeek 用于打分
            top_n=rerank_top_n,               # 最终保留的 chunk 数
            choice_batch_size=5,              # 每批处理的 chunk 数
        )

        # ---------- 步骤3: 创建查询引擎 ----------
        # RetrieverQueryEngine = 检索 + 后处理 + 合成答案
        query_engine = RetrieverQueryEngine.from_args(
            retriever=retriever,
            node_postprocessors=[reranker],   # 先检索, 再用 LLM 压缩/重排
            llm=self.llm,
        )

        # ---------- 步骤4: 查询 ----------
        start_time = time.time()
        response = query_engine.query(query)
        elapsed = time.time() - start_time

        print(f"\n查询耗时: {elapsed:.1f}s")
        print(f"\n答案:\n{response}")

        # 展示压缩后的源文档
        print(f"\n使用的源文档 ({len(response.source_nodes)} 个):")
        for i, node in enumerate(response.source_nodes, 1):
            print(f"\n── 源文档 {i} (得分: {node.score:.4f}) ──")
            print(node.node.text[:300])


def parse_args():
    parser = argparse.ArgumentParser(description="Contextual Compression RAG")
    parser.add_argument(
        "--path", type=str,
        default="../data/Understanding_Climate_Change.pdf",
        help="PDF 文件路径"
    )
    parser.add_argument(
        "--query", type=str,
        default="What is the greenhouse effect?",
        help="查询语句"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_api_info()

    # 全局配置
    Settings.llm = get_llm()
    Settings.embed_model = get_embed_model()

    rag = ContextCompressionRAG(args.path)
    rag.query(args.query)
