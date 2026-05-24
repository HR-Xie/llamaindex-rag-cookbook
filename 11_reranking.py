"""
==============================================================================
11 - Reranking (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  初检 (初始检索) 用快速方法召回 Top-N (如 30 个候选),
  再用重排序模型 (LLM 或 Cross-Encoder) 精细挑出最相关的 Top-K (如 3 个).

  这是 "粗筛 + 精排" 策略:
  1. 向量检索召回候选 (快速, 但不够准)
  2. LLM / Cross-Encoder 重排 (慢但精确, 只对候选集)

API Key 需求: DeepSeek (LLM Reranker 模式)
运行方式: python 11_reranking.py --query "你的问题" --mode llm
==============================================================================
"""
import os
import sys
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
from llama_index.core.postprocessor import (
    LLMRerank,              # LLM 重排序: 让 LLM 打分
    SentenceTransformerRerank,  # Cross-Encoder 重排序: 用专用模型
)


class RerankingRAG:
    """
    重排序 RAG:
    1. 加载 PDF, 建索引
    2. 初检取 Top-20 候选
    3. 用 LLM 或 Cross-Encoder 精排, 保留 Top-3
    """

    def __init__(self, pdf_path: str):
        """加载并建索引"""
        self.llm = get_llm()
        self.embed_model = get_embed_model()

        documents = SimpleDirectoryReader(input_files=[pdf_path]).load_data()
        splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)
        vector_store = get_milvus_vector_store("reranking", overwrite=True)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        self.index = VectorStoreIndex.from_documents(
            documents,
            transformations=[splitter],
            storage_context=storage_context,
            show_progress=True,
        )
        print("索引完成")

    def query_with_llm_rerank(self, query: str, top_k=20, rerank_top_n=3):
        """
        LLM 重排序: DeepSeek 对每个候选 chunk 打分
        Args:
            query: 用户查询
            top_k: 初检候选数 (召回)
            rerank_top_n: 重排后保留数 (精排)
        """
        retriever = self.index.as_retriever(similarity_top_k=top_k)

        # LLMRerank: 对每个候选用 LLM 判断 "与 query 的相关性"
        reranker = LLMRerank(
            llm=self.llm,
            top_n=rerank_top_n,
            choice_batch_size=10,   # 每批处理 10 个候选
        )

        from llama_index.core.query_engine import RetrieverQueryEngine
        query_engine = RetrieverQueryEngine.from_args(
            retriever=retriever,
            node_postprocessors=[reranker],
            llm=self.llm,
        )
        response = query_engine.query(query)
        return response

    def query_with_cross_encoder_rerank(self, query: str, top_k=20, rerank_top_n=3):
        """
        Cross-Encoder 重排序: 用专用打分模型 (本地, 无需 API)
        Args:
            query: 用户查询
            top_k: 初检候选数
            rerank_top_n: 重排后保留数
        """
        retriever = self.index.as_retriever(similarity_top_k=top_k)

        # SentenceTransformerRerank 使用 ms-marco 微调的 Cross-Encoder
        # 将 (query, chunk) 成对输入, 输出相关性分数
        # 首次运行会自动下载模型 (~200MB)
        cross_encoder_reranker = SentenceTransformerRerank(
            model="cross-encoder/ms-marco-MiniLM-L-6-v2",  # 轻量级 Cross-Encoder
            top_n=rerank_top_n,
        )

        from llama_index.core.query_engine import RetrieverQueryEngine
        query_engine = RetrieverQueryEngine.from_args(
            retriever=retriever,
            node_postprocessors=[cross_encoder_reranker],
            llm=self.llm,
        )
        response = query_engine.query(query)
        return response


def parse_args():
    parser = argparse.ArgumentParser(description="Reranking RAG")
    parser.add_argument(
        "--path", type=str,
        default="../data/Understanding_Climate_Change.pdf",
        help="PDF 文件路径"
    )
    parser.add_argument(
        "--query", type=str,
        default="What are the impacts of climate change?",
        help="查询语句"
    )
    parser.add_argument(
        "--mode", type=str,
        default="llm", choices=["llm", "cross_encoder"],
        help="重排序方式: llm=DeepSeek打分, cross_encoder=本地专用模型"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_api_info()

    Settings.llm = get_llm()
    Settings.embed_model = get_embed_model()

    rag = RerankingRAG(args.path)

    if args.mode == "llm":
        print(f"\n使用 LLM 重排序 (DeepSeek)...")
        response = rag.query_with_llm_rerank(args.query)
    else:
        print(f"\n使用 Cross-Encoder 重排序 (本地模型)...")
        response = rag.query_with_cross_encoder_rerank(args.query)

    print(f"\n{'='*60}")
    print(f"查询: {args.query}")
    print(f"答案: {response}")
    print(f"\n源文档 ({len(response.source_nodes)} 个):")
    for i, node in enumerate(response.source_nodes, 1):
        print(f"\n── 文档 {i} (得分: {node.score:.4f}) ──")
        print(node.node.text[:300])
