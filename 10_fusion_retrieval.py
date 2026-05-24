"""
==============================================================================
10 - Fusion Retrieval (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  单一检索方式有盲区:
  - 向量检索擅长语义匹配, 但可能漏掉精确关键词
  - BM25 擅长关键词匹配, 但不懂同义词/语义

  融合检索: 向量检索 + BM25 关键词检索 → 加权合并 → 互补优势

算法:
  1. 向量检索得到 cosine 相似度分数
  2. BM25 得到关键词匹配分数
  3. 两个分数各自归一化 → 加权求和 → 重排序 → 返回 Top-K

API Key 需求: 无 (仅向量检索 + BM25, 本地计算)
运行方式: python 10_fusion_retrieval.py --query "你的问题"
==============================================================================
"""
import os
import sys
import argparse
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import get_embed_model, get_milvus_vector_store, print_api_info
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
)
from llama_index.core.node_parser import SentenceSplitter
from rank_bm25 import BM25Okapi  # BM25 关键词检索库


class FusionRetrievalRAG:
    """
    融合检索 RAG:
    1. 加载 PDF, 建 Milvus 向量库 (语义检索)
    2. 同时创建 BM25 索引 (关键词检索)
    3. 查询时两种分数加权合并
    """

    def __init__(self, pdf_path: str, chunk_size=1000, chunk_overlap=200):
        """
        Args:
            pdf_path: PDF 路径
            chunk_size: 分块大小
            chunk_overlap: 分块重叠
        """
        self.embed_model = get_embed_model()

        # ---------- 步骤1: 加载并分块 ----------
        print(f"正在加载: {pdf_path}")
        documents = SimpleDirectoryReader(input_files=[pdf_path]).load_data()
        splitter = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self.nodes = splitter.get_nodes_from_documents(documents)
        print(f"分为 {len(self.nodes)} 个块")

        # ---------- 步骤2: 建向量库 (Milvus) ----------
        vector_store = get_milvus_vector_store("fusion_retrieval", overwrite=True)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        self.index = VectorStoreIndex(
            nodes=self.nodes,
            storage_context=storage_context,
            show_progress=True,
        )

        # ---------- 步骤3: 建 BM25 索引 ----------
        # BM25 基于词频统计, 对精确关键词匹配效果好
        # 分词: 把每个 chunk 的文本按空格拆成词列表
        tokenized_chunks = [node.text.split() for node in self.nodes]
        self.bm25 = BM25Okapi(tokenized_chunks)  # BM25 索引
        print(f"BM25 索引构建完成 ({len(tokenized_chunks)} 个文档)")

    def fusion_retrieve(self, query: str, k=5, alpha=0.5):
        """
        融合检索: 向量 + BM25 加权合并 (Reciprocal Rank Fusion)
        Args:
            query: 用户查询
            k: 返回数量
            alpha: 向量检索权重 (1-alpha = BM25 权重)
                0.0 = 纯 BM25, 1.0 = 纯向量
        Returns:
            list: Top-K 文档节点
        """
        # ---------- 步骤1: 向量检索 ----------
        retriever = self.index.as_retriever(similarity_top_k=k * 3)
        vector_nodes = retriever.retrieve(query)

        # ---------- 步骤2: BM25 检索 ----------
        query_tokens = query.split()
        bm25_scores_all = np.array(self.bm25.get_scores(query_tokens))

        # 取 BM25 Top-K*3 的节点 (按分数降序)
        bm25_top_indices = np.argsort(bm25_scores_all)[::-1][:k * 3]
        bm25_top_nodes = [self.nodes[i] for i in bm25_top_indices]

        # ---------- 步骤3: 构建候选并集 ----------
        # 将向量结果和BM25结果合并，为每个候选计算 RRF 分数
        all_candidates = {}  # node_id -> node

        # 向量候选 (rank 越小越好)
        for rank, node in enumerate(vector_nodes):
            node_id = node.node.node_id
            if node_id not in all_candidates:
                all_candidates[node_id] = {
                    "node": node,
                    "vector_rank": rank,
                    "bm25_rank": None,
                }

        # BM25 候选
        for rank, node in enumerate(bm25_top_nodes):
            node_id = node.node_id
            if node_id in all_candidates:
                all_candidates[node_id]["bm25_rank"] = rank
            else:
                all_candidates[node_id] = {
                    "node": node,
                    "vector_rank": None,
                    "bm25_rank": rank,
                }

        # ---------- 步骤4: Reciprocal Rank Fusion (RRF) ----------
        # RRF: score = Σ 1/(60 + rank), 两个方法独立排序再融合
        # 加权 RRF: score = alpha/(60+v_rank) + (1-alpha)/(60+b_rank)
        def rrf_score(rank, default_rank=k * 3):
            """RRF 分数: 排名越高(数字越小)分数越高"""
            r = rank if rank is not None else default_rank
            return 1.0 / (60 + r)

        for info in all_candidates.values():
            v_score = rrf_score(info["vector_rank"])
            b_score = rrf_score(info["bm25_rank"])
            info["combined"] = alpha * v_score + (1 - alpha) * b_score

        # ---------- 步骤5: 按综合分数排序 ----------
        sorted_candidates = sorted(
            all_candidates.values(),
            key=lambda x: x["combined"],
            reverse=True,
        )
        result_nodes = [c["node"] for c in sorted_candidates[:k]]
        return result_nodes


def parse_args():
    parser = argparse.ArgumentParser(description="Fusion Retrieval (Vector + BM25)")
    parser.add_argument(
        "--path", type=str,
        default="../data/Understanding_Climate_Change.pdf",
        help="PDF 文件路径"
    )
    parser.add_argument(
        "--query", type=str,
        default="What are the impacts of climate change on the environment?",
        help="查询语句"
    )
    parser.add_argument("--k", type=int, default=5, help="返回数量")
    parser.add_argument(
        "--alpha", type=float, default=0.5,
        help="向量权重 (0=纯BM25, 1=纯向量, 0.5=各半)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_api_info()

    Settings.embed_model = get_embed_model()

    # 初始化融合检索引擎
    fusion_rag = FusionRetrievalRAG(args.path)

    # 融合检索
    nodes = fusion_rag.fusion_retrieve(args.query, k=args.k, alpha=args.alpha)

    print(f"\n{'='*60}")
    print(f"融合检索结果 (向量权重={args.alpha}, BM25权重={1-args.alpha})")
    print(f"查询: {args.query}")
    print(f"{'='*60}")
    for i, node in enumerate(nodes, 1):
        print(f"\n── 结果 {i} (综合分数: {node.score:.4f}) ──")
        print(node.node.text[:400])
