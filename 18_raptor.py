"""
==============================================================================
18 - RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval)
     (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  人类阅读长文档时会先看摘要, 看摘要还不够再深入细节.
  RAPTOR 构建一个 "树状摘要结构":

  Level 0 (叶子): 原始文档块
  Level 1:       对 Level 0 的块做聚类 → 每个簇生成摘要
  Level 2:       对 Level 1 的摘要再聚类 → 生成更高层摘要
  ...
  直到只剩一个根摘要.

  检索时: 在树的各层同时搜索, 大方向用摘要层, 细节用叶子层.

API Key 需求: DeepSeek (生成各层摘要)
运行方式: python 18_raptor.py --query "你的问题"
==============================================================================
"""
import os
import sys
import logging
import argparse
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import get_llm, get_embed_model, get_milvus_vector_store, print_api_info
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Document,
    Settings,
    StorageContext,
)

logging.basicConfig(level=logging.INFO)


class RAPTOR:
    """
    RAPTOR 树状摘要检索:
    1. 原始文档块 (Level 0)
    2. 聚类 → 每簇生成摘要 (Level 1)
    3. 对摘要再聚类 → 更高层摘要 (Level 2, ...)
    4. 所有层级都存入 Milvus, 检索时全局搜索
    """

    def __init__(self, texts: list, max_levels=3):
        """
        Args:
            texts: 原始文本列表
            max_levels: 最大层级数 (默认3层)
        """
        self.texts = texts
        self.max_levels = max_levels
        self.llm = get_llm()
        self.embed_model = get_embed_model()
        self.tree_results = {}  # {level: DataFrame}

    def _embed_texts(self, texts: list) -> np.ndarray:
        """对文本列表做 embedding"""
        return np.array(self.embed_model.get_text_embedding_batch(texts))

    def _cluster_texts(self, embeddings: np.ndarray, n_clusters: int) -> np.ndarray:
        """
        用高斯混合模型 (GMM) 做软聚类
        GMM 比 K-Means 更好: 允许一个点属于多个簇 (软分配)
        Args:
            embeddings: 文本向量矩阵
            n_clusters: 簇的数量
        Returns:
            np.ndarray: 每个文本的簇标签
        """
        n_components = min(n_clusters, len(embeddings) // 2 + 1)
        n_components = max(n_components, 1)
        gm = GaussianMixture(n_components=n_components, random_state=42)
        return gm.fit_predict(embeddings)

    def _summarize_batch(self, texts: list) -> str:
        """
        对一组文本生成一个总结性摘要
        Args:
            texts: 同簇的文本列表
        Returns:
            str: 摘要
        """
        combined = " ".join(texts)[:3000]  # 限制长度避免超 token 限制
        prompt = (
            f"Summarize the following texts into one concise summary "
            f"that captures the key points:\n\n{combined}\n\nSummary:"
        )
        return self.llm.complete(prompt).text.strip()

    def build_tree(self):
        """
        构建 RAPTOR 树
        Level 0: 原始文本
        Level N: 对上一层聚类 + 摘要
        """
        current_texts = list(self.texts)
        current_metadata = [
            {"level": 0, "origin": "original"}
            for _ in current_texts
        ]

        for level in range(1, self.max_levels + 1):
            print(f"\n{'='*40}")
            print(f"构建 Level {level}...")
            print(f"{'='*40}")

            # ---------- 对当前文本做 embedding ----------
            embeddings = self._embed_texts(current_texts)

            # ---------- 聚类 ----------
            n_clusters = min(10, max(1, len(current_texts) // 2))
            labels = self._cluster_texts(embeddings, n_clusters)
            print(f"  分为 {len(set(labels))} 个簇")

            # ---------- 保存当前层 ----------
            df = pd.DataFrame({
                "text": current_texts,
                "embedding": list(embeddings),
                "cluster": labels,
                "metadata": current_metadata,
            })
            self.tree_results[level - 1] = df

            # ---------- 对每个簇生成摘要 ----------
            summaries = []
            new_metadata = []
            for cluster_id in set(labels):
                cluster_mask = labels == cluster_id
                cluster_texts = [current_texts[i] for i, m in enumerate(cluster_mask) if m]
                summary = self._summarize_batch(cluster_texts)
                summaries.append(summary)
                new_metadata.append({
                    "level": level,
                    "origin": f"summary_cluster_{cluster_id}_level_{level-1}",
                })
                print(f"  簇 {cluster_id}: {len(cluster_texts)} 文本 → 1 摘要")

            # ---------- 准备下一层 ----------
            current_texts = summaries
            current_metadata = new_metadata

            # 如果只剩一个摘要, 停止
            if len(current_texts) <= 1:
                print(f"  达到根节点, 停止")
                # 保存最终层
                self.tree_results[level] = pd.DataFrame({
                    "text": current_texts,
                    "embedding": list(self._embed_texts(current_texts)),
                    "cluster": [0],
                    "metadata": current_metadata,
                })
                break

        total_docs = sum(len(df) for df in self.tree_results.values())
        print(f"\nRAPTOR 树构建完成: {len(self.tree_results)} 层, "
              f"共 {total_docs} 个文档 (原始+摘要)")

    def build_global_index(self):
        """
        将所有层级的所有文档 (原始+摘要) 存入一个全局 Milvus 索引
        """
        all_texts = []
        all_metadata = []
        all_embeddings = []

        for level, df in self.tree_results.items():
            for _, row in df.iterrows():
                all_texts.append(str(row["text"]))
                all_metadata.append(row["metadata"])
                if isinstance(row["embedding"], np.ndarray):
                    all_embeddings.append(row["embedding"].tolist())
                else:
                    all_embeddings.append(row["embedding"])

        print(f"\n构建全局索引: {len(all_texts)} 个文档...")
        documents = [
            Document(text=text, metadata=meta)
            for text, meta in zip(all_texts, all_metadata)
        ]

        vector_store = get_milvus_vector_store("raptor", overwrite=True)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            show_progress=True,
        )
        return index

    def query(self, query: str, k=5):
        """
        RAPTOR 查询: 在全局索引中搜索 (同时搜原始块和摘要)
        """
        if not self.tree_results:
            self.build_tree()

        index = self.build_global_index()
        retriever = index.as_retriever(similarity_top_k=k)
        nodes = retriever.retrieve(query)

        # 生成答案
        context = "\n\n".join([n.node.text for n in nodes])
        answer = self.llm.complete(
            f"Based on the following context, answer the question.\n\n"
            f"Context:\n{context[:4000]}\n\n"
            f"Question: {query}\n\nAnswer:"
        ).text.strip()

        return answer, nodes


def parse_args():
    parser = argparse.ArgumentParser(description="RAPTOR RAG")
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
    parser.add_argument("--max_levels", type=int, default=3, help="RAPTOR 树最大层数")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_api_info()

    Settings.llm = get_llm()
    Settings.embed_model = get_embed_model()

    # 加载 PDF 文本
    documents = SimpleDirectoryReader(input_files=[args.path]).load_data()
    texts = [doc.text for doc in documents[:10]]  # 取前10页做演示
    print(f"加载了 {len(texts)} 段文本")

    raptor = RAPTOR(texts, max_levels=args.max_levels)
    answer, nodes = raptor.query(args.query)

    print(f"\n{'='*60}")
    print(f"RAPTOR 答案:")
    print(f"{'='*60}")
    print(answer)
    print(f"\n相关文档 (从 {len(nodes)} 个节点):")
    for i, node in enumerate(nodes, 1):
        level = node.metadata.get("level", "?")
        print(f"  {i}. [Level {level}] {node.node.text[:100]}...")
