"""
==============================================================================
07 - Context Enrichment Window Around Chunk (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  普通检索只返回最相似的 chunk, 但 chunk 周围的上下文可能有重要信息.
  解决方案: 检索到 chunk 后, 同时返回它左边和右边的相邻 chunk,
  拼接成一个更大的 "上下文窗口".

  例如: chunk_5 最匹配, 同时拉取 chunk_4 和 chunk_6, 三个拼在一起.

API Key 需求: 无 (仅向量检索 + 元数据查询)
运行方式: python 07_context_enrichment.py --query "你的问题"
==============================================================================
"""
import os
import sys
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import get_embed_model, get_milvus_vector_store, print_api_info
from llama_index.core import (
    VectorStoreIndex,
    Document,
    Settings,
    StorageContext,
)
from llama_index.core.node_parser import SentenceSplitter


class ContextEnrichmentRAG:
    """
    上下文窗口丰富 RAG:
    1. 分块时给每个块标上序号
    2. 检索到目标块后, 按序号取相邻块
    3. 拼接形成更大的上下文窗口
    """

    def __init__(self, chunk_size=400, chunk_overlap=200):
        """
        Args:
            chunk_size: 分块大小
            chunk_overlap: 分块重叠
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embed_model = get_embed_model()
        self.nodes = []          # 有序节点列表 (按序号索引)
        self.index = None        # 向量索引

        # ---------- 构建带序号的小型知识库 ----------
        self._build_knowledge_base()

    def _build_knowledge_base(self):
        """
        AI 简史" 构建知识库, 每个 chunk 带 metadata["chunk_idx"] 序号
        这样检索到某块后, 可以按序号拉取前后邻居.
        """
        # 构建一篇关于 AI 历史的示范文档
        content = """
Artificial Intelligence (AI) has a rich history dating back to the mid-20th century. The term "Artificial Intelligence" was coined in 1956 at the Dartmouth Conference, marking the field's official beginning.

In the 1950s and 1960s, AI research focused on symbolic methods and problem-solving. The Logic Theorist, created in 1955 by Allen Newell and Herbert A. Simon, is often considered the first AI program.

The 1960s saw the development of expert systems, which used predefined rules to solve complex problems. DENDRAL, created in 1965, was one of the first expert systems, designed to analyze chemical compounds.

However, the 1970s brought the first "AI Winter," a period of reduced funding and interest in AI research, largely due to overpromised capabilities and underdelivered results.

The 1980s saw a resurgence with the popularization of expert systems in corporations. The Japanese government's Fifth Generation Computer Project also spurred increased investment in AI research globally.

Neural networks gained prominence in the 1980s and 1990s. The backpropagation algorithm, although discovered earlier, became widely used for training multi-layer networks during this time.

The late 1990s and 2000s marked the rise of machine learning approaches. Support Vector Machines (SVMs) and Random Forests became popular for various classification and regression tasks.

Deep Learning, a subset of machine learning using neural networks with many layers, began to show promising results in the early 2010s. The breakthrough came in 2012 when a deep neural network significantly outperformed other machine learning methods in the ImageNet competition.

Since then, deep learning has revolutionized many AI applications, including image and speech recognition, natural language processing, and game playing. In 2016, Google's AlphaGo defeated a world champion Go player, a landmark achievement in AI.

The current era of AI is characterized by the integration of deep learning with other AI techniques, the development of more efficient and powerful hardware, and the ethical considerations surrounding AI deployment.

Transformers, introduced in 2017, have become a dominant architecture in natural language processing, enabling models like GPT (Generative Pre-trained Transformer) to generate human-like text.

As AI continues to evolve, new challenges and opportunities arise. Explainable AI, robust and fair machine learning, and artificial general intelligence (AGI) are among the key areas of current and future research in the field.
"""
        # 将文档按 chunk_size 手动分块并编号
        words = content.split()
        self.nodes = []
        for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
            chunk_words = words[i:i + self.chunk_size]
            chunk_text = " ".join(chunk_words)
            chunk_idx = len(self.nodes)              # 按顺序编号
            self.nodes.append(
                Document(
                    text=chunk_text,
                    metadata={"chunk_idx": chunk_idx},  # 标记序号
                )
            )
            if i + self.chunk_size >= len(words):
                break

        print(f"知识库构建完成: {len(self.nodes)} 个有序块")

        # ---------- 建 Milvus 索引 ----------
        vector_store = get_milvus_vector_store("context_enrich", overwrite=True)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        self.index = VectorStoreIndex.from_documents(
            self.nodes,
            storage_context=storage_context,
            show_progress=True,
        )

    def retrieve_with_neighbors(self, query: str, num_neighbors=1) -> list:
        """
        检索并附加相邻块
        Args:
            query: 用户查询
            num_neighbors: 每侧取几个邻居 (1=左右各1个, 共3个块)
        Returns:
            list[str]: 拼接后的上下文块列表
        """
        # ---------- 步骤1: 普通向量检索 ----------
        retriever = self.index.as_retriever(similarity_top_k=1)  # 只取最相关的 1 个
        top_nodes = retriever.retrieve(query)
        if not top_nodes:
            return []

        result_sequences = []
        for node in top_nodes:
            current_idx = node.metadata.get("chunk_idx")  # 获取序号
            if current_idx is None:
                result_sequences.append(node.text)
                continue

            # ---------- 步骤2: 计算邻居范围 ----------
            start_idx = max(0, current_idx - num_neighbors)          # 不能小于 0
            end_idx = min(len(self.nodes), current_idx + num_neighbors + 1)  # 不能超出

            # ---------- 步骤3: 拼接块 ----------
            context_parts = []
            for idx in range(start_idx, end_idx):
                context_parts.append(self.nodes[idx].text)

            # 拼接, 去重处理 overlap
            enriched_text = context_parts[0]
            for part in context_parts[1:]:
                overlap = self.chunk_overlap
                if len(enriched_text) > overlap:
                    # 找到前一个块的 overlap 开始位置
                    enriched_text = enriched_text[:len(enriched_text) - overlap] + part
                else:
                    enriched_text += part

            result_sequences.append(enriched_text)

        return result_sequences

    def run(self, query: str, num_neighbors=1):
        """
        展示 baseline vs enriched 对比
        Args:
            query: 查询
            num_neighbors: 邻居数量
        """
        # Baseline: 普通检索 (仅最相关的一个块)
        retriever = self.index.as_retriever(similarity_top_k=1)
        baseline_nodes = retriever.retrieve(query)
        baseline = baseline_nodes[0].text if baseline_nodes else "无结果"

        # Enriched: 附加相邻块的上下文窗口
        enriched = self.retrieve_with_neighbors(query, num_neighbors)

        print(f"\n{'='*60}")
        print(f"查询: {query}")
        print(f"{'='*60}")
        print(f"\n【Baseline - 仅检索到的最相关块】:")
        print(f"{baseline[:500]}")
        print(f"\n【Enriched - 附加了 {num_neighbors} 个相邻块的上下文窗口】:")
        for i, text in enumerate(enriched):
            print(f"{text[:500]}")


def parse_args():
    parser = argparse.ArgumentParser(description="Context Enrichment RAG")
    parser.add_argument(
        "--query", type=str,
        default="When did deep learning become prominent in AI?",
        help="查询语句"
    )
    parser.add_argument(
        "--num_neighbors", type=int, default=1,
        help="每侧取几个相邻块"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_api_info()

    Settings.embed_model = get_embed_model()

    rag = ContextEnrichmentRAG()
    rag.run(args.query, num_neighbors=args.num_neighbors)
