"""
==============================================================================
17 - Graph RAG (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  普通 RAG 把文档看成孤立的 chunk, 忽略了它们之间的关系.
  Graph RAG 构建知识图谱:
  - 节点 = 文档 chunk
  - 边 = chunk 之间的语义相似度 + 共享概念
  - 查询时沿着图的边遍历, 找到最相关的信息子图

流程:
  文档 → 分块 → 提取概念 → 计算相似度 → 建图 → 图遍历检索

API Key 需求: DeepSeek (概念提取 + 答案生成)
运行方式: python 17_graph_rag.py --query "你的问题"
==============================================================================
"""
import os
import sys
import argparse
import heapq
import networkx as nx
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import get_llm, get_embed_model, get_milvus_vector_store, print_api_info
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Document,
    Settings,
    StorageContext,
)
from llama_index.core.node_parser import SentenceSplitter


class KnowledgeGraph:
    """
    知识图谱:
    - 节点: 存储文档块的文本 + 提取的概念
    - 边: 基于相似度 + 共享概念计算权重
    """

    def __init__(self, edge_threshold=0.7):
        """
        Args:
            edge_threshold: 建边的相似度阈值 (0.7 = 相似度 > 0.7 才连边)
        """
        self.graph = nx.Graph()           # networkx 无向图
        self.edge_threshold = edge_threshold
        self.llm = get_llm()              # 用于概念提取
        self.embed_model = get_embed_model()

    def build_graph(self, nodes: list):
        """
        构建知识图谱
        Args:
            nodes: 文档块节点列表
        """
        print(f"\n构建知识图谱 ({len(nodes)} 个节点)...")

        # ---------- 步骤1: 添加节点 ----------
        for i, node in enumerate(nodes):
            self.graph.add_node(i, content=node.text)

        # ---------- 步骤2: 为每个节点提取概念 ----------
        self._extract_concepts(nodes)

        # ---------- 步骤3: 计算节点间相似度并建边 ----------
        texts = [n.text for n in nodes]
        embeddings = self._compute_embeddings(texts)
        self._add_edges(embeddings, nodes)

        print(f"图谱完成: {self.graph.number_of_nodes()} 节点, "
              f"{self.graph.number_of_edges()} 边")

    def _extract_concepts(self, nodes):
        """
        为每个节点提取关键概念 (并行处理)
        """
        def extract_for_node(content):
            prompt = (
                f"Extract 3-5 key concepts from this text, "
                f"as comma-separated keywords:\n\n{content[:500]}\n\nKey concepts:"
            )
            response = self.llm.complete(prompt)
            concepts = [c.strip() for c in response.text.strip().split(",")]
            return concepts

        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_idx = {
                executor.submit(extract_for_node, node.text): i
                for i, node in enumerate(nodes)
            }
            for future in tqdm(
                as_completed(future_to_idx),
                total=len(nodes),
                desc="提取概念",
            ):
                idx = future_to_idx[future]
                concepts = future.result()
                self.graph.nodes[idx]["concepts"] = concepts

    def _compute_embeddings(self, texts):
        """批量计算文本 embedding"""
        embeddings = []
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_emb = self.embed_model.get_text_embedding_batch(batch)
            embeddings.extend(batch_emb)
        return np.array(embeddings)

    def _add_edges(self, embeddings, nodes):
        """
        根据 embedding 相似度和共享概念建边
        相似度 > threshold 且 有共享概念 → 连边
        """
        sim_matrix = cosine_similarity(embeddings)
        num_nodes = len(nodes)

        for i in tqdm(range(num_nodes), desc="建边"):
            for j in range(i + 1, num_nodes):
                sim = sim_matrix[i][j]
                if sim > self.edge_threshold:
                    # 计算共享概念
                    concepts_i = set(self.graph.nodes[i].get("concepts", []))
                    concepts_j = set(self.graph.nodes[j].get("concepts", []))
                    shared = concepts_i & concepts_j

                    # 边权重 = 0.7*相似度 + 0.3*共享概念比例
                    max_shared = min(len(concepts_i), len(concepts_j))
                    shared_ratio = len(shared) / max_shared if max_shared > 0 else 0
                    weight = 0.7 * sim + 0.3 * shared_ratio

                    self.graph.add_edge(i, j, weight=weight, similarity=sim)


class GraphRAG:
    """
    Graph RAG: 构建知识图谱 + 图遍历检索
    """

    def __init__(self, pdf_path: str):
        """
        Args:
            pdf_path: PDF 文件路径
        """
        self.llm = get_llm()
        self.kg = KnowledgeGraph(edge_threshold=0.7)

        # 加载 + 分块
        documents = SimpleDirectoryReader(input_files=[pdf_path]).load_data()
        splitter = SentenceSplitter(chunk_size=800, chunk_overlap=100)
        self.nodes = splitter.get_nodes_from_documents(documents[:15])  # 取前15页

        # 建知识图谱
        self.kg.build_graph(self.nodes)

        # 建向量索引 (用于初检定位入口节点)
        vector_store = get_milvus_vector_store("graph_rag", overwrite=True)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        self.index = VectorStoreIndex(
            nodes=self.nodes,
            storage_context=storage_context,
            show_progress=True,
        )

    def traverse_graph(self, start_nodes: list, max_steps=5) -> str:
        """
        基于 Dijkstra 算法遍历知识图谱, 累积上下文
        Args:
            start_nodes: 入口节点列表 (向量检索找到的)
            max_steps: 最多遍历几步
        Returns:
            str: 累积的上下文
        """
        # 优先队列: (优先级, 节点ID)
        pq = []
        visited = set()
        accumulated_text = ""

        # 初始化: 入口节点入队
        for node in start_nodes:
            # 找到对应的图谱节点
            for nid in self.kg.graph.nodes:
                if self.kg.graph.nodes[nid]["content"][:100] == node.node.text[:100]:
                    heapq.heappush(pq, (0, nid))  # 优先级 0 = 最高
                    break

        step = 0
        while pq and step < max_steps:
            priority, nid = heapq.heappop(pq)
            if nid in visited:
                continue

            visited.add(nid)
            content = self.kg.graph.nodes[nid]["content"]
            accumulated_text += f"\n{content[:500]}"
            step += 1

            # 检查是否已有足够信息
            if len(accumulated_text) > 3000:
                break

            # 加入邻居节点 (权重越高, 优先级越高)
            for neighbor in self.kg.graph.neighbors(nid):
                if neighbor not in visited:
                    edge_weight = self.kg.graph[nid][neighbor]["weight"]
                    heapq.heappush(pq, (-edge_weight, neighbor))  # 负号 = 最大堆

        return accumulated_text

    def query(self, query: str) -> str:
        """
        Graph RAG 查询: 向量初检 → 图遍历 → 生成答案
        """
        print(f"\n查询: {query}")

        # 步骤1: 向量检索找入口节点
        retriever = self.index.as_retriever(similarity_top_k=2)
        start_nodes = retriever.retrieve(query)
        print(f"入口节点: {len(start_nodes)} 个")

        # 步骤2: 图遍历累积上下文
        context = self.traverse_graph(start_nodes)
        print(f"遍历了图谱, 累积上下文 {len(context)} 字符")

        # 步骤3: 生成答案
        answer = self.llm.complete(
            f"Based on this context, answer the query.\n\n"
            f"Context:\n{context[:4000]}\n\n"
            f"Query: {query}\n\nAnswer:"
        ).text.strip()
        return answer


def parse_args():
    parser = argparse.ArgumentParser(description="Graph RAG")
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
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_api_info()

    Settings.llm = get_llm()
    Settings.embed_model = get_embed_model()

    graph_rag = GraphRAG(args.path)
    answer = graph_rag.query(args.query)
    print(f"\n答案: {answer}")
