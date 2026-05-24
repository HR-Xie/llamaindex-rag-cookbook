"""
==============================================================================
06 - Semantic Chunking (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  普通分块按固定字符数切分, 可能在句子中间切断.
  语义分块根据 embedding 相似度的 "断点" 来切分:
  - 相邻两句的 embedding 相似度突然下降 → 这就是语义边界 → 在此处切分
  - 相似度平滑 → 说明是同一主题, 不切

  效果: 每个 chunk 内语义连贯, 不会出现 "一句话被切成两半"

API Key 需求: 无 (仅用本地 BGE embedding 做语义断点检测)
运行方式: python 06_semantic_chunking.py --query "你的问题"
==============================================================================
"""
import os
import sys
import time
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import get_embed_model, get_milvus_vector_store, print_api_info
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
    Document,
)
from llama_index.core.node_parser import SemanticSplitterNodeParser  # 语义分块器


class SemanticChunkingRAG:
    """
    语义分块 RAG:
    1. 加载 PDF 文本
    2. 用 SemanticSplitterNodeParser 做语义分块
    3. 建 Milvus 索引
    4. 检索
    """

    def __init__(
        self,
        pdf_path: str,
        breakpoint_percentile=95,    # 断点阈值 (百分位, 越高块越大)
        n_retrieved=2,                # 每次检索返回数量
    ):
        """
        Args:
            pdf_path: PDF 文件路径
            breakpoint_percentile: 断点百分位阈值
                95 = 只有相似度最低的 5% 处才切分 (块较大)
                90 = 相似度最低的 10% 处切分 (块较小)
            n_retrieved: 检索返回的块数
        """
        self.embed_model = get_embed_model()
        self.n_retrieved = n_retrieved

        # ---------- 步骤1: 加载 PDF ----------
        print(f"\n正在加载文档: {pdf_path}")
        documents = SimpleDirectoryReader(input_files=[pdf_path]).load_data()
        full_text = "\n\n".join([doc.text for doc in documents])  # 合并为全文
        print(f"加载了 {len(documents)} 页, 共 {len(full_text)} 字符")

        # ---------- 步骤2: 语义分块 ----------
        # SemanticSplitterNodeParser:
        #   ① 先把文本按句子拆分
        #   ② 计算每个句子的 embedding
        #   ③ 相邻句子相似度 < 阈值 → 这就是语义断点 → 切分
        print(f"\n正在进行语义分块...")
        start_time = time.time()
        self.semantic_splitter = SemanticSplitterNodeParser(
            embed_model=self.embed_model,            # 用于计算句子相似度
            breakpoint_percentile_threshold=breakpoint_percentile,  # 断点阈值
            buffer_size=1,                            # 滑动窗口大小
        )
        # 用合并后的全文创建节点
        nodes = self.semantic_splitter.get_nodes_from_documents(
            [Document(text=full_text)]
        )
        chunk_time = time.time() - start_time
        print(f"语义分块完成 ({chunk_time:.1f}s), 共 {len(nodes)} 个块")

        # 显示块大小分布
        chunk_sizes = [len(n.text) for n in nodes]
        print(f"块大小范围: {min(chunk_sizes)} ~ {max(chunk_sizes)} 字符")
        print(f"平均块大小: {sum(chunk_sizes)//len(chunk_sizes)} 字符")
        print(f"固定 1000 字符分块会得到约 {len(full_text)//1000} 个块")

        # ---------- 步骤3: 建 Milvus 索引 ----------
        vector_store = get_milvus_vector_store("semantic_chunking", overwrite=True)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        self.index = VectorStoreIndex(
            nodes=nodes,                              # 用语义分块后的节点
            storage_context=storage_context,
            show_progress=True,
        )
        print("索引构建完成")

    def query(self, query: str):
        """
        查询并展示检索结果
        Args:
            query: 用户查询
        """
        retriever = self.index.as_retriever(
            similarity_top_k=self.n_retrieved
        )
        nodes = retriever.retrieve(query)

        print(f"\n{'='*60}")
        print(f"查询: {query}")
        print(f"检索到 {len(nodes)} 个相关块:")
        print(f"{'='*60}")
        for i, node in enumerate(nodes, 1):
            print(f"\n── 语义块 {i} (相似度: {node.score:.4f}) ──")
            print(node.node.text[:500])
            print(f"  (块大小: {len(node.node.text)} 字符)")
        return nodes


def parse_args():
    parser = argparse.ArgumentParser(description="Semantic Chunking RAG")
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
        "--breakpoint_percentile", type=float, default=95,
        help="语义断点阈值 (0-100, 越高块越大)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_api_info()

    # 全局配置
    Settings.embed_model = get_embed_model()

    # 初始化语义分块 RAG
    rag = SemanticChunkingRAG(
        args.path,
        breakpoint_percentile=args.breakpoint_percentile,
    )

    # 查询
    rag.query(args.query)
