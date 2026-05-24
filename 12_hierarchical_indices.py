"""
==============================================================================
12 - Hierarchical Indices (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  单一索引在大文档上的问题:
  - 检索精度下降 (文档太多, 向量空间中拥挤)
  - 无法利用文档的层级结构

  分层索引:
  1. 文档摘要层: 对文档逐页做摘要, 检索时先匹配摘要 (粗检索)
  2. 详细块层: 根据摘要匹配到的页码, 到该页的详细块中精检索

  "先看目录找到那一章, 再看里面的段落" — 类似图书馆的索引卡片

API Key 需求: DeepSeek (生成摘要)
运行方式: python 12_hierarchical_indices.py --query "你的问题"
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
    Document,
    Settings,
    StorageContext,
    SummaryIndex,                # 摘要索引
)
from llama_index.core.node_parser import SentenceSplitter


class HierarchicalRAG:
    """
    分层索引 RAG:
    1. 对每个 PDF 页生成摘要 → 摘要索引 (粗检索层)
    2. 对原始文档做详细分块 → 详细索引 (精检索层)
    3. 查询: 先搜摘要, 确定相关页 → 在那些页的详细块中精搜
    """

    def __init__(self, pdf_path: str):
        """
        Args:
            pdf_path: PDF 文件路径
        """
        self.llm = get_llm()
        self.embed_model = get_embed_model()
        self.pdf_path = pdf_path

        # 加载文档
        documents = SimpleDirectoryReader(input_files=[pdf_path]).load_data()
        print(f"加载了 {len(documents)} 页")

        self.documents = documents
        self.summary_index = None     # 摘要层索引
        self.detailed_index = None    # 详细层索引

    def build_hierarchical_indices(self):
        """
        构建双层索引
        """
        # ============================================================
        # 第一层: 摘要索引
        # 对每一页生成一句话摘要
        # ============================================================
        print(f"\n正在为 {len(self.documents)} 页生成摘要...")
        summary_docs = []
        for i, doc in enumerate(self.documents[:20]):  # 只取前20页做演示
            text = doc.text[:2000]                      # 每页取前2000字
            prompt = (
                f"Summarize the following text in one sentence. "
                f"Focus on the main topic:\n\n{text}\n\nSummary:"
            )
            response = self.llm.complete(prompt)
            summary = response.text.strip()
            summary_docs.append(
                Document(
                    text=summary,
                    metadata={
                        "page": i,                     # 标记来源页码
                        "is_summary": True,            # 标记为摘要
                    },
                )
            )
            if i < 3:
                print(f"  第{i}页摘要: {summary[:100]}...")

        # 摘要向量库
        summary_vs = get_milvus_vector_store("hierarchical_summary", overwrite=True)
        summary_sc = StorageContext.from_defaults(vector_store=summary_vs)
        self.summary_index = VectorStoreIndex.from_documents(
            summary_docs,
            storage_context=summary_sc,
            show_progress=True,
        )
        print(f"摘要索引构建完成 ({len(summary_docs)} 条摘要)")

        # ============================================================
        # 第二层: 详细索引
        # 对原始文档做细粒度分块, 保留页码元数据
        # ============================================================
        splitter = SentenceSplitter(chunk_size=500, chunk_overlap=50)
        detailed_nodes = splitter.get_nodes_from_documents(self.documents[:20])

        # 为每个详细块保留页码
        for node in detailed_nodes:
            node.metadata["is_detail"] = True

        detailed_vs = get_milvus_vector_store("hierarchical_detail", overwrite=True)
        detailed_sc = StorageContext.from_defaults(vector_store=detailed_vs)
        self.detailed_index = VectorStoreIndex(
            nodes=detailed_nodes,
            storage_context=detailed_sc,
            show_progress=True,
        )
        print(f"详细索引构建完成 ({len(detailed_nodes)} 个块)")

    def hierarchical_query(self, query: str, k_summaries=3, k_chunks=3):
        """
        分层查询:
        1. 在摘要层检索相关页
        2. 在相关页的详细块中精搜
        Args:
            query: 用户查询
            k_summaries: 摘要层返回数
            k_chunks: 每页返回的详细块数
        Returns:
            list: 最终检索到的详细块
        """
        if not self.summary_index or not self.detailed_index:
            self.build_hierarchical_indices()

        # ---------- 第1步: 摘要层粗检索 ----------
        print(f"\n[步骤1] 摘要层检索...")
        summary_retriever = self.summary_index.as_retriever(
            similarity_top_k=k_summaries
        )
        top_summaries = summary_retriever.retrieve(query)

        # 获取匹配到的页码
        matching_pages = set()
        for s in top_summaries:
            page = s.metadata.get("page")
            if page is not None:
                matching_pages.add(page)
            print(f"  匹配到第 {page} 页摘要: {s.node.text[:80]}...")

        print(f"\n[步骤2] 在第 {sorted(matching_pages)} 页中详细检索...")

        # ---------- 第2步: 详细层精检索 ----------
        # 只在匹配的页码范围内检索
        detail_retriever = self.detailed_index.as_retriever(
            similarity_top_k=k_chunks * 3
        )
        all_details = detail_retriever.retrieve(query)

        # 按页码过滤, 只保留匹配页的块 (Milvus 也支持原生过滤)
        filtered_details = [
            d for d in all_details
            if d.metadata.get("page") in matching_pages
        ][:k_chunks]

        return filtered_details


def parse_args():
    parser = argparse.ArgumentParser(description="Hierarchical Indices RAG")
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

    Settings.llm = get_llm()
    Settings.embed_model = get_embed_model()

    rag = HierarchicalRAG(args.path)
    results = rag.hierarchical_query(args.query)

    print(f"\n{'='*60}")
    print(f"分层检索结果 (共 {len(results)} 个详细块)")
    print(f"{'='*60}")
    for i, node in enumerate(results, 1):
        page = node.metadata.get("page", "?")
        print(f"\n── 块 {i} (第{page}页, 相似度: {node.score:.4f}) ──")
        print(node.node.text[:400])
