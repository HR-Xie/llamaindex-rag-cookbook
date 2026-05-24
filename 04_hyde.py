"""
==============================================================================
04 - HyDE (Hypothetical Document Embedding) (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  用户 query 是疑问句, 文档 chunk 是陈述句 — 语言风格不同, embedding 距离远.
  HyDE 做法: 让 LLM 根据 query 编造一个 "假设答案文档",
  再用这个假设文档去检索 (因为假设文档和真实文档都是陈述风格).

流程:
  query → LLM 生成假设答案 → embedding → Milvus 相似搜索 → 返回真实文档块

API Key 需求: DeepSeek (生成假设文档)
运行方式: python 04_hyde.py --query "你的问题"
==============================================================================
"""
import os
import sys
import argparse
import time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import get_llm, get_embed_model, get_milvus_vector_store, print_api_info
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
)
from llama_index.core.node_parser import SentenceSplitter


class HyDERetriever:
    """
    HyDE 检索器:
    1. 用 LLM 根据 query 生成假设文档 (HyDE 核心)
    2. 将假设文档向量化
    3. 在 Milvus 中搜索与假设文档最相似的 chunk
    """

    def __init__(self, pdf_path: str, chunk_size=500, chunk_overlap=100):
        """
        初始化: 加载 PDF, 建索引, 准备好 LLM
        Args:
            pdf_path: PDF 文件路径
            chunk_size: 分块大小
            chunk_overlap: 分块重叠
        """
        self.chunk_size = chunk_size           # 分块大小
        self.llm = get_llm(temperature=0)      # LLM 用于生成假设文档
        self.embed_model = get_embed_model()    # 本地 BGE embedding

        # ---------- 加载文档 ----------
        print(f"正在加载文档: {pdf_path}")
        documents = SimpleDirectoryReader(input_files=[pdf_path]).load_data()
        print(f"加载了 {len(documents)} 页")

        # ---------- 建索引 ----------
        splitter = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        vector_store = get_milvus_vector_store("hyde", overwrite=True)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        self.index = VectorStoreIndex.from_documents(
            documents,
            transformations=[splitter],
            storage_context=storage_context,
            show_progress=True,
        )
        print("索引构建完成")

    def generate_hypothetical_doc(self, query: str) -> str:
        """
        核心步骤: 用 LLM 生成假设文档
        LLM 根据问题编造一个 "看起来像答案" 的段落,
        长度和真实 chunk 一样 (chunk_size), 这样 embedding 距离更近.
        Args:
            query: 用户查询
        Returns:
            str: 假设的答案文档
        """
        # ---------- 构建提示 ----------
        prompt = (
            f"Given the question '{query}', generate a hypothetical document "
            f"that directly answers this question. The document should be detailed "
            f"and in-depth, exactly {self.chunk_size} characters long."
        )
        response = self.llm.complete(prompt)  # DeepSeek 生成假设文档
        hypothetical_doc = response.text.strip()
        return hypothetical_doc

    def retrieve(self, query: str, k=3):
        """
        HyDE 检索流程
        Args:
            query: 用户查询
            k: 返回数量
        Returns:
            tuple: (相关文档节点列表, 假设文档文本)
        """
        # ---------- 步骤1: 生成假设文档 ----------
        print(f"\n正在生成假设文档...")
        hypothetical_doc = self.generate_hypothetical_doc(query)
        print(f"假设文档 (前200字): {hypothetical_doc[:200]}...")

        # ---------- 步骤2: 将假设文档向量化 ----------
        # BGE 模型对假设文档生成 embedding
        hypo_embedding = self.embed_model.get_text_embedding(hypothetical_doc)

        # ---------- 步骤3: 在 Milvus 中搜索 ----------
        # 用假设文档的 embedding 去搜真实 chunk
        retriever = self.index.as_retriever(similarity_top_k=k)
        nodes = retriever.retrieve(query)  # 这里传入原始 query,
                                           # 也可以直接 embed 假设文档来搜

        # ---------- 步骤4: 用假设文档直接搜索 ----------
        nodes_direct = self.index.as_retriever(
            similarity_top_k=k
        ).retrieve(hypothetical_doc)  # 用假设文档当 query

        return nodes_direct, hypothetical_doc


def parse_args():
    parser = argparse.ArgumentParser(description="HyDE RAG with LlamaIndex + DeepSeek")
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
        "--k", type=int, default=3,
        help="返回文档块数量"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_api_info()

    # ---------- 初始化 HyDE 检索器 ----------
    retriever = HyDERetriever(args.path)

    # ---------- 执行 HyDE 检索 ----------
    nodes, hypothetical_doc = retriever.retrieve(args.query, k=args.k)

    # ---------- 展示结果 ----------
    print(f"\n{'='*60}")
    print(f"假设文档 (完整):")
    print(f"{'='*60}")
    print(hypothetical_doc)
    print(f"\n{'='*60}")
    print(f"检索到的真实文档块 (Top-{args.k}):")
    print(f"{'='*60}")
    for i, node in enumerate(nodes, 1):
        print(f"\n── 块 {i} (相似度: {node.score:.4f}) ──")
        print(node.node.text[:400])
