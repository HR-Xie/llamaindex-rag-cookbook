"""
==============================================================================
19 - Explainable Retrieval (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  普通 RAG 只告诉你 "检索到了什么", 不告诉你 "为什么检索到这些".
  可解释检索: 对每个检索结果, LLM 生成一段解释:
  - 为什么这个文档与查询相关?
  - 它如何帮助回答问题?

  这对调试 RAG 系统、建立用户信任都非常重要.

API Key 需求: DeepSeek (生成解释)
运行方式: python 19_explainable_retrieval.py --query "你的问题"
==============================================================================
"""
import os
import sys
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import get_llm, get_embed_model, get_milvus_vector_store, print_api_info
from llama_index.core import (
    VectorStoreIndex,
    Document,
    Settings,
    StorageContext,
)


class ExplainableRetrievalRAG:
    """
    可解释检索 RAG:
    1. 检索 Top-K 文档
    2. 对每个结果, LLM 生成 "为什么相关" 的解释
    3. 展示: 检索内容 + 相关度解释
    """

    def __init__(self, texts: list):
        """
        Args:
            texts: 知识库文本列表
        """
        self.llm = get_llm(temperature=0)
        self.embed_model = get_embed_model()

        # ---------- 构建知识库 ----------
        documents = [Document(text=t) for t in texts]

        vector_store = get_milvus_vector_store("explainable", overwrite=True)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        self.index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            show_progress=True,
        )
        print(f"知识库: {len(texts)} 个文档")

    def retrieve_and_explain(self, query: str, top_k=3) -> list:
        """
        检索并解释每个结果
        Args:
            query: 用户查询
            top_k: 返回数量
        Returns:
            list[dict]: [{"content": ..., "explanation": ...}, ...]
        """
        # ---------- 步骤1: 普通检索 ----------
        retriever = self.index.as_retriever(similarity_top_k=top_k)
        nodes = retriever.retrieve(query)

        # ---------- 步骤2: 对每个结果生成解释 ----------
        # LLM 分析检索到的文档与 query 的关系
        explained_results = []
        for node in nodes:
            content = node.node.text
            prompt = (
                f"Analyze the relationship between the following query and the retrieved context.\n"
                f"Explain why this context is relevant to the query and how it helps answer it.\n\n"
                f"Query: {query}\n\n"
                f"Context: {content[:500]}\n\n"
                f"Explanation:"
            )
            explanation = self.llm.complete(prompt).text.strip()
            explained_results.append({
                "content": content,
                "explanation": explanation,
                "score": node.score,
            })

        return explained_results


def parse_args():
    parser = argparse.ArgumentParser(description="Explainable Retrieval RAG")
    parser.add_argument(
        "--query", type=str,
        default="Why is the sky blue?",
        help="查询语句"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_api_info()

    Settings.llm = get_llm()
    Settings.embed_model = get_embed_model()

    # 构建示范知识库
    texts = [
        "The sky appears blue because of Rayleigh scattering. "
        "When sunlight enters the atmosphere, shorter blue wavelengths "
        "are scattered more than longer red wavelengths, making the sky look blue.",

        "Photosynthesis is the process by which plants convert sunlight, "
        "water, and carbon dioxide into glucose and oxygen. "
        "Chlorophyll in plant cells captures light energy to drive this reaction.",

        "Global warming is caused by increased concentrations of greenhouse gases "
        "like CO2 and methane in Earth's atmosphere. These gases trap heat "
        "from the sun, causing average global temperatures to rise over time.",

        "The Earth's atmosphere is composed of 78% nitrogen, 21% oxygen, "
        "and trace amounts of other gases. This mixture of gases is essential "
        "for life and also affects how light travels through the atmosphere.",
    ]

    rag = ExplainableRetrievalRAG(texts)
    results = rag.retrieve_and_explain(args.query)

    print(f"\n{'='*60}")
    print(f"查询: {args.query}")
    print(f"{'='*60}")
    for i, result in enumerate(results, 1):
        print(f"\n{'─'*60}")
        print(f"结果 {i} (相似度: {result['score']:.4f})")
        print(f"{'─'*60}")
        print(f"内容: {result['content'][:300]}...")
        print(f"\n解释: {result['explanation']}")
