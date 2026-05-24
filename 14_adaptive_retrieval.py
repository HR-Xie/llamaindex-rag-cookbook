"""
==============================================================================
14 - Adaptive Retrieval (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  不同的查询需要不同的检索策略:
  - 事实类 (Factual):   需要精确匹配 → 查询增强 + 重排序
  - 分析类 (Analytical): 需要多角度 → 拆分子问题 + 多样性选择
  - 观点类 (Opinion):    需要不同视角 → 多视角搜索
  - 上下文类 (Contextual):需要理解背景 → 上下文感知检索

  自适应检索: 先用 LLM 对 query 分类, 再根据类别选择最合适的策略.

API Key 需求: DeepSeek (分类 + 所有检索策略)
运行方式: python 14_adaptive_retrieval.py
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
from llama_index.core.node_parser import SentenceSplitter


class AdaptiveRetrievalRAG:
    """
    自适应检索 RAG:
    1. LLM 分类查询类型
    2. 根据类型选择检索策略
    3. 执行该策略并返回结果
    """

    def __init__(self, texts: list = None):
        """
        Args:
            texts: 文本列表 (用于构建小型知识库)
        """
        self.llm = get_llm(temperature=0)
        self.embed_model = get_embed_model()

        # 构建演示知识库
        if texts is None:
            texts = [
                "The Earth is the third planet from the Sun. "
                "It is about 150 million kilometers away from the Sun. "
                "This distance is known as 1 astronomical unit (AU).",

                "The Earth's distance from the Sun affects its climate significantly. "
                "The amount of solar radiation received decreases with distance, "
                "and Earth's orbit is in the habitable zone where liquid water exists.",

                "Scientists have proposed various theories about the origin of life on Earth. "
                "Some believe life began in deep-sea hydrothermal vents, "
                "while others point to the primordial soup theory involving lightning strikes.",

                "The Earth's position in the Solar System makes it uniquely habitable. "
                "Its magnetic field protects from solar wind, its atmosphere traps heat, "
                "and its distance from the Sun maintains temperatures suitable for life.",
            ]

        # 分块 + 建索引
        nodes = []
        for i, text in enumerate(texts):
            nodes.append(Document(text=text, metadata={"doc_id": i, "page": 0}))

        splitter = SentenceSplitter(chunk_size=500, chunk_overlap=50)
        nodes = splitter.get_nodes_from_documents(nodes)

        vector_store = get_milvus_vector_store("adaptive_retrieval", overwrite=True)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        self.index = VectorStoreIndex(
            nodes=nodes,
            storage_context=storage_context,
            show_progress=True,
        )
        print(f"知识库: {len(nodes)} 个节点")

    def classify_query(self, query: str) -> str:
        """
        用 LLM 对查询分类
        Args:
            query: 用户查询
        Returns:
            str: "Factual" | "Analytical" | "Opinion" | "Contextual"
        """
        prompt = (
            f"Classify the following query into one of these categories: "
            f"Factual, Analytical, Opinion, or Contextual.\n"
            f"Query: {query}\nCategory:"
        )
        response = self.llm.complete(prompt)
        category = response.text.strip()
        print(f"查询分类: {category}")
        return category

    def retrieve_factual(self, query: str, k=3) -> list:
        """
        事实类检索策略: 查询增强 + 重排序
        事实类需要精确匹配, 所以先增强查询再检索
        """
        print("→ 使用 事实类检索策略")
        # 增强查询: 让 query 更具体
        enhance_prompt = (
            f"Enhance this factual query for better information retrieval: {query}"
        )
        enhanced = self.llm.complete(enhance_prompt).text.strip()
        print(f"  增强查询: {enhanced[:100]}...")

        retriever = self.index.as_retriever(similarity_top_k=k)
        return retriever.retrieve(enhanced)

    def retrieve_analytical(self, query: str, k=3) -> list:
        """
        分析类检索策略: 拆分子问题 + 多角度检索
        分析类需要全面信息, 所以先拆成子问题分别检索
        """
        print("→ 使用 分析类检索策略")
        # 生成子问题
        sub_prompt = (
            f"Generate {k} sub-questions for: {query}"
        )
        response = self.llm.complete(sub_prompt)
        sub_queries = [q.strip() for q in response.text.strip().split("\n") if q.strip()]
        print(f"  子问题: {sub_queries}")

        # 对每个子问题检索
        all_nodes = []
        for sq in sub_queries[:k]:
            retriever = self.index.as_retriever(similarity_top_k=2)
            all_nodes.extend(retriever.retrieve(sq))

        # 去重
        seen = set()
        unique = []
        for n in all_nodes:
            if n.node.text not in seen:
                seen.add(n.node.text)
                unique.append(n)
        return unique[:k]

    def retrieve_opinion(self, query: str, k=3) -> list:
        """
        观点类检索策略: 多视角搜索
        观点类需要不同立场, 所以从多个角度分别检索
        """
        print("→ 使用 观点类检索策略")
        # 生成不同视角
        view_prompt = (
            f"Identify {k} distinct viewpoints on the topic: {query}"
        )
        response = self.llm.complete(view_prompt)
        viewpoints = [v.strip() for v in response.text.strip().split("\n") if v.strip()]
        print(f"  视角: {viewpoints}")

        all_nodes = []
        for vp in viewpoints[:k]:
            retriever = self.index.as_retriever(similarity_top_k=2)
            all_nodes.extend(retriever.retrieve(f"{query} {vp}"))

        seen = set()
        unique = []
        for n in all_nodes:
            if n.node.text not in seen:
                seen.add(n.node.text)
                unique.append(n)
        return unique[:k]

    def retrieve_contextual(self, query: str, k=3, context="") -> list:
        """
        上下文类检索策略: 加入背景信息再检索
        上下文类需要理解用户场景
        """
        print("→ 使用 上下文类检索策略")
        context = context or "General scientific knowledge"
        ctx_prompt = (
            f"Given the context: {context}\n"
            f"Reformulate this query to best address the user's needs: {query}"
        )
        contextualized = self.llm.complete(ctx_prompt).text.strip()
        print(f"  上下文查询: {contextualized[:100]}...")

        retriever = self.index.as_retriever(similarity_top_k=k)
        return retriever.retrieve(contextualized)

    def retrieve(self, query: str, context="") -> list:
        """
        自适应检索: 分类 → 选择策略 → 执行
        Args:
            query: 用户查询
            context: 用户上下文 (可选)
        Returns:
            list: 检索到的节点
        """
        category = self.classify_query(query)

        strategy_map = {
            "Factual": lambda: self.retrieve_factual(query),
            "Analytical": lambda: self.retrieve_analytical(query),
            "Opinion": lambda: self.retrieve_opinion(query),
            "Contextual": lambda: self.retrieve_contextual(query, context=context),
        }

        # 执行对应策略
        strategy = strategy_map.get(category, lambda: self.retrieve_factual(query))
        return strategy()

    def answer(self, query: str, context="") -> str:
        """
        完整问答流程: 自适应检索 + LLM 生成答案
        """
        nodes = self.retrieve(query, context)
        context_text = "\n".join([n.node.text for n in nodes])

        answer_prompt = (
            f"Use the following context to answer the question. "
            f"If you don't know, say so.\n\n"
            f"Context:\n{context_text}\n\n"
            f"Question: {query}\n\nAnswer:"
        )
        response = self.llm.complete(answer_prompt)
        return response.text.strip()


def parse_args():
    parser = argparse.ArgumentParser(description="Adaptive RAG")
    parser.add_argument(
        "--query", type=str,
        default="How does the Earth's distance from the Sun affect its climate?",
        help="查询语句"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_api_info()

    Settings.llm = get_llm()
    Settings.embed_model = get_embed_model()

    rag = AdaptiveRetrievalRAG()
    answer = rag.answer(args.query)
    print(f"\n{'='*60}")
    print(f"最终答案:")
    print(f"{'='*60}")
    print(answer)
