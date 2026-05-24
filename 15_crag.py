"""
==============================================================================
15 - CRAG (Corrective RAG) (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  普通 RAG 盲目信任检索结果 — 即使检索到不相关内容也会用来生成答案.
  CRAG 对每个检索到的文档做 "置信度评估":
  - 得分 > 上界 (如 0.7): 信任检索结果, 直接使用
  - 得分 < 下界 (如 0.3): 不信任, 转而去 Web 搜索
  - 得分在两者之间: 结合检索结果 + Web 搜索结果

API Key 需求: DeepSeek (评估 + 生成 + Web搜索改写)
运行方式: python 15_crag.py --query "你的问题"
==============================================================================
"""
import os
import sys
import json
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


class CRAG:
    """
    纠正式 RAG (Corrective RAG):
    1. 检索文档
    2. LLM 评估每个文档的置信度
    3. 根据得分决定: 用检索结果 / Web搜索 / 两者结合
    4. 生成最终答案
    """

    def __init__(
        self,
        pdf_path: str,
        lower_threshold=0.3,    # 下界: 低于此值 = 检索结果不可用
        upper_threshold=0.7,    # 上界: 高于此值 = 检索结果可信
    ):
        """
        Args:
            pdf_path: PDF 文件路径
            lower_threshold: 置信度下界
            upper_threshold: 置信度上界
        """
        self.llm = get_llm()
        self.embed_model = get_embed_model()
        self.lower_threshold = lower_threshold
        self.upper_threshold = upper_threshold

        # ---------- 加载文档, 建索引 ----------
        documents = SimpleDirectoryReader(input_files=[pdf_path]).load_data()
        splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)
        vector_store = get_milvus_vector_store("crag", overwrite=True)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        self.index = VectorStoreIndex.from_documents(
            documents,
            transformations=[splitter],
            storage_context=storage_context,
            show_progress=True,
        )

    def evaluate_document(self, query: str, doc_text: str) -> float:
        """
        用 LLM 评估文档与查询的相关性 (0-1 分数)
        Args:
            query: 用户查询
            doc_text: 文档文本
        Returns:
            float: 0-1 之间的相关性分数
        """
        prompt = (
            f"On a scale from 0 to 1, how relevant is the following document to the query?\n"
            f"Query: {query}\n"
            f"Document: {doc_text[:1000]}\n"  # 只取前1000字评估
            f"Relevance score (0-1):"
        )
        response = self.llm.complete(prompt)
        try:
            score = float(response.text.strip())
            return min(max(score, 0.0), 1.0)   # 限制在 0-1 范围
        except ValueError:
            return 0.5  # 解析失败给默认分

    def web_search_simulation(self, query: str) -> str:
        """
        模拟 Web 搜索 (用 LLM 生成 "搜索结果" 代替真实搜索)
        真实场景中应替换为 DuckDuckGo / SerpAPI 等.
        Args:
            query: 搜索查询
        Returns:
            str: 模拟的搜索结果
        """
        # 改写查询使其更适合 Web 搜索
        rewrite_prompt = (
            f"Rewrite this query for a web search: {query}\nRewritten query:"
        )
        rewritten = self.llm.complete(rewrite_prompt).text.strip()

        # 模拟搜索: 让 LLM 生成相关知识
        search_prompt = (
            f"Provide factual information about: {rewritten}\n\n"
            f"Key information (in bullet points):"
        )
        response = self.llm.complete(search_prompt)
        return response.text.strip()

    def run(self, query: str):
        """
        执行 CRAG 流程
        Args:
            query: 用户查询
        Returns:
            str: 最终答案
        """
        print(f"\n{'='*60}")
        print(f"CRAG 查询: {query}")
        print(f"{'='*60}")

        # ---------- 步骤1: 检索文档 ----------
        retriever = self.index.as_retriever(similarity_top_k=3)
        nodes = retriever.retrieve(query)
        docs = [n.node.text for n in nodes]
        print(f"\n检索到 {len(docs)} 个文档")

        # ---------- 步骤2: 评估每个文档的置信度 ----------
        scores = [self.evaluate_document(query, doc) for doc in docs]
        print(f"置信度得分: {[f'{s:.2f}' for s in scores]}")

        # ---------- 步骤3: 根据最高分决定行动 ----------
        max_score = max(scores) if scores else 0
        final_knowledge = ""
        action = ""

        if max_score > self.upper_threshold:
            # 高分 → 信任检索结果
            action = "CORRECT — 使用检索结果"
            best_idx = scores.index(max_score)
            final_knowledge = docs[best_idx]
        elif max_score < self.lower_threshold:
            # 低分 → 不信任, 转 Web 搜索
            action = "INCORRECT — 转 Web 搜索"
            final_knowledge = self.web_search_simulation(query)
        else:
            # 中间 → 结合两者
            action = "AMBIGUOUS — 结合检索 + Web"
            best_idx = scores.index(max_score)
            web_result = self.web_search_simulation(query)
            final_knowledge = f"[检索结果]\n{docs[best_idx]}\n\n[Web搜索结果]\n{web_result}"

        print(f"\n动作: {action}")

        # ---------- 步骤4: 生成最终答案 ----------
        answer_prompt = (
            f"Based on the following knowledge, answer the query.\n\n"
            f"Query: {query}\n\n"
            f"Knowledge:\n{final_knowledge[:3000]}\n\n"
            f"Answer:"
        )
        answer = self.llm.complete(answer_prompt).text.strip()
        return answer


def parse_args():
    parser = argparse.ArgumentParser(description="CRAG RAG")
    parser.add_argument(
        "--path", type=str,
        default="../data/Understanding_Climate_Change.pdf",
        help="PDF 文件路径"
    )
    parser.add_argument(
        "--query", type=str,
        default="What are the main causes of climate change?",
        help="查询语句"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_api_info()

    Settings.llm = get_llm()
    Settings.embed_model = get_embed_model()

    crag = CRAG(args.path)
    answer = crag.run(args.query)

    print(f"\n{'='*60}")
    print("最终答案:")
    print(f"{'='*60}")
    print(answer)
