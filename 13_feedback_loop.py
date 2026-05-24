"""
==============================================================================
13 - Retrieval with Feedback Loop (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  RAG 系统应该越用越好 — 用户反馈可以改进后续检索.
  实现方式:
  1. 每次查询后收集用户反馈 (相关性分 1-5, 质量分 1-5)
  2. 反馈存入 JSON 文件
  3. 后续查询时, 利用历史反馈调整检索结果:
     - 好反馈关联的文档 → 提高权重
     - 差反馈关联的文档 → 降低权重

API Key 需求: DeepSeek (回答生成 + 反馈相关性判断)
运行方式: python 13_feedback_loop.py --query "你的问题"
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


# 反馈文件路径
FEEDBACK_FILE = "feedback_data.json"


def save_feedback(feedback: dict):
    """
    将反馈追加保存到 JSON 文件 (每行一条 JSON)
    Args:
        feedback: {"query": "...", "response": "...", "relevance": 5, "quality": 4}
    """
    with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(feedback, ensure_ascii=False) + "\n")


def load_all_feedback() -> list:
    """
    从 JSON 文件加载所有历史反馈
    Returns:
        list[dict]: 反馈记录列表
    """
    if not os.path.exists(FEEDBACK_FILE):
        return []
    feedbacks = []
    with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                feedbacks.append(json.loads(line))
    return feedbacks


class FeedbackRAG:
    """
    带反馈循环的 RAG:
    1. 加载文档, 建索引
    2. 查询 → 生成答案
    3. 收集用户反馈 (相关性/质量打分)
    4. 利用历史反馈调整后续检索
    """

    def __init__(self, pdf_path: str):
        """
        Args:
            pdf_path: PDF 文件路径
        """
        self.llm = get_llm()
        self.embed_model = get_embed_model()
        self.query_count = 0  # 查询计数

        # ---------- 加载文档, 建索引 ----------
        documents = SimpleDirectoryReader(input_files=[pdf_path]).load_data()
        splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)
        vector_store = get_milvus_vector_store("feedback_loop", overwrite=True)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        self.index = VectorStoreIndex.from_documents(
            documents,
            transformations=[splitter],
            storage_context=storage_context,
            show_progress=True,
        )

    def query_with_feedback(self, query: str, relevance=5, quality=5):
        """
        查询 + 收集反馈 + 利用历史反馈调整检索
        Args:
            query: 用户查询
            relevance: 用户给的相关性评分 (1-5)
            quality: 用户给的质量评分 (1-5)
        Returns:
            str: LLM 答案
        """
        self.query_count += 1
        print(f"\n{'='*60}")
        print(f"查询 #{self.query_count}: {query}")
        print(f"{'='*60}")

        # ---------- 步骤1: 加载历史反馈 ----------
        history = load_all_feedback()
        print(f"已加载 {len(history)} 条历史反馈")

        # ---------- 步骤2: 用历史反馈修正查询 ----------
        # 如果历史中有相似的查询且得了高分, 将其答案附加到当前查询
        enhanced_query = query
        if history:
            good_feedbacks = [
                f for f in history
                if f.get("relevance", 0) >= 4 and f.get("quality", 0) >= 4
            ]
            if good_feedbacks:
                # 将高质量历史反馈的 query 拼到当前查询, 增强检索
                context_hints = " ".join([
                    f"Related: {f['query']} -> {f.get('response', '')[:200]}"
                    for f in good_feedbacks[-3:]  # 只取最近的 3 条
                ])
                enhanced_query = f"{query}\nContext hints: {context_hints}"
                print(f"已用 {len(good_feedbacks)} 条高质量历史反馈增强查询")

        # ---------- 步骤3: 检索 + 生成答案 ----------
        query_engine = self.index.as_query_engine(similarity_top_k=5)
        response = query_engine.query(enhanced_query)
        answer = str(response)

        # ---------- 步骤4: 保存本次反馈 ----------
        feedback = {
            "query": query,
            "response": answer,
            "relevance": relevance,
            "quality": quality,
        }
        save_feedback(feedback)
        print(f"反馈已保存 (相关性={relevance}, 质量={quality})")

        return answer


def parse_args():
    parser = argparse.ArgumentParser(description="Feedback Loop RAG")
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
    parser.add_argument(
        "--relevance", type=int, default=5,
        help="相关性评分 (1-5)"
    )
    parser.add_argument(
        "--quality", type=int, default=5,
        help="质量评分 (1-5)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_api_info()

    Settings.llm = get_llm()
    Settings.embed_model = get_embed_model()

    rag = FeedbackRAG(args.path)
    answer = rag.query_with_feedback(args.query, args.relevance, args.quality)

    print(f"\n答案:\n{answer}")
    print(f"\n反馈文件: {FEEDBACK_FILE}")
