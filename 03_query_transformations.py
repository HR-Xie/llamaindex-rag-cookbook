"""
==============================================================================
03 - Query Transformations (LlamaIndex + DeepSeek)
==============================================================================
核心思想:
  用户写的 query 往往太短/太模糊/太复杂.
  在检索之前用 LLM 对 query 做 3 种变换, 提升检索命中率:

  1. Rewrite (重写):    让 query 更具体、更详细
  2. Step-back (后退):  生成更通用的背景问题
  3. Sub-query Decomposition (分解): 拆成多个简单子问题

API Key 需求: DeepSeek (所有变换都需要 LLM)
运行方式: python 03_query_transformations.py --query "你的问题"
==============================================================================
"""
import os
import sys
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import get_llm, print_api_info


def rewrite_query(original_query: str, llm) -> str:
    """
    重写查询: 让 query 更具体、更详细, 提升检索精度
    例如: "气候变化影响" →
         "气候变化对全球生态系统、海平面、农业产量的具体影响有哪些"
    Args:
        original_query: 原始用户查询
        llm: LLM 实例
    Returns:
        str: 重写后的查询
    """
    # ---------- 构建重写提示 ----------
    prompt = f"""You are an AI assistant tasked with reformulating user queries to improve retrieval in a RAG system.
Given the original query, rewrite it to be more specific, detailed, and likely to retrieve relevant information.

Original query: {original_query}

Rewritten query:"""

    # ---------- 调用 LLM ----------
    response = llm.complete(prompt)  # DeepSeek 生成重写后的 query
    rewritten = response.text.strip()
    return rewritten


def generate_step_back_query(original_query: str, llm) -> str:
    """
    生成后退查询: 创建更通用/更宽泛的问题, 帮助检索背景信息
    例如: "特斯拉 Model 3 电池寿命" →
         "电动汽车锂离子电池技术"
    Args:
        original_query: 原始用户查询
        llm: LLM 实例
    Returns:
        str: 更通用的后退查询
    """
    # ---------- 构建后退提示 ----------
    prompt = f"""You are an AI assistant tasked with generating broader, more general queries to improve context retrieval in a RAG system.
Given the original query, generate a step-back query that is more general and can help retrieve relevant background information.

Original query: {original_query}

Step-back query:"""

    # ---------- 调用 LLM ----------
    response = llm.complete(prompt)
    step_back = response.text.strip()
    return step_back


def decompose_query(original_query: str, llm) -> list:
    """
    分解查询: 将复杂问题拆成 2-4 个简单子问题
    例如: "气候变化有什么影响？" →
         ① 对生物多样性的影响
         ② 对海洋的影响
         ③ 对农业的影响
         ④ 对人类健康的影响
    Args:
        original_query: 原始用户查询
        llm: LLM 实例
    Returns:
        list[str]: 子问题列表
    """
    # ---------- 构建分解提示 ----------
    prompt = f"""You are an AI assistant tasked with breaking down complex queries into simpler sub-queries for a RAG system.
Given the original query, decompose it into 2-4 simpler sub-queries that, when answered together, would provide a comprehensive response.

Original query: {original_query}

Example: What are the impacts of climate change on the environment?

Sub-queries:
1. What are the impacts of climate change on biodiversity?
2. How does climate change affect the oceans?
3. What are the effects of climate change on agriculture?
4. What are the impacts of climate change on human health?

Now decompose the given query into sub-queries:"""

    # ---------- 调用 LLM ----------
    response = llm.complete(prompt)
    raw_text = response.text

    # ---------- 解析子问题 ----------
    # 按行分割, 去掉编号和空行
    sub_queries = []
    for line in raw_text.split('\n'):
        line = line.strip()
        if not line:
            continue                                   # 跳过空行
        if line.startswith('Sub-queries'):
            continue                                   # 跳过标题行
        # 去掉前面的编号 (如 "1. ", "2. " 等)
        if line and line[0].isdigit():
            # 找到第一个字母的位置, 截取后面的内容
            for i, ch in enumerate(line):
                if ch.isalpha():
                    line = line[i:]
                    break
        if len(line) > 10:                             # 忽略太短的行
            sub_queries.append(line)
    return sub_queries


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Query Transformations with DeepSeek")
    parser.add_argument(
        "--query", type=str,
        default="What are the impacts of climate change on the environment?",
        help="要变换的原始查询"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_api_info()

    # ---------- 初始化 LLM ----------
    # temperature=0 确保每次输出一致
    llm = get_llm(temperature=0)

    original = args.query
    print(f"\n{'='*60}")
    print(f"原始查询: {original}")
    print(f"{'='*60}")

    # ---------- 变换1: 重写查询 ----------
    rewritten = rewrite_query(original, llm)
    print(f"\n[1] 重写查询 (Rewritten):")
    print(f"    {rewritten}")

    # ---------- 变换2: 后退查询 ----------
    step_back = generate_step_back_query(original, llm)
    print(f"\n[2] 后退查询 (Step-back):")
    print(f"    {step_back}")

    # ---------- 变换3: 分解子问题 ----------
    sub_queries = decompose_query(original, llm)
    print(f"\n[3] 子问题分解 (Sub-queries):")
    for i, sq in enumerate(sub_queries, 1):
        print(f"    {i}. {sq}")
