"""
==============================================================================
02 - Choose Chunk Size (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  chunk_size 太小 → 丢失上下文, 答案不完整
  chunk_size 太大 → 噪音多, 检索精度下降
  用 faithfulness (忠实度) + relevancy (相关性) 两个指标,
  对不同 chunk_size 做量化评估, 选出最优值.

API Key 需求: DeepSeek (LLM 评估 + 问题生成)
运行方式: python 02_choose_chunk_size.py --chunk_sizes 128 256 512 1000
==============================================================================
"""
import os
import sys
import time
import random
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import get_llm, get_embed_model, get_milvus_vector_store, print_api_info
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
)
from llama_index.core.node_parser import SentenceSplitter    # 分块器
from llama_index.core.evaluation import (
    FaithfulnessEvaluator,   # 忠实度评估: 答案是否基于原文 (不瞎编)
    RelevancyEvaluator,      # 相关性评估: 检索到的内容是否与问题相关
    DatasetGenerator,        # 数据集生成器: 自动从文档生成评估问题
)


def evaluate_chunk_size(
    chunk_size: int,
    eval_questions: list,
    documents: list,
    faithfulness_eval,
    relevancy_eval,
):
    """
    对指定 chunk_size 做完整评估: 建索引 → 逐问题查询 → 评估得分
    Args:
        chunk_size: 当前测试的分块大小
        eval_questions: 评估问题列表
        documents: 用于评估的文档
        faithfulness_eval: 忠实度评估器
        relevancy_eval: 相关性评估器
    Returns:
        tuple: (平均耗时, 平均忠实度, 平均相关性)
    """
    total_time = 0.0          # 累计查询时间
    total_faithfulness = 0.0  # 累计忠实度得分
    total_relevancy = 0.0     # 累计相关性得分
    num_questions = len(eval_questions)

    # ---------- 用指定 chunk_size 建索引 ----------
    collection = f"choose_chunk_{chunk_size}"         # 每个 chunk_size 用独立集合
    vector_store = get_milvus_vector_store(collection, overwrite=True)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_size // 5)
    index = VectorStoreIndex.from_documents(
        documents,
        transformations=[splitter],
        storage_context=storage_context,
        show_progress=False,
    )

    # ---------- 创建查询引擎 ----------
    # similarity_top_k=5: 每次查询检索 top-5 相关块
    query_engine = index.as_query_engine(similarity_top_k=5)

    # ---------- 逐问题评估 ----------
    for question in eval_questions:
        start_time = time.time()
        response = query_engine.query(question)       # RAG 查询
        elapsed = time.time() - start_time

        # 忠实度: 检查 LLM 答案是否忠于检索到的原文
        faith_result = faithfulness_eval.evaluate_response(response=response)
        # 相关性: 检查检索到的文本是否与问题相关
        relevancy_result = relevancy_eval.evaluate_response(
            query=question, response=response
        )

        total_time += elapsed
        total_faithfulness += 1.0 if faith_result.passing else 0.0  # 通过=1, 不通过=0
        total_relevancy += 1.0 if relevancy_result.passing else 0.0

    avg_time = total_time / num_questions
    avg_faithfulness = total_faithfulness / num_questions
    avg_relevancy = total_relevancy / num_questions
    return avg_time, avg_faithfulness, avg_relevancy


def parse_args():
    parser = argparse.ArgumentParser(description="评估不同 chunk_size 的 RAG 效果")
    parser.add_argument(
        "--data_dir", type=str, default="../data",
        help="文档目录"
    )
    parser.add_argument(
        "--num_eval_questions", type=int, default=10,
        help="评估问题数量 (建议 10-30)"
    )
    parser.add_argument(
        "--chunk_sizes", nargs="+", type=int, default=[128, 256, 512, 1000],
        help="要测试的 chunk_size 列表, 如: 128 256 512 1000"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # ---------- 全局模型配置 ----------
    # 评估用 GPT-4o 级别的模型更准确, 但 DeepSeek-chat 性价比更高
    Settings.llm = get_llm()
    Settings.embed_model = get_embed_model()

    print_api_info()
    print(f"\n待测试的 chunk_size: {args.chunk_sizes}")
    print(f"评估问题数: {args.num_eval_questions}")

    # ---------- 加载文档 ----------
    documents = SimpleDirectoryReader(args.data_dir).load_data()
    print(f"加载了 {len(documents)} 个文档")

    # ---------- 自动生成评估问题 ----------
    # DatasetGenerator 从文档内容自动生成测试问题, 无需人工编写
    eval_docs = documents[:20]  # 取前 20 页生成问题即可
    data_generator = DatasetGenerator.from_documents(eval_docs)
    all_questions = data_generator.generate_questions_from_nodes()  # 生成问题
    # 随机采样指定数量的问题
    eval_questions = random.sample(
        all_questions,
        min(args.num_eval_questions, len(all_questions))
    )
    print(f"生成了 {len(eval_questions)} 个评估问题")
    for i, q in enumerate(eval_questions, 1):
        print(f"  {i}. {q[:80]}...")

    # ---------- 创建评估器 ----------
    faithfulness_eval = FaithfulnessEvaluator(llm=get_llm())
    relevancy_eval = RelevancyEvaluator(llm=get_llm())

    # ---------- 逐个 chunk_size 评估 ----------
    print(f"\n{'='*60}")
    print("开始评估...")
    print(f"{'='*60}")
    results = []
    for cs in args.chunk_sizes:
        print(f"\n正在评估 chunk_size={cs} ...")
        avg_time, avg_faith, avg_rel = evaluate_chunk_size(
            cs, eval_questions, eval_docs,
            faithfulness_eval, relevancy_eval,
        )
        results.append((cs, avg_time, avg_faith, avg_rel))
        print(f"  → 平均耗时: {avg_time:.2f}s | "
              f"忠实度: {avg_faith:.2%} | "
              f"相关性: {avg_rel:.2%}")

    # ---------- 输出对比结果 ----------
    print(f"\n{'='*60}")
    print("评估结果汇总")
    print(f"{'='*60}")
    print(f"{'chunk_size':<12} {'耗时(s)':<10} {'忠实度':<10} {'相关性':<10}")
    print("-" * 42)
    for cs, t, f, r in results:
        print(f"{cs:<12} {t:<10.2f} {f:<10.2%} {r:<10.2%}")
    print("-" * 42)

    # 选出最优 chunk_size (忠实度 + 相关性 总分最高)
    best = max(results, key=lambda x: x[2] + x[3])
    print(f"\n推荐 chunk_size = {best[0]} (忠实度+相关性 总分最高)")
