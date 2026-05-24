"""
==============================================================================
16 - Self-RAG (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  普通 RAG 不管检索质量如何都硬着头皮回答.
  Self-RAG 让 LLM 在每个步骤进行 "自我反思":

  步骤1: 判断是否需要检索 (有些常识问题不需要)
  步骤2: 检索文档
  步骤3: 评估检索到的文档是否相关
  步骤4: 生成答案
  步骤5: 检查答案是否有检索结果支撑
  步骤6: 评估答案的实用性

  最后选择支撑度最高 + 实用性最强的答案.

API Key 需求: DeepSeek (全部6个步骤)
运行方式: python 16_self_rag.py --query "你的问题"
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
    Settings,
    StorageContext,
)
from llama_index.core.node_parser import SentenceSplitter


class SelfRAG:
    """
    自我反思 RAG:
    每一步都让 LLM 反思 — 要检索吗? 检索结果相关吗? 答案可信吗?
    """

    def __init__(self, pdf_path: str, top_k=3):
        """
        Args:
            pdf_path: PDF 文件路径
            top_k: 检索数量
        """
        self.llm = get_llm(temperature=0)
        self.embed_model = get_embed_model()
        self.top_k = top_k

        # 加载 + 建索引
        documents = SimpleDirectoryReader(input_files=[pdf_path]).load_data()
        splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)
        vector_store = get_milvus_vector_store("self_rag", overwrite=True)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        self.index = VectorStoreIndex.from_documents(
            documents,
            transformations=[splitter],
            storage_context=storage_context,
            show_progress=True,
        )

    def should_retrieve(self, query: str) -> bool:
        """
        步骤1: LLM 判断是否需要检索
        常识问题 ("1+1=?") 不需要检索,
        专业问题 ("温室效应的原因") 需要检索.
        """
        prompt = (
            f"Given the query '{query}', determine if retrieval is necessary. "
            f"Output only 'Yes' or 'No'."
        )
        response = self.llm.complete(prompt).text.strip().lower()
        return response == "yes"

    def is_relevant(self, query: str, context: str) -> bool:
        """
        步骤3: LLM 判断检索到的文档是否与问题相关
        """
        prompt = (
            f"Given the query '{query}' and the context '{context[:500]}', "
            f"determine if the context is relevant. Output only 'Relevant' or 'Irrelevant'."
        )
        response = self.llm.complete(prompt).text.strip().lower()
        return response == "relevant"

    def assess_support(self, response: str, context: str) -> str:
        """
        步骤5: 检查答案是否被检索结果支撑
        Returns: "Fully supported" | "Partially supported" | "No support"
        """
        prompt = (
            f"Given the response '{response[:500]}' and context '{context[:500]}', "
            f"determine if the response is supported by the context. "
            f"Output 'Fully supported', 'Partially supported', or 'No support'."
        )
        return self.llm.complete(prompt).text.strip()

    def assess_utility(self, query: str, response: str) -> int:
        """
        步骤6: 评估答案实用性 (1-5分)
        """
        prompt = (
            f"Given the query '{query}' and response '{response[:500]}', "
            f"rate the utility from 1 (useless) to 5 (perfect). Output only the number."
        )
        try:
            return int(self.llm.complete(prompt).text.strip())
        except ValueError:
            return 3  # 解析失败默认 3 分

    def run(self, query: str):
        """
        执行 Self-RAG 完整流程
        Args:
            query: 用户查询
        Returns:
            str: 最佳答案
        """
        print(f"\n{'='*60}")
        print(f"Self-RAG 查询: {query}")
        print(f"{'='*60}")

        # ---------- 步骤1: 判断是否需要检索 ----------
        print("[步骤1] 判断是否需要检索...")
        need_retrieval = self.should_retrieve(query)
        print(f"  → {'需要检索' if need_retrieval else '不需要检索'}")

        if not need_retrieval:
            # 无需检索, 直接回答
            answer = self.llm.complete(
                f"Answer this question directly: {query}\nAnswer:"
            ).text.strip()
            print(f"\n答案: {answer}")
            return answer

        # ---------- 步骤2: 检索文档 ----------
        print("\n[步骤2] 检索相关文档...")
        retriever = self.index.as_retriever(similarity_top_k=self.top_k)
        nodes = retriever.retrieve(query)
        contexts = [n.node.text for n in nodes]
        print(f"  检索到 {len(contexts)} 个文档")

        # ---------- 步骤3: 过滤不相关文档 ----------
        print("\n[步骤3] 评估文档相关性...")
        relevant_contexts = []
        for i, ctx in enumerate(contexts):
            relevant = self.is_relevant(query, ctx)
            print(f"  文档{i+1}: {'相关' if relevant else '不相关'}")
            if relevant:
                relevant_contexts.append(ctx)

        if not relevant_contexts:
            print("  所有文档都不相关, 直接回答...")
            answer = self.llm.complete(
                f"Answer without context: {query}\nAnswer:"
            ).text.strip()
            return answer

        print(f"  → {len(relevant_contexts)} 个相关文档")

        # ---------- 步骤4-6: 对每个上下文生成答案 + 评估 ----------
        print("\n[步骤4-6] 生成答案 + 评估支撑度 + 实用性...")
        candidates = []
        for i, ctx in enumerate(relevant_contexts[:3]):  # 最多处理 3 个
            # 生成答案
            answer = self.llm.complete(
                f"Given the context: {ctx[:1000]}\n\n"
                f"Question: {query}\n\nAnswer:"
            ).text.strip()

            # 评估支撑度
            support = self.assess_support(answer, ctx)
            # 评估实用性
            utility = self.assess_utility(query, answer)

            print(f"  上下文{i+1}: 支撑度={support}, 实用性={utility}")
            candidates.append((answer, support, utility))

        # 选择最佳答案:
        # 优先选 "Fully supported", 其次看实用性
        best = max(candidates, key=lambda x: (
            x[1] == "Fully supported",  # True > False
            x[2],                        # 实用性分数
        ))
        print(f"\n  选择最佳答案: 支撑度={best[1]}, 实用性={best[2]}")
        return best[0]


def parse_args():
    parser = argparse.ArgumentParser(description="Self-RAG")
    parser.add_argument(
        "--path", type=str,
        default="../data/Understanding_Climate_Change.pdf",
        help="PDF 文件路径"
    )
    parser.add_argument(
        "--query", type=str,
        default="What is the impact of climate change on the environment?",
        help="查询语句"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_api_info()

    Settings.llm = get_llm()
    Settings.embed_model = get_embed_model()

    rag = SelfRAG(args.path)
    answer = rag.run(args.query)
    print(f"\n{'='*60}")
    print(f"最终答案:")
    print(f"{'='*60}")
    print(answer)
