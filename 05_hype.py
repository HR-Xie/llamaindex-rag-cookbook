"""
==============================================================================
05 - HyPE (Hypothetical Prompt Embeddings) (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  HyDE 是给 query 编假答案去搜 → 每次查询都要调 LLM (查询慢)
  HyPE 反过来: 建库时为每个 chunk 生成几个 "假设问题",
  存的时候用问题的 embedding (而不是 chunk 原文的 embedding).
  查询时用户 question 和预存的问题天然匹配, 无需再调 LLM.

流程:
  建库: chunk → LLM 生成假设问题 → 问题 embedding + chunk → Milvus
  查询: query → embedding → 在"问题向量"中搜索 → 返回对应 chunk

API Key 需求: DeepSeek (建库时为每个 chunk 生成假设问题)
运行方式: python 05_hype.py --query "你的问题"
==============================================================================
"""
import os
import sys
import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import get_llm, get_embed_model, get_milvus_vector_store, print_api_info
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
    Document,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode


class HyPERetriever:
    """
    HyPE 检索器:
    1. 加载 PDF 并分块
    2. 对每个 chunk, 用 LLM 生成假设问题
    3. 用问题的 embedding (而非原文 embedding) 存入 Milvus
    4. 查询时直接匹配问题向量
    """

    def __init__(self, pdf_path: str, chunk_size=1000, chunk_overlap=200):
        """
        初始化: 加载文档, 分块, 生成假设问题, 建索引
        Args:
            pdf_path: PDF 文件路径
            chunk_size: 分块大小
            chunk_overlap: 分块重叠
        """
        self.llm = get_llm(temperature=0)              # LLM 生成假设问题
        self.embed_model = get_embed_model()           # 本地 BGE embedding
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # ---------- 加载并分块 ----------
        print(f"正在加载文档: {pdf_path}")
        documents = SimpleDirectoryReader(input_files=[pdf_path]).load_data()
        splitter = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self.nodes = splitter.get_nodes_from_documents(documents)
        print(f"文档已分为 {len(self.nodes)} 个块")

    def _generate_questions_for_chunk(self, node) -> list:
        """
        对单个文档块, 用 LLM 生成多个假设问题
        例如文档块内容是 "温室效应是..." →
          生成: "什么是温室效应?" "温室效应如何形成?" 等
        Args:
            node: 文档块节点
        Returns:
            list[str]: 假设问题列表
        """
        chunk_text = node.text
        prompt = (
            "Analyze the input text and generate essential questions that, when answered, "
            "capture the main points of the text. Each question should be one line, "
            "without numbering or prefixes.\n\n"
            f"Text:\n{chunk_text}\n\nQuestions:\n"
        )
        response = self.llm.complete(prompt)             # DeepSeek 生成问题
        questions = response.text.strip().replace("\n\n", "\n").split("\n")
        questions = [q.strip() for q in questions if q.strip()]  # 过滤空行
        return questions

    def _build_hype_index(self) -> VectorStoreIndex:
        """
        构建 HyPE 索引: 为每个 chunk 生成假设问题, 用问题 embedding 存储
        这样查询时用户的 question 和预存的问题 embedding 直接匹配.
        Returns:
            VectorStoreIndex: 已构建的索引
        """
        print(f"\n正在为 {len(self.nodes)} 个块生成假设问题...")
        print("这需要为每个块调用一次 LLM, 请耐心等待...")

        # ---------- 并行处理 ----------
        # 每个 chunk 调一次 LLM 生成问题, 用线程池加速
        hype_documents = []  # 存储所有 (问题, 原文) 对
        with ThreadPoolExecutor(max_workers=4) as executor:
            # 提交所有任务
            future_to_node = {
                executor.submit(self._generate_questions_for_chunk, node): (i, node)
                for i, node in enumerate(self.nodes)
            }
            # 收集结果
            for future in tqdm(
                as_completed(future_to_node),
                total=len(self.nodes),
                desc="生成假设问题",
            ):
                i, node = future_to_node[future]
                questions = future.result()              # 获取该块的问题列表

                # 每个问题创建一个假文档, 指向原 chunk 的文本
                for j, question in enumerate(questions):
                    hype_doc = Document(
                        text=question,                   # 文本是"问题" (非原文)
                        metadata={
                            "chunk_id": i,               # 记录原 chunk 的 ID
                            "question_id": j,
                            "original_text": node.text,  # 保留原文用于返回
                        },
                    )
                    hype_documents.append(hype_doc)

                if len(questions) > 0:
                    print(f"  块 {i}: 生成了 {len(questions)} 个问题")
                else:
                    print(f"  块 {i}: 未生成问题, 使用原文本")

        print(f"\n共生成 {len(hype_documents)} 个假设问题")

        # ---------- 存入 Milvus ----------
        vector_store = get_milvus_vector_store("hype", overwrite=True)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        index = VectorStoreIndex.from_documents(
            hype_documents,
            storage_context=storage_context,
            show_progress=True,
        )
        return index

    def retrieve(self, query: str, k=3):
        """
        查询: 用户问题直接和预存的问题向量匹配
        Args:
            query: 用户查询
            k: 返回数量
        Returns:
            list: 检索到的节点列表 (包含原 chunk 文本)
        """
        # 确保索引已构建
        if not hasattr(self, 'index'):
            self.index = self._build_hype_index()

        retriever = self.index.as_retriever(similarity_top_k=k)
        nodes = retriever.retrieve(query)

        # 展示结果时, 显示原 chunk 文本而非问题文本
        for node in nodes:
            if 'original_text' in node.metadata:
                node.node.text = node.metadata['original_text']

        return nodes


def parse_args():
    parser = argparse.ArgumentParser(description="HyPE RAG with LlamaIndex + DeepSeek")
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

    # ---------- 初始化 HyPE 检索器 (含建库) ----------
    start_time = time.time()
    hyperet = HyPERetriever(args.path)
    build_time = time.time() - start_time
    print(f"\nHyPE 索引构建总耗时: {build_time:.1f}s")

    # ---------- 查询 ----------
    nodes = hyperet.retrieve(args.query, k=args.k)

    print(f"\n{'='*60}")
    print(f"查询: {args.query}")
    print(f"检索到的相关文档块 (Top-{args.k}):")
    print(f"{'='*60}")
    for i, node in enumerate(nodes, 1):
        text = node.node.text if hasattr(node.node, 'text') else node.text
        print(f"\n── 块 {i} (相似度: {node.score:.4f}) ──")
        print(text[:400])
