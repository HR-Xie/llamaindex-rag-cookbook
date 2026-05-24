"""
==============================================================================
09 - Document Augmentation (LlamaIndex + Milvus + DeepSeek)
==============================================================================
核心思想:
  原始文档可能太少或覆盖不全.
  文档增强: 用 LLM 对文档生成大量 "问答对",
  把生成的问答对也当作文档存入向量库.
  这样即使原始文档没有直接提到某个问题的答案,
  生成的问答对也能帮助检索到相关内容.

流程:
  原始文档 → LLM 生成问答对 → 原始文档 + 问答对 → Milvus → 检索

API Key 需求: DeepSeek (生成问答对)
运行方式: python 09_document_augmentation.py
==============================================================================
"""
import os
import sys
import re
import argparse

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import get_llm, get_embed_model, get_milvus_vector_store, print_api_info
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Document,
    Settings,
    StorageContext,
)
from llama_index.core.node_parser import SentenceSplitter


class DocumentAugmentationRAG:
    """
    文档增强 RAG:
    1. 加载原始文档
    2. 用 LLM 对文档生成问答对
    3. 原始文档 + 生成的问答对一起存入 Milvus
    4. 查询时匹配面更广
    """

    def __init__(self, pdf_path: str, questions_per_doc=10):
        """
        Args:
            pdf_path: PDF 文件路径
            questions_per_doc: 每个文档块生成的问答题数量
        """
        self.llm = get_llm()
        self.embed_model = get_embed_model()
        self.questions_per_doc = questions_per_doc

        # ---------- 步骤1: 加载文档 ----------
        print(f"\n正在加载: {pdf_path}")
        pdf_docs = SimpleDirectoryReader(input_files=[pdf_path]).load_data()

        # ---------- 步骤2: 分块 ----------
        splitter = SentenceSplitter(chunk_size=800, chunk_overlap=100)
        self.nodes = splitter.get_nodes_from_documents(pdf_docs)
        print(f"原始文档分为 {len(self.nodes)} 个块")

    def _generate_questions(self, text: str) -> list:
        """
        用 DeepSeek 对一段文本生成问答对
        Args:
            text: 文档片段
        Returns:
            list[str]: 生成的问题列表
        """
        prompt = (
            f"Using the context data: {text}\n\n"
            f"Generate a list of at least {self.questions_per_doc} "
            f"possible questions that can be asked about this context. "
            f"Each question should end with a question mark."
        )
        response = self.llm.complete(prompt)
        raw_questions = response.text.strip().split("\n")

        # 清洗问题: 去掉编号, 只保留以问号结尾的问题
        cleaned = []
        for q in raw_questions:
            q = re.sub(r'^\d+\.\s*', '', q.strip())  # 去掉 "1. " 等编号
            if q.endswith('?'):
                cleaned.append(q)
        return list(set(cleaned))  # 去重

    def build_augmented_index(self):
        """
        构建增强后的索引:
        原始文档块 + LLM 生成的问题 → 存入 Milvus
        """
        all_documents = []  # 存储所有 Document (原始 + 增强)

        print(f"\n正在为 {len(self.nodes)} 个文档块生成问题...")
        for i, node in enumerate(self.nodes):
            text = node.text

            # ---------- 保留原始文档块 ----------
            all_documents.append(
                Document(
                    text=text,
                    metadata={
                        "type": "original",            # 标记为原始文档
                        "chunk_id": i,
                    },
                )
            )

            # ---------- 生成问题并添加为增强文档 ----------
            if len(text) > 100:  # 只对足够长的文本生成问题
                questions = self._generate_questions(text)
                print(f"  块 {i}: 生成了 {len(questions)} 个问题")
                for q in questions:
                    all_documents.append(
                        Document(
                            text=q,                     # 文本内容是"问题"
                            metadata={
                                "type": "augmented",    # 标记为增强文档
                                "chunk_id": i,
                                "original_text": text,  # 关联原始文档
                            },
                        )
                    )

        print(f"\n总计: {len(all_documents)} 个文档 (含增强)")

        # ---------- 存入 Milvus ----------
        vector_store = get_milvus_vector_store("doc_augment", overwrite=True)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        index = VectorStoreIndex.from_documents(
            all_documents,
            storage_context=storage_context,
            show_progress=True,
        )
        print("增强索引构建完成")
        return index


def parse_args():
    parser = argparse.ArgumentParser(description="Document Augmentation RAG")
    parser.add_argument(
        "--path", type=str,
        default="../data/Understanding_Climate_Change.pdf",
        help="PDF 文件路径"
    )
    parser.add_argument(
        "--questions_per_doc", type=int, default=5,
        help="每个文档块生成的问题数"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print_api_info()

    rag = DocumentAugmentationRAG(
        args.path,
        questions_per_doc=args.questions_per_doc,
    )
    index = rag.build_augmented_index()

    # ---------- 演示检索 ----------
    retriever = index.as_retriever(similarity_top_k=3)
    query = "What is climate change?"
    nodes = retriever.retrieve(query)

    print(f"\n{'='*60}")
    print(f"查询: {query}")
    print(f"{'='*60}")
    for i, node in enumerate(nodes, 1):
        is_aug = node.metadata.get("type") == "augmented"
        tag = "[增强]" if is_aug else "[原始]"
        print(f"\n── 块 {i} {tag} (相似度: {node.score:.4f}) ──")
        print(node.node.text[:300])
