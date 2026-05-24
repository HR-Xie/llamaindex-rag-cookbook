# Advanced RAG Techniques

基于 LlamaIndex + DeepSeek + Milvus 的 **19 个 RAG 进阶实践**，由浅入深覆盖现代 RAG 系统的核心技术。

## 技术栈

- **框架**: LlamaIndex (专为 RAG 设计)
- **LLM**: DeepSeek (兼容 OpenAI 接口)
- **Embedding**: BGE-small (本地免费，无需 API Key)
- **向量库**: Milvus (Docker 本地运行，持久化存储)

## 快速开始

```bash
# 1. 创建环境
conda create -n rag python=3.11 -y && conda activate rag
pip install -r requirements.txt

# 2. 启动 Milvus
docker run -d --name milvus-standalone -p 19530:19530 milvusdb/milvus:latest

# 3. 配置 DeepSeek Key
cp .env.example .env   # 编辑 .env 填入 DEEPSEEK_API_KEY

# 4. 运行
python 01_simple_rag.py --query "What is climate change?"
```

> DeepSeek Key: https://platform.deepseek.com/api_keys  
> Embedding 用本地 BGE 模型，无需付费 API。首次运行自动下载 (~130MB)。

## 学习路线

### 基础篇

| # | 脚本 | 学什么 |
|---|------|--------|
| 01 | `01_simple_rag.py` | RAG 完整流程：加载 PDF → 分块 → 向量化 → 检索 |
| 02 | `02_choose_chunk_size.py` | 用 faithfulness + relevancy 量化选择最优分块大小 |
| 03 | `03_query_transformations.py` | 查询变换三招：重写、Step-back、子问题分解 |

### 查询增强篇

| # | 脚本 | 学什么 |
|---|------|--------|
| 04 | `04_hyde.py` | HyDE：LLM 编一个假答案，用假答案去检索真实文档 |
| 05 | `05_hype.py` | HyPE：提前给每个 chunk 生成问题，查询时问题匹配问题 |

### 上下文优化篇

| # | 脚本 | 学什么 |
|---|------|--------|
| 06 | `06_semantic_chunking.py` | 按语义相似度断点切分，代替固定大小分块 |
| 07 | `07_context_enrichment.py` | 检索到目标块后，顺带拉取前后邻居块 |
| 08 | `08_contextual_compression.py` | 检索后用 LLM 压缩，只保留与问题相关的片段 |
| 09 | `09_document_augmentation.py` | 用 LLM 生成问答对扩充知识库 |

### 检索进阶篇

| # | 脚本 | 学什么 |
|---|------|--------|
| 10 | `10_fusion_retrieval.py` | 向量检索 + BM25 关键词检索，加权融合 |
| 11 | `11_reranking.py` | 粗召回 Top-30 → LLM/CrossEncoder 精排 Top-3 |
| 12 | `12_hierarchical_indices.py` | 双层索引：摘要层粗检 → 详细层精检 |

### 迭代与自适应篇

| # | 脚本 | 学什么 |
|---|------|--------|
| 13 | `13_feedback_loop.py` | 收集用户反馈，让后续检索越用越好 |
| 14 | `14_adaptive_retrieval.py` | LLM 先判断问题类型，再选择最优检索策略 |

### 高级架构篇

| # | 脚本 | 学什么 |
|---|------|--------|
| 15 | `15_crag.py` | 纠正式 RAG：评估检索置信度，低分自动转 Web 搜索 |
| 16 | `16_self_rag.py` | 自我反思：6 步自检（要检索吗？相关吗？可信吗？） |
| 17 | `17_graph_rag.py` | 知识图谱 RAG：提取概念建图，Dijkstra 遍历检索 |
| 18 | `18_raptor.py` | RAPTOR：GMM 聚类 + 逐层摘要，树状检索 |
| 19 | `19_explainable_retrieval.py` | 对每个检索结果解释"为什么这段相关" |

## 文件结构

```
llamaindex_rag/
├── config.py          # 共享配置 (LLM / Embedding / Milvus 连接)
├── .env.example       # API Key 模板
├── requirements.txt   # Python 依赖
├── 01_simple_rag.py   # 基础 RAG
├── ...
└── 19_explainable_retrieval.py
```

## 常见问题

**HuggingFace 下载模型失败？**
```bash
# 配置国内镜像
export HF_ENDPOINT=https://hf-mirror.com
```

**Milvus 连不上？**
```bash
docker ps | grep milvus          # 检查是否在运行
docker start milvus-standalone   # 如果没跑就启动
```

**能换其他 LLM 吗？**
编辑 `config.py` 修改 `DEEPSEEK_BASE_URL` 和 `DEEPSEEK_MODEL`，任何兼容 OpenAI 接口的服务都能用（Ollama、vLLM、通义千问等）。

## 参考

- [LlamaIndex 文档](https://docs.llamaindex.ai)
- [Milvus 文档](https://milvus.io)
- [DeepSeek 平台](https://platform.deepseek.com)
