# MY_RAG

一个从零实现的最小 RAG（检索增强生成）示例：把一篇 Markdown 文档切成片段、用 Gemini 生成向量存入 ChromaDB，再基于检索结果让大模型回答问题。

核心代码不到 150 行，没有 LangChain / LlamaIndex 之类的框架，适合用来理解 RAG 的每一个环节到底做了什么。

## 工作流程

```
data.md ──► chunk.py ──► embed(store=True) ──► ChromaDB (./chroma_db)
                                                    │
问题 ──► embed(store=False) ──► 向量检索 Top-5 ──────┘
                                     │
                                     ▼
                        build_prompt ──► gemini-2.5-flash ──► 回答
```

## 实现要点

**分块（`chunk.py`）**

按空行切分段落，并把紧邻的 Markdown 标题（`#` 开头）向下拼接到正文片段上。这样每个片段都自带章节上下文，检索命中后模型能知道这段话出自哪一章。

**向量化（`main.py: embed`）**

使用 `gemini-embedding-001`，并区分 `task_type`：

| 场景 | task_type |
|------|-----------|
| 入库文档 | `RETRIEVAL_DOCUMENT` |
| 用户查询 | `RETRIEVAL_QUERY` |

非对称嵌入是检索质量的关键：文档和查询用同一种 task_type 会降低召回效果。

**存储与检索**

ChromaDB 以 `PersistentClient` 落盘到 `./chroma_db`，集合名 `story`。入库用 `upsert`（以 chunk 序号为 id，可重复执行不产生重复数据），检索取 Top-5。

**生成**

把检索到的片段用分隔线拼成上下文，交给 `gemini-2.5-flash`，`temperature=0.7`。

## 环境要求

- Python 3.12（`>=3.12,<3.13`，受 `onnxruntime==1.17.0` 约束）
- [uv](https://github.com/astral-sh/uv)
- Gemini API Key（可在 [Google AI Studio](https://aistudio.google.com/apikey) 获取）

## 快速开始

```bash
# 1. 安装依赖
uv sync

# 2. 配置 API Key
#    项目未引入 python-dotenv，需要导出到环境变量
export GOOGLE_API_KEY=你的密钥

# 3. 首次运行：建立向量库
#    打开 main.py，取消 main() 里 create_db() 的注释，然后运行
uv run main.py

# 4. 建库完成后把 create_db() 重新注释掉，再次运行即为问答
uv run main.py
```

`create_db()` 会逐个片段调用 Embedding API 并打印进度。建库只需执行一次，之后 `./chroma_db` 会复用。

单独查看分块结果：

```bash
uv run chunk.py
```

## 换成自己的数据

替换 `data.md` 即可，注意两点：

- 分块逻辑依赖空行分段和 `#` 标题，纯文本文档需要相应调整 `chunk.py`
- 换数据后建议删除 `./chroma_db` 重新建库，否则旧向量会残留（`upsert` 只覆盖相同 id）

## 项目结构

```
.
├── main.py         # 向量化、检索、Prompt 构建、问答
├── chunk.py        # Markdown 分块（标题下沉拼接）
├── data.md         # 示例语料
├── chroma_db/      # 向量库（已 gitignore，本地生成）
└── pyproject.toml
```

## 关于示例语料

`data.md` 是为测试检索效果而生成的虚构文本，刻意混合了多部作品的设定，目的是让模型无法依赖预训练知识作答，只有真正检索到原文才能答对。这也是验证 RAG 链路是否生效的一个简单办法。
