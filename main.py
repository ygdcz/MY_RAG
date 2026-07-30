from google import genai
import chromadb

import chunk as chunker

google_client = genai.Client()

EMBEDDING_MODEL = "gemini-embedding-001"
LLM_MODEL = "gemini-2.5-flash"

chromadb_client = chromadb.PersistentClient(path="./chroma_db")
chromadb_collection = chromadb_client.get_or_create_collection(name="story")

def embed(text: str, store: bool) -> list[float]:
    """生成文本的嵌入向量 (Embedding)。

    Args:
        text (str): 需要嵌入的文本内容。
        store (bool): 
            True 表示用于文档存储 (RETRIEVAL_DOCUMENT);
            False 表示用于查询检索 (RETRIEVAL_QUERY)。

    Returns:
        list[float]: 生成的向量浮点数列表。

    Raises:
        ValueError: 当输入为空或 API 返回数据缺失时抛出。
        RuntimeError: 当调用 API 过程发生异常时抛出。
    """
    # 1. 前置参数校验
    if not text or not text.strip():
        raise ValueError("传入的文本内容不能为空")

    task_type = "RETRIEVAL_DOCUMENT" if store else "RETRIEVAL_QUERY"

    # 2. 捕获 API 异常
    try:
        result = google_client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
            config={"task_type": task_type}
        )
    except Exception as e:
        raise RuntimeError(
            f"Embedding 请求失败（model={EMBEDDING_MODEL}, task_type={task_type}）: {e}"
        ) from e

    # 3. 显式校验返回结果并提供明确的错误信息
    if not result.embeddings or not result.embeddings[0].values:
        raise ValueError("Embedding 结果为空或格式不匹配")

    return result.embeddings[0].values

def create_db() -> None:
    for idx, c in enumerate(chunker.get_chunks()):
        print(f"Processing chunk {idx}")

        embedding = embed(c, store=True)

        chromadb_collection.upsert(
            ids=[str(idx)],
            documents=[c],
            embeddings=[embedding]
        )

def query_db(question: str) -> list[str]:
    question_embedding = embed(question, store=False)
    result = chromadb_collection.query(
        n_results=5,
        query_embeddings=[question_embedding]
    )
    if not result["documents"] or not result["documents"][0]:
        raise ValueError("查询结果为空")

    return result["documents"][0]

def build_prompt(question: str, chunks: list[str]) -> str:
    """把问题和检索到的文档片段拼成最终的 prompt。"""
    context = "\n-----\n".join(chunks)
    return (
        f"请根据以下文档回答问题：{question}\n"
        f"文档内容：\n{context}\n"
    )

def ask(question: str) -> str:
    """检索 + 生成，只返回模型回答的正文。"""
    chunks = query_db(question)
    prompt = build_prompt(question, chunks)

    try:
        response = google_client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
            config={"temperature": 0.7}
        )
    except Exception as e:
        raise RuntimeError(f"生成回答失败（model={LLM_MODEL}）: {e}") from e

    # response.text 是 SDK 提供的便捷属性，会把 candidates[0] 的所有
    # text part 拼接起来；被安全策略拦截或无候选时返回 None。
    answer = response.text
    if not answer:
        raise ValueError("模型未返回任何文本内容（可能被安全策略拦截或返回空候选）")

    return answer.strip()

def main():
    question = "令狐冲在异界中是以什么身份（生物）在活动的？"
    # create_db()
    print(ask(question))


if __name__ == "__main__":
    main()
