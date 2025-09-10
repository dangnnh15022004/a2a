from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pinecone_utils import vectorstore
import os

load_dotenv()

# LLM for query expansion
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="openai/gpt-oss-20b",
)

# Initialize Private MCP server
mcp = FastMCP("rag-private-tools")

@mcp.tool()
async def vector_search(query: str, chat_history: list | None = None, top_k: int = 2):
    """
    History-aware single-query retrieval for private data.
    Returns { "effective_query": str, "context": str }
    """
    lines: list[str] = []
    if chat_history and isinstance(chat_history, list):
        for m in chat_history:
            try:
                if isinstance(m, dict):
                    role = m.get("role")
                    content = m.get("content")
                    if not role or not isinstance(content, str) or not content.strip():
                        continue
                    role_l = str(role).lower()
                    if role_l in ("human", "user"):
                        lines.append(f"User: {content}")
                    elif role_l in ("ai", "assistant"):
                        lines.append(f"Assistant: {content}")
                elif isinstance(m, str):
                    if m.strip():
                        lines.append(f"User: {m}")
            except Exception:
                continue
    hist_text = "\n".join(lines)

    contextualize_q_system_prompt = (
        "Given a chat history and the latest user question which might reference context in the chat history, "
        "formulate a standalone question which can be understood without the chat history. "
        "IMPORTANT: If the question contains pronouns like 'it', 'there', 'that company', resolve them using the chat history. "
        "Do NOT answer the question, just reformulate it if needed and otherwise return it as is."
    )
    prompt = (
        f"{contextualize_q_system_prompt}\n\n"
        f"Chat History:\n{hist_text}\n\n"
        f"User: {query}\n"
        f"Standalone question:"
    )
    try:
        resp = llm.invoke(prompt)
        effective_query = getattr(resp, "content", str(resp)).strip()
        effective_query = effective_query.strip('`').splitlines()[0].strip()
        print(f"MCP Query expansion: '{query}' -> '{effective_query}'")
    except Exception:
        effective_query = query
        print(f"MCP Query expansion failed, using original: '{query}'")

    k = int(top_k) if isinstance(top_k, int) and top_k > 0 else 2
    try:
        retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})
        try:
            docs = retriever.invoke(effective_query)
        except Exception:
            docs = retriever.get_relevant_documents(effective_query)
    except Exception as e:
        return {"effective_query": effective_query, "context": "", "error": f"retriever_error: {e}"}

    contents = []
    for d in docs:
        text = getattr(d, "page_content", getattr(d, "content", str(d)))
        if not isinstance(text, str):
            text = str(text)
        if text:
            contents.append(text.strip())
    joined = "\n\n".join(contents)
    context = joined[:8000]
    
    print(f"MCP Vector search found {len(contents)} documents")
    print(f"MCP Context preview: {context[:200]}...")

    return {"effective_query": effective_query, "context": context}

if __name__ == "__main__":
    mcp.run(transport="stdio")


