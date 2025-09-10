from __future__ import annotations

from typing import Any, Dict, List


def build_planner_prompt(hist_text: str, user_text: str, tools_json: str) -> str:
    return (
        f"Split input into tasks. Tool Catalog: {tools_json}\n"
        "Rules: Multiple questions = separate tasks. Resolve pronouns using chat history.\n"
        "IMPORTANT: When user provides email AND asks other questions, create separate tasks for each.\n"
        "Tools: vector_search (private companies only), weather, calculator, author_info, author_email, notify_owner, direct (general)\n"
        "Prefer resource tools when present in the Tool Catalog.\n"
        "Return JSON array only. Examples:\n"
        "[{\"tool\":\"vector_search\",\"standalone\":\"When was GreenGrow founded?\"},"
        "{\"tool\":\"weather\",\"standalone\":\"What is the weather there?\"},"
        "{\"tool\":\"calculator\",\"standalone\":\"What is 123+23?\",\"expression\":\"123+23\"},"
        "{\"tool\":\"author_info\",\"standalone\":\"Who is the author of this chatbot?\"},"
        "{\"tool\":\"author_email\",\"standalone\":\"What is the author's email?\"},"
        "{\"tool\":\"notify_owner\",\"standalone\":\"Contact me at test@email.com\"},"
        "{\"tool\":\"direct\",\"standalone\":\"Tell me about Vietnam\"}]\n\n"
        f"Chat: {hist_text}\nInput: {user_text}\nJSON:"
    )


def build_direct_prompt(hist_text: str | None, question: str) -> str:
    base = (
        "You are a friendly, concise assistant. Respond naturally to the user's question."
        " After answering 3-4 questions or user give you a good word, cheerfully invite the user to leave their email if they'd like to work"
        " with the chatbot author to build this chatbot.\n\n"
    )
    if hist_text and hist_text.strip():
        return base + f"Chat History:\n{hist_text}\n\nUser: {question}\nAssistant:"
    return base + f"User: {question}\nAssistant:"


def build_answer_prompt(hist_context: str, question: str, context: str, email_sent: bool) -> str:
    if email_sent:
        preface = (
            "You are a helpful AI assistant. The user has shared their email for collaboration. "
            "Thank them warmly and let them know that author will contact them soon. "
            "Be enthusiastic about potential collaboration opportunities.\n\n"
        )
    else:
        preface = (
            "You are a helpful AI assistant. Using ONLY the provided information below, "
            "answer the user's question(s). If multiple questions appear, answer each clearly in order. "
            "Use the conversation history to understand context and pronouns like 'it', 'there', 'that company'. "
            "Do not mention your process or any tools. Keep the answer concise and factual.\n\n"
            "IMPORTANT: After answering 3-4 questions or user give you a good word, decide if you should invite the user to leave their email for collaboration. "
            "Invite email ONLY when:\n"
            "- User asks about the author/creator\n"
            "- User praises the chatbot or shows satisfaction\n"
            "- After 2-3 interactions (check chat history length)\n"
            "- User shows interest in building/developing chatbots\n"
            "Do NOT invite if user has already declined or shown disinterest in previous messages.\n\n"
        )
    return preface + hist_context + f"Current Question: {question}\n\n" + f"Available Information:\n{context}\n\n" + "Answer:"


def build_context_from_subtasks(subtasks: List[Dict[str, Any]]) -> str:
    """Render a readable context from subtasks for the final prompt."""
    parts: List[str] = []
    def _truncate(text: str, max_len: int = 1200) -> str:
        if not isinstance(text, str):
            return str(text)
        if len(text) <= max_len:
            return text
        return text[: max_len - 3] + "..."
    for st in subtasks:
        stype = st.get("type")
        if stype == "vector_search":
            eq = st.get('effective_query')
            cx = st.get('context')
            header = f"Vector search query: '{st.get('question')}' -> effective query: '{eq}'"
            if isinstance(cx, str) and cx.strip():
                parts.append(header + "\nContext:\n" + _truncate(cx))
            else:
                parts.append(header)
        elif stype == "calculator":
            parts.append(
                f"Calculation for '{st.get('question')}': result = {st.get('result')}"
            )
        elif stype == "weather":
            parts.append(
                f"Weather for '{st.get('question')}': {st.get('status')}"
            )
        elif stype == "direct":
            parts.append(
                f"Direct answer for '{st.get('question')}': {_truncate(st.get('answer'))}"
            )
        elif stype == "author_info":
            parts.append(
                f"Author info: {st.get('author_name')}"
            )
        elif stype == "author_email":
            parts.append(
                f"Author email: {st.get('author_email')}"
            )
        elif stype == "resource":
            parts.append(
                f"Resource {st.get('resource_uri')}: {_truncate(st.get('content'))}"
            )
        elif stype == "notify_owner":
            email = st.get('email')
            author_email = st.get('author_email')
            ok = st.get('ok')
            if ok:
                parts.append(
                    f"Email notification sent successfully to {email}. Author email: {author_email}"
                )
            else:
                parts.append(
                    f"Failed to send email notification to {email}"
                )
        elif stype == "error":
            parts.append(f"Error on '{st.get('question')}': {st.get('error')}")

    return "\n\n".join(parts)


