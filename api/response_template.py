from __future__ import annotations

from typing import Any, Dict, List


def build_query_classifier_prompt(hist_text: str, user_text: str) -> str:
    """Build prompt for classifying queries and splitting multi-intent queries."""
    return (
        "Classify user query and split multi-intent questions into tasks.\n\n"
        "Categories:\n"
        "DIRECT: General knowledge, greetings, well-known companies (Nvidia, Apple)\n"
        "PUBLIC: Weather, calculator, author info, owner email, contact requests\n"
        "PRIVATE: Specific company docs (GreenGrow, EcoHarvest)\n\n"
        "Rules:\n"
        "- Split multi-intent questions into separate tasks\n"
        "- Email + other request → 2 PUBLIC tasks (notify_owner + other)\n"
        "- Use chat history for context and pronouns\n\n"
        "Return ONLY valid JSON array with this format:\n"
        "[{\"tool\": \"direct\", \"standalone\": \"question\"}, {\"tool\": \"public\", \"standalone\": \"question\"}, {\"tool\": \"private\", \"standalone\": \"question\"}]\n\n"
        "Examples:\n"
        "- 'Hello' → [{\"tool\": \"direct\", \"standalone\": \"Hello\"}]\n"
        "- 'What is Nvidia?' → [{\"tool\": \"direct\", \"standalone\": \"What is Nvidia?\"}]\n"
        "- 'Calculate 2+2' → [{\"tool\": \"public\", \"standalone\": \"Calculate 2+2\"}]\n"
        "- 'When was GreenGrow founded?' → [{\"tool\": \"private\", \"standalone\": \"When was GreenGrow founded?\"}]\n"
        "- 'My email is user@example.com, what is your owner email?' → [{\"tool\": \"public\", \"standalone\": \"notify owner with email user@example.com\"}, {\"tool\": \"public\", \"standalone\": \"What is your owner email?\"}]\n\n"
        "IMPORTANT: Keep standalone questions SHORT and CONCISE. No explanations or extra text.\n"
        "Never return empty array [].\n\n"
        f"Chat: {hist_text}\nQuestion: {user_text}\nTasks:"
    )




def build_direct_prompt(hist_text: str | None, question: str) -> str:
    base = (
        "You are a friendly assistant. Keep responses brief and direct. "
        "Respond in ONE short sentence (<= 25 words). No lists, numbers, or emojis. "
        "Only invite the user to leave their email after 3–4 successful exchanges or when they give a compliment/good word.\n\n"
    )
    if hist_text and hist_text.strip():
        return base + f"Chat: {hist_text}\n\nUser: {question}\nAssistant:"
    return base + f"User: {question}\nAssistant:"


def build_answer_prompt(hist_context: str, question: str, context: str, email_sent: bool) -> str:
    if email_sent:
        preface = (
            "Thank the user for sharing their email and note that the author will contact them soon. "
            "Respond in ONE short sentence (<= 25 words). No lists, numbers, or emojis.\n\n"
        )
    else:
        preface = (
            "Using ONLY the provided information, answer the user's question. "
            "Respond in ONE short sentence (<= 25 words). No lists, numbers, or emojis. "
            "Invite the user to leave their email ONLY after 3–4 successful exchanges or when they give a compliment/good word.\n\n"
        )
    return preface + hist_context + f"Question: {question}\n\nInfo: {context}\n\nAnswer:"


def build_context_from_subtasks(subtasks: List[Dict[str, Any]]) -> str:
    """Render a readable context from subtasks for the final prompt."""
    parts: List[str] = []
    
    def _truncate(text: str, max_len: int = 1200) -> str:
        if not isinstance(text, str):
            return str(text)
        return text[:max_len] + "..." if len(text) > max_len else text
    
    for st in subtasks:
        stype = st.get("type")
        question = st.get('question', '')
        
        if stype == "vector_search":
            eq = st.get('effective_query', question)
            cx = st.get('context', '')
            if cx.strip():
                parts.append(f"Search '{question}' → '{eq}':\n{_truncate(cx)}")
            else:
                parts.append(f"Search '{question}' → '{eq}': No results")
        elif stype == "calculator":
            parts.append(f"Calculate '{question}': {st.get('result')}")
        elif stype == "weather":
            parts.append(f"Weather '{question}': {st.get('status')}")
        elif stype == "direct":
            parts.append(f"Direct '{question}': {_truncate(st.get('answer', ''))}")
        elif stype == "author_info":
            parts.append(f"Author: {st.get('author_name')}")
        elif stype == "author_email":
            parts.append(f"Author email: {st.get('author_email')}")
        elif stype == "notify_owner":
            email = st.get('email')
            author_email = st.get('author_email')
            ok = st.get('ok')
            if ok:
                parts.append(f"Email sent to {email}. Author: {author_email}")
            else:
                parts.append(f"Failed to send email to {email}")
        elif stype == "public_result":
            parts.append(f"{st.get('result')}")
        elif stype == "error":
            parts.append(f"Error '{question}': {st.get('error')}")

    return "\n\n".join(parts)

