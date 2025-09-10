from typing import Any, Dict, List


def format_chat_history(chat_history: List[Dict[str, Any]] | None, max_messages: int = 6, with_prefix: bool = True) -> str:
    """Format chat history for various uses.
    
    Args:
        chat_history: List of message dicts with 'role' and 'content' keys
        max_messages: Maximum number of recent messages to include (default: 6)
        with_prefix: Whether to add "Recent conversation:" prefix (default: True)
    
    Returns:
        Formatted string ready for use
    """
    if not chat_history:
        return ""
    
    hist_lines = []
    # Take only the most recent messages
    recent_messages = chat_history[-max_messages:] if len(chat_history) > max_messages else chat_history
    
    for m in recent_messages:
        if isinstance(m, dict):
            role = m.get("role", "")
            content = m.get("content", "")
            if role == "human":
                hist_lines.append(f"User: {content}")
            elif role == "ai":
                hist_lines.append(f"Assistant: {content}")
    
    if not hist_lines:
        return ""
    
    result = "\n".join(hist_lines)
    if with_prefix:
        return f"Recent conversation:\n{result}\n\n"
    return result
