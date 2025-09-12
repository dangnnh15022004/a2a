from __future__ import annotations

import re
import json
from typing import Any, Dict, List, Optional
from langchain_groq import ChatGroq
import os
from history_utils import format_chat_history
from response_template import build_query_classifier_prompt


class QueryAnalyzer:
    """Analyzes user queries and determines appropriate tools using LLM."""
    
    def __init__(self):
        self._llm = ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name="openai/gpt-oss-20b",
        )
    
    def plan_tasks(self, user_text: str, chat_history: Optional[List[Dict[str, Any]]] = None, 
                   available_tools: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Analyze query using LLM and create tasks, supporting multi-intent queries."""
        user_text = user_text.strip()
        if not user_text:
            return []
        
        # Build compact chat history using shared utility for consistency
        hist_text = format_chat_history(chat_history, with_prefix=False)

        # Use LLM for intelligent analysis and task splitting
        prompt = build_query_classifier_prompt(hist_text, user_text)
        response = self._llm.invoke(prompt)
        content = getattr(response, "content", str(response)).strip()
        
        # Debug logging removed for cleanliness; rely on app logs if needed
        
        # Validate content before parsing
        if not content:
            raise ValueError("LLM returned empty response")
        
        # Parse JSON response
        try:
            tasks = json.loads(content)
        except json.JSONDecodeError as e:
            raise ValueError(f"LLM returned invalid JSON: '{content}' - Error: {e}")
        if not isinstance(tasks, list):
            raise ValueError(f"Expected JSON array, got {type(tasks)}")
        
        # Handle empty tasks - fallback to direct
        if not tasks:
            return [{"tool": "direct", "standalone": user_text}]
        
        # Validate and clean tasks
        valid_tasks = []
        for task in tasks:
            if not isinstance(task, dict):
                raise ValueError(f"Expected task object, got {type(task)}")
            if "tool" not in task or "standalone" not in task:
                raise ValueError(f"Task missing required fields: {task}")
            
            tool = task["tool"].lower()
            if tool not in ["direct", "public", "private"]:
                raise ValueError(f"Invalid tool type: {tool}")
            
            valid_tasks.append({
                "tool": tool,
                "standalone": task["standalone"]
            })
        
        return valid_tasks
