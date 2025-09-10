from __future__ import annotations

import re
import json
from typing import Any, Dict, List, Optional
from langchain_groq import ChatGroq
import os
from history_utils import format_chat_history
from response_template import build_planner_prompt


class QueryAnalyzer:
    """Analyzes user queries and determines appropriate tools using LLM."""
    
    def __init__(self):
        self._llm = ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name="openai/gpt-oss-20b",
        )
    
    def _is_private_query(self, question: str) -> bool:
        """Detect if query targets private domain (company docs)."""
        text = question.lower()
        private_keywords = {
            "greengrow", "ecoharvest", "greenfields", "quantumnext", "techwave",
            "system", "innovations", "biotech"
        }
        # Also harvest names from project docs/ folder if available
        project_root = os.path.dirname(os.path.dirname(__file__))
        docs_dir = os.path.join(project_root, "docs")
        if os.path.exists(docs_dir):
            for fname in os.listdir(docs_dir):
                base = os.path.splitext(fname)[0].lower()
                for token in re.split(r"[^a-z0-9]+", base):
                    if token and len(token) >= 4:
                        private_keywords.add(token)
        return any(k in text for k in private_keywords)
    
    def plan_tasks(self, user_text: str, chat_history: Optional[List[Dict[str, Any]]] = None, 
                   available_tools: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Split input into ordered tasks with standalone questions."""
        user_text = user_text.strip()
        if not user_text:
            return []
        
        # Build compact chat history using shared utility for consistency
        hist_text = format_chat_history(chat_history, with_prefix=False)

        tools = list(available_tools or [])
        tools_json = json.dumps(tools)
        prompt = build_planner_prompt(hist_text, user_text, tools_json)
        
        try:
            resp = self._llm.invoke(prompt)
            txt = getattr(resp, "content", str(resp)).strip()
            # Extract JSON block
            start = txt.find("[")
            end = txt.rfind("]")
            if start != -1 and end != -1 and end > start:
                txt = txt[start:end+1]
            tasks = json.loads(txt)
            print(f"Planner created {len(tasks)} tasks: {[t.get('tool') for t in tasks]}")
        except json.JSONDecodeError as e:
            print(f"Planner JSON parse error: {e}\nRaw: {txt}")
            return [{"tool": "direct", "standalone": user_text}]
        
        cleaned = self._post_process_tasks(tasks, user_text, available_tools or [])
        if cleaned:
            return cleaned
        return [{"tool": "direct", "standalone": user_text}]

    def _post_process_tasks(self, tasks: Any, user_text: str, available_tools: List[str]) -> List[Dict[str, Any]]:
        """Post-process tasks for validation and normalization"""
        out: List[Dict[str, Any]] = []
        if not isinstance(tasks, list):
            return out
        
        for t in tasks:
            if not isinstance(t, dict):
                continue
            
            # Basic tool passthrough
            tool = str(t.get("tool", "")).strip().lower()
            
            # Clean standalone question
            standalone = str(t.get("standalone", "")).strip()
            if not standalone:
                standalone = user_text
            
            # Post-process private-vs-direct routing
            # Promote to vector_search if it's clearly a private query
            if tool == "direct" and self._is_private_query(standalone):
                tool = "vector_search"
            # Demote to direct if planner chose vector_search but it's not private
            if tool == "vector_search" and not self._is_private_query(standalone):
                tool = "direct"
            
            
            # Build result item
            item: Dict[str, Any] = {"tool": tool, "standalone": standalone}
            
            # Optional fields
            if "expression" in t:
                expr = t.get("expression")
                if expr:
                    item["expression"] = expr
            
            out.append(item)
        
        return out
