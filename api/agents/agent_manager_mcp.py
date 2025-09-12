from __future__ import annotations
from typing import Any, Dict, List
import asyncio
import os

from langchain_groq import ChatGroq
from query_analyzer import QueryAnalyzer
from .public_agent import PublicAgent
from .private_agent import PrivateAgent
from history_utils import format_chat_history
from response_template import (
    build_direct_prompt,
    build_answer_prompt,
    build_context_from_subtasks,
)


class AgentManager:
    """Coordinates query analysis and tool execution via MCP-enabled agents.

    The manager delegates concrete tool calls to two agents:
    - public agent: utility tools and resources
    - private agent: RAG/vector search

    It plans tasks using `QueryAnalyzer`, executes them, and composes a final
    answer using an LLM when needed.
    """

    def __init__(self):
        self._llm = ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name="openai/gpt-oss-20b",
        )
        # Two agents: public (utilities/resources), private (RAG search)
        self._public_agent = PublicAgent()
        self._private_agent = PrivateAgent()
        self._query_analyzer = QueryAnalyzer()



    def generate_answer(
        self,
        question: str,
        subtasks: List[Dict[str, Any]] | None = None,
        chat_history: List[Dict[str, Any]] | None = None,
    ) -> str:
        """Generate the final answer from subtasks or direct response."""
        if not subtasks:
            hist_text = format_chat_history(chat_history, with_prefix=False) if chat_history else None
            prompt = build_direct_prompt(hist_text, question)
        else:
            context = build_context_from_subtasks(subtasks)
            hist_context = format_chat_history(chat_history)
            email_sent = any(st.get("type") == "notify_owner" and st.get("ok") for st in subtasks)
            prompt = build_answer_prompt(hist_context, question, context, email_sent)

        resp = self._llm.invoke(prompt)
        return getattr(resp, "content", str(resp))


    async def decide_tool(
        self,
        question: str,
        chat_history: List[Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """Analyze query and determine tools needed, supporting multi-intent queries."""
        text = question.strip()
        
        tasks = self._query_analyzer.plan_tasks(text, chat_history)

        if not tasks:
            return {"tool": "direct", "reason": "empty tasks -> direct", "tasks": []}
        
        if len(tasks) == 1:
            # Single task
            t0 = tasks[0]
            label = t0.get("tool")
            if label is None:
                return {"tool": "direct", "reason": "classifier chose direct", "tasks": tasks}
            return {"tool": label, "reason": f"classifier chose {label}", "tasks": tasks}
        else:
            # Multiple tasks - return multi for processing
            return {"tool": "multi", "reason": f"multi-intent query with {len(tasks)} tasks", "tasks": tasks}

    async def _execute_task(
        self,
        tool: str | None,
        standalone: str,
        subtasks: List[Dict[str, Any]],
        tools_used: List[str],
        chat_history: List[Dict[str, Any]] | None,
    ) -> None:
        """Execute a single planned task and record results in `subtasks`."""
        if tool is None or tool == "direct":
            da = self.generate_answer(standalone, None, chat_history)
            subtasks.append({"type": "direct", "question": standalone, "answer": da})
            tools_used.append("direct")
            return

        # Delegate to appropriate agent
        if tool == "public":
            result = await self._public_agent.process_query(standalone, chat_history)
            tool_used = result.get("tool_used", tool)
            tools_used.append(tool_used)
            
            # PublicAgent now returns formatted result, use it directly
            formatted_result = result.get("result", "")
            subtasks.append({
                "type": "public_result",
                "question": standalone,
                "result": formatted_result,
            })
            
        elif tool == "private":
            result = await self._private_agent.process_query(standalone, chat_history)
            tool_used = result.get("tool_used", tool)
            tools_used.append(tool_used)
            
            # PrivateAgent still returns raw result for vector_search
            result_data = result.get("result", {})
            if tool_used == "vector_search":
                subtasks.append({
                    "type": "vector_search",
                    "question": standalone,
                    "effective_query": result_data.get("effective_query", standalone) if isinstance(result_data, dict) else standalone,
                    "context": result_data.get("context", "") if isinstance(result_data, dict) else "",
                })
            else:
                subtasks.append({
                    "type": "error",
                    "question": standalone,
                    "error": f"unknown private tool: {tool_used}",
                })
        else:
            raise ValueError(f"Unknown tool type: {tool}")

    async def answer(
        self,
        question: str,
        chat_history: List[Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """Main entrypoint for answering questions using MCP tools."""
        decision = await self.decide_tool(question, chat_history)
        tool = decision["tool"]
        tasks = decision.get("tasks", [])

        if tool == "direct":
            final = self.generate_answer(question, None, chat_history)
            return {"tools_used": ["direct"], "answer": final, "sufficient": True}

        subtasks: List[Dict[str, Any]] = []
        tools_used: List[str] = []
        
        if tool == "multi":
            # Process multiple tasks concurrently
            task_coroutines = []
            for task in tasks:
                task_tool = task.get("tool")
                task_question = task.get("standalone", question)
                task_coroutines.append(
                    self._execute_task(task_tool, task_question, subtasks, tools_used, chat_history)
                )
            
            # Execute all tasks concurrently
            await asyncio.gather(*task_coroutines)
        else:
            # Single task
            await self._execute_task(tool, question, subtasks, tools_used, chat_history)
        
        final = self.generate_answer(question, subtasks, chat_history)
        sufficient = not any(st.get("type") == "error" for st in subtasks)
        
        return {"tools_used": tools_used, "answer": final, "subtasks": subtasks, "sufficient": sufficient}

    async def cleanup(self) -> None:
        """Cleanup MCP connections for both agents."""
        if self._public_agent:
            await self._public_agent.cleanup()
        if self._private_agent:
            await self._private_agent.cleanup()