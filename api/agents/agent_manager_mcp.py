from __future__ import annotations

import re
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

    async def initialize_mcp(self) -> None:
        """Ensure MCP connections are established for both public and private agents."""
        await asyncio.gather(
            self._public_agent.initialize(),
            self._private_agent.initialize(),
        )

    async def get_available_tools(self) -> List[str]:
        """Discover available tool labels from MCP servers.

        - Collect tool names from both public and private servers.
        - Map public resources to generic labels in the form `resource:<basename>`.
        - Errors during discovery are ignored to favor best-effort availability.
        """
        await self.initialize_mcp()

        discovered: List[str] = []

        # Collect tool names from both clients
        try:
            public_mcp = getattr(self._public_agent, "_mcp", None)
            if public_mcp:
                if getattr(public_mcp, "tools", None):
                    for tool in public_mcp.tools:
                        name = tool.get("name") if isinstance(tool, dict) else getattr(tool, "name", None)
                        if isinstance(name, str) and name not in discovered:
                            discovered.append(name)
        except Exception:
            pass

        try:
            private_mcp = getattr(self._private_agent, "_mcp", None)
            if private_mcp:
                if getattr(private_mcp, "tools", None):
                    for tool in private_mcp.tools:
                        name = tool.get("name") if isinstance(tool, dict) else getattr(tool, "name", None)
                        if isinstance(name, str) and name not in discovered:
                            discovered.append(name)
        except Exception:
            pass

        # Map resources to generic resource tools: resource:<basename>
        try:
            public_mcp = getattr(self._public_agent, "_mcp", None)
            if public_mcp and getattr(public_mcp, "resources", None):
                for uri in public_mcp.resources:
                    if isinstance(uri, str) and uri.startswith("resource://"):
                        basename = uri.split("resource://", 1)[1]
                        label = f"resource:{basename}"
                        if label not in discovered:
                            discovered.append(label)
        except Exception:
            pass

        return discovered

    def generate_answer(
        self,
        question: str,
        subtasks: List[Dict[str, Any]] | None = None,
        chat_history: List[Dict[str, Any]] | None = None,
    ) -> str:
        """Generate the final answer.

        If there are no subtasks, answer directly using the LLM. Otherwise,
        synthesize an answer from subtask results and conversation context.
        """
        if not subtasks:
            hist_text = format_chat_history(chat_history, with_prefix=False) if chat_history else None
            prompt = build_direct_prompt(hist_text, question)
            resp = self._llm.invoke(prompt)
            return getattr(resp, "content", str(resp))

        context = build_context_from_subtasks(subtasks)

        hist_context = format_chat_history(chat_history)

        # Check if email notification was sent
        email_sent = any(st.get("type") == "notify_owner" and st.get("ok") for st in subtasks)

        prompt = build_answer_prompt(hist_context, question, context, email_sent)

        resp = self._llm.invoke(prompt)
        return getattr(resp, "content", str(resp))

    # Manager no longer exposes tool wrapper methods; agents handle all tool calls.

    async def decide_tool(
        self,
        question: str,
        chat_history: List[Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """Plan and select the appropriate tool(s) for the given question."""
        text = question.strip()

        # Build a dynamic catalog from MCP discovery and let the planner decide
        available_tools = await self.get_available_tools()

        tasks = self._query_analyzer.plan_tasks(text, chat_history, available_tools=available_tools)

        if len(tasks) > 1:
            return {"tool": "multi", "reason": "planner split multi-intent", "tasks": tasks}
        if tasks:
            t0 = tasks[0]
            label = t0.get("tool")
            if label is None:
                return {"tool": "direct", "reason": "planner chose direct", "tasks": tasks}
            return {"tool": label, "reason": f"planner chose {label}", "tasks": tasks}
        return {"tool": "direct", "reason": "empty tasks -> direct"}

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

        if tool == "vector_search":
            rag = await self._private_agent.vector_search(standalone, chat_history)
            tools_used.append("vector_search")
            subtasks.append({
                "type": "vector_search",
                "question": standalone,
                "effective_query": rag.get("effective_query"),
                "context": rag.get("context"),
            })
            return

        if tool == "calculator":
            calc = await self._public_agent.calculator(standalone)
            tools_used.append("calculator")
            if isinstance(calc, dict):
                result = calc.get("result")
                error = calc.get("error")
            else:
                result = str(calc)
                error = None
            subtasks.append({
                "type": "calculator",
                "question": standalone,
                "result": result,
                "error": error,
            })
            return

        if tool == "weather":
            w = await self._public_agent.weather(standalone)
            tools_used.append("weather")
            subtasks.append({
                "type": "weather",
                "question": standalone,
                "status": w.get("status"),
            })
            return

        if tool == "notify_owner":
            # Use provided email if present; otherwise try to extract from text
            match = re.search(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", standalone, re.I)
            email = match.group(0) if match else None
            if email is None:
                da = self.generate_answer(standalone, None, chat_history)
                subtasks.append({"type": "direct", "question": standalone, "answer": da})
                return

            # Get author email for response
            author_email = await self._public_agent.author_email()

            # Send notification with enhanced message
            enhanced_message = f"{standalone}\n\nThank you for your interest! My owner will contact you as soon as possible at your email: {email}"
            note = await self._public_agent.notify_owner(email=email, subject="New collaboration inquiry", message=enhanced_message)

            tools_used.append("notify_owner")
            subtasks.append({
                "type": "notify_owner",
                "question": standalone,
                "email": email,
                "author_email": author_email,
                "ok": note.get("ok"),
                "meta": {k: v for k, v in note.items() if k not in ("ok",)}
            })
            return

        if tool == "author_info":
            author_name = await self._public_agent.author_info()
            tools_used.append("author_info")
            subtasks.append({
                "type": "author_info",
                "question": standalone,
                "author_name": author_name,
            })
            return

        if tool == "author_email":
            # Normalize to generic resource format
            uri = "resource://author_email"
            text = await self._public_agent.get_resource_text(uri)
            tools_used.append("author_email")
            subtasks.append({
                "type": "resource",
                "question": standalone,
                "resource_uri": uri,
                "content": text,
            })
            return


        # Generic handler for resource:<basename>
        if isinstance(tool, str) and tool.startswith("resource:"):
            basename = tool.split(":", 1)[1]
            uri = f"resource://{basename}"
            text = await self._public_agent.get_resource_text(uri)
            tools_used.append(tool)
            subtasks.append({
                "type": "resource",
                "question": standalone,
                "resource_uri": uri,
                "content": text,
            })
            return

        subtasks.append({
            "type": "error",
            "question": standalone,
            "error": f"unknown or unsupported tool: {tool}",
        })
        return

    async def answer(
        self,
        question: str,
        chat_history: List[Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """Main entrypoint for answering questions using MCP tools."""
        decision = await self.decide_tool(question, chat_history)

        if decision["tool"] == "multi":
            await self.initialize_mcp()
            tasks = decision.get("tasks")
            subtasks: List[Dict[str, Any]] = []
            tools_used: List[str] = []

            for task in tasks:
                tool = task.get("tool")
                standalone = task.get("standalone").strip()
                await self._execute_task(
                    tool, standalone, subtasks, tools_used, chat_history
                )

            final = self.generate_answer(question, subtasks, chat_history)
            sufficient = not any(st.get("type") == "error" for st in subtasks)
            return {"tools_used": tools_used, "answer": final, "subtasks": subtasks, "sufficient": sufficient}

        tool = decision["tool"]
        if tool == "direct":
            final = self.generate_answer(question, None, chat_history)
            return {"tools_used": ["direct"], "answer": final, "sufficient": True}

        await self.initialize_mcp()
        subtasks: List[Dict[str, Any]] = []
        tools_used: List[str] = []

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