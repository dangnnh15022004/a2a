from __future__ import annotations

from typing import Any, Dict, Optional, List
import os
import re
import json
import asyncio

from mcp_client import MCPClient
from langchain_groq import ChatGroq


class PublicAgent:
    """Agent for public utilities and resources via public MCP server."""

    def __init__(self) -> None:
        self._mcp: MCPClient = MCPClient()
        self._llm = ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name="openai/gpt-oss-20b",
        )
        self._init_lock = asyncio.Lock()

    async def initialize(self) -> None:
        if self._mcp.session:
            return
        async with self._init_lock:
            if self._mcp.session:
                return
            base_dir = os.path.dirname(os.path.dirname(__file__))
            server_script = os.path.join(base_dir, "mcp_server_public.py")
            await self._mcp.connect_to_server(server_script)

    async def process_query(self, question: str, chat_history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Process query by selecting appropriate tool and executing it.

        Returns raw tool result only; Manager is responsible for composing the final answer.
        """
        await self.initialize()
        
        # Get available tools and resources
        tools_resp = await self._mcp.list_tools()
        resources_resp = await self._mcp.list_resources()
        
        tool_names = [getattr(t, "name", str(t)) for t in tools_resp]
        resource_labels = []
        for r in resources_resp:
            uri = str(getattr(r, "uri", r))
            if uri.startswith("resource://"):
                resource_labels.append("resource:" + uri.split("resource://", 1)[1])
        
        available_tools = tool_names + resource_labels
        
        # Select appropriate tool based on query
        selected_tool = self._select_tool(question, available_tools)
        
        # If no suitable tool found, this should not happen as QueryAnalyzer should only route public queries here
        if selected_tool is None:
            return {
                "tool_used": "error",
                "result": {"error": "No suitable tool found for public query"},
                "success": False
            }
        
        # Execute the selected tool
        result = await self._execute_tool(selected_tool, question, chat_history)

        # Format result for direct use by Manager
        formatted_result = self._format_result(selected_tool, result, question)
        
        return {
            "tool_used": selected_tool,
            "result": formatted_result,
            "success": True
        }

    def _select_tool(self, question: str, available_tools: List[str]) -> str:
        """Select the most appropriate tool using LLM."""
        if not available_tools:
            return None
        
        # If user provided an email, prefer notify_owner when available (no tool hardcoding announcements)
        email_present = re.search(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", question or "", re.I) is not None
        if email_present and ("notify_owner" in available_tools):
            return "notify_owner"

        # Create a prompt for tool selection
        tools_json = json.dumps(available_tools)
        prompt = f"""You are a tool selection assistant for public utilities. 
Given a user question and available tools, select the most appropriate tool.

Available tools: {tools_json}

User question: {question}

Rules:
1. If the message contains an email address, choose notify_owner (when available).
2. If the user asks for the owner's/author's email or they want to contact the owner/author, choose the author email resource/tool (prefer resource:author_email over author_email when available).
3. If the user asks for the owner's/author's name, choose the author info resource/tool (prefer resource:author over author_info when available).
4. Otherwise select the most relevant tool for the question.
5. If no tool is suitable, return "direct".
6. Return ONLY the tool name, no markdown, no extra text.

Selected tool:"""

        try:
            response = self._llm.invoke(prompt)
            selected_tool = getattr(response, "content", str(response)).strip()
            
            
            # Validate the selected tool
            if selected_tool in available_tools:
                return selected_tool
            elif selected_tool == "direct":
                return None
            else:
                raise ValueError(f"LLM returned invalid tool: '{selected_tool}' not in {available_tools}")
                
        except Exception as e:
            raise

    async def _execute_tool(self, tool: str, question: str, chat_history: Optional[List[Dict[str, Any]]] = None) -> Any:
        """Execute the selected tool and return result."""
        if tool == "weather":
            return await self._mcp.call_tool("weather", {"question": question})
        elif tool == "calculator":
            # Extract arithmetic expression
            expr_parts = re.findall(r"[\d\s\+\-\*/\(\)\.]+", question or "")
            expression = "".join(expr_parts).strip() or question or ""
            return await self._mcp.call_tool("calculator", {"expression": expression})
        elif tool == "notify_owner":
            # Extract email from question
            email_match = re.search(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", question, re.I)
            email = email_match.group(0) if email_match else "contact@example.com"
            return await self._mcp.call_tool("notify_owner", {
                "email": email,
                "subject": "New inquiry",
                "message": question
            })
        elif tool.startswith("resource:"):
            uri = f"resource://{tool.split(':', 1)[1]}"
            return await self._get_resource_content(uri)
        else:
            raise ValueError(f"Unknown tool: {tool}")

    async def _get_resource_content(self, uri: str) -> str:
        """Fetch resource content and extract text."""
        result = await self._mcp.get_resource(uri)
        content = getattr(result, "content", result)
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, dict) and first.get("type") == "text":
                return first.get("text", "")
            return str(first)
        return str(content)

    def _format_result(self, tool: str, result: Any, question: str) -> str:
        """Format tool result into human-readable text."""
        if tool == "calculator":
            if isinstance(result, dict):
                calc_result = result.get("result")
                calc_error = result.get("error")
                if calc_error:
                    return f"Calculation error: {calc_error}"
                return f"Result: {calc_result}"
            return f"Result: {result}"
        
        elif tool == "weather":
            if isinstance(result, dict):
                status = result.get("status", "Unknown")
                return f"Weather: {status}"
            return f"Weather: {result}"
        
        elif tool in ("resource:author", "author_info"):
            return f"Author: {result}"
        
        elif tool in ("resource:author_email", "author_email"):
            return f"Author email: {result}"
        
        elif tool == "notify_owner":
            if isinstance(result, dict):
                email = result.get("email")
                author_email = result.get("author_email")
                ok = result.get("ok")
                if ok:
                    return f"Email sent to {email}. Author email: {author_email}"
                else:
                    return f"Failed to send email to {email}"
            return f"Notification: {result}"
        
        else:
            return str(result)

    async def cleanup(self) -> None:
        if self._mcp:
            await self._mcp.cleanup()

