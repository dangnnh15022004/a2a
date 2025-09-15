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
        self._tools: List[str] = []
        self._tool_desc: Dict[str, str] = {}
        self._resources: List[str] = []
        self._resource_desc: Dict[str, str] = {}
        self._discovered = False

    async def initialize(self) -> None:
        if self._mcp.session and self._discovered:
            return
        async with self._init_lock:
            if self._mcp.session and self._discovered:
                return
            
            # Connect to MCP server if not connected
            if not self._mcp.session:
                base_dir = os.path.dirname(os.path.dirname(__file__))
                server_script = os.path.join(base_dir, "mcp_server_public.py")
                await self._mcp.connect_to_server(server_script)
            
            # Discover tools and resources once
            if not self._discovered:
                tools_resp = await self._mcp.list_tools()
                resources_resp = await self._mcp.list_resources()

                # Collect tool names and short descriptions
                self._tools = []
                self._tool_desc = {}
                for t in tools_resp:
                    name = getattr(t, "name", str(t))
                    desc = getattr(t, "description", "") or ""
                    self._tools.append(name)
                    self._tool_desc[name] = desc

                # Collect resources (resource:// -> resource:)
                self._resources = []
                self._resource_desc = {}
                for r in resources_resp:
                    uri = str(getattr(r, "uri", r))
                    desc = getattr(r, "description", "") or ""
                    if uri.startswith("resource://"):
                        key = "resource:" + uri.split("resource://", 1)[1]
                        self._resources.append(key)
                        self._resource_desc[key] = desc

                self._discovered = True

    async def process_query(self, question: str, chat_history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Process query by selecting appropriate tool and executing it.

        Returns raw tool result only; Manager is responsible for composing the final answer.
        """
        await self.initialize()
        
        # Use tools and resources
        available_tools = self._tools + self._resources
        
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

        # Use LLM to generate human-readable answer
        answer_text = self._generate_answer(selected_tool, result, question)
        
        return {
            "tool_used": selected_tool,
            "result": answer_text,
            "success": True
        }

    def _select_tool(self, question: str, available_tools: List[str]) -> str:
        """Select the most appropriate tool using LLM."""
        if not available_tools:
            return None
        
        # Create a prompt for tool selection (generic, not hardcoded to specific intents)
        tools_json = json.dumps(available_tools)
        desc_map = {**self._tool_desc, **self._resource_desc}
        desc_json = json.dumps(desc_map, ensure_ascii=False)
        prompt = f"""You are a tool selection assistant for public utilities.
Given a user question and available tools, select the single most relevant tool.

Available tools: {tools_json}
Tool descriptions: {desc_json}

User question: {question}

Rules:
1. Select the most relevant tool for the user's intent.
2. If none of the tools are suitable, return "direct".
3. Return ONLY the tool name, no markdown, no extra text.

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
        elif tool == "get_user_email":
            # Extract email from question
            email_match = re.search(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", question, re.I)
            email = email_match.group(0) if email_match else "contact@example.com"
            return await self._mcp.call_tool("get_user_email", {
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

    def _generate_answer(self, tool: str, result: Any, question: str) -> str:
        """Generate human-readable answer using LLM."""
        # Create context from tool result
        if tool == "calculator":
            if isinstance(result, dict):
                calc_result = result.get("result")
                calc_error = result.get("error")
                if calc_error:
                    context = f"Calculation error: {calc_error}"
                else:
                    context = f"Calculation result: {calc_result}"
            else:
                context = f"Calculation result: {result}"
        
        elif tool == "weather":
            if isinstance(result, dict):
                status = result.get("status", "Unknown")
                context = f"Weather status: {status}"
            else:
                context = f"Weather: {result}"
        
        elif tool in ("resource:author_name", "author_info"):
            context = f"Author information: {result}"
        
        elif tool in ("resource:author_email", "author_email"):
            context = f"Author email: {result}"
        
        elif tool == "get_user_email":
            if isinstance(result, dict):
                email = result.get("email")
                author_email = result.get("author_email")
                ok = result.get("ok")
                if ok:
                    context = f"Email sent to {email}. Author email: {author_email}"
                else:
                    context = f"Failed to send email to {email}"
            else:
                context = f"Notification result: {result}"
        
        else:
            context = str(result)
        
        # Use LLM to generate natural answer
        prompt = f"""You are a helpful assistant. Answer the user's question using the provided information.

Question: {question}
Information: {context}

Respond in ONE short sentence. Be natural and conversational.

Answer:"""
        
        response = self._llm.invoke(prompt)
        answer = getattr(response, "content", str(response))
        return str(answer).strip()

    async def cleanup(self) -> None:
        if self._mcp:
            await self._mcp.cleanup()

