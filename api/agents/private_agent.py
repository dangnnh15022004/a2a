from __future__ import annotations

from typing import Any, Dict, List, Optional
import os
import json
import asyncio

from mcp_client import MCPClient
from langchain_groq import ChatGroq


class PrivateAgent:
    """Agent for private RAG search via private MCP server."""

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
            server_script = os.path.join(base_dir, "mcp_server_private.py")
            await self._mcp.connect_to_server(server_script)

    async def process_query(self, question: str, chat_history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Process query by selecting appropriate tool and executing it.

        Returns raw tool result only; Manager is responsible for composing the final answer.
        """
        await self.initialize()
        
        # Get available tools
        tools_resp = await self._mcp.list_tools()
        available_tools = [getattr(t, "name", str(t)) for t in tools_resp]
        
        # Select appropriate tool based on query
        selected_tool = self._select_tool(question, available_tools)
        
        # If no suitable tool found, this should not happen as QueryAnalyzer should only route private queries here
        if selected_tool is None:
            # This is a misclassified query - should be handled by public agent
            return {
                "tool_used": "error",
                "result": {"error": "Query misclassified as private but no private tools available"},
                "success": False
            }
        
        # Execute the selected tool
        result = await self._execute_tool(selected_tool, question, chat_history)

        return {
            "tool_used": selected_tool,
            "result": result,
            "success": True
        }

    def _select_tool(self, question: str, available_tools: List[str]) -> str:
        """Select the most appropriate tool using LLM."""
        if not available_tools:
            return None
        
        # Create a prompt for tool selection
        tools_json = json.dumps(available_tools)
        prompt = f"""You are a tool selection assistant for private knowledge management. 
Given a user question and available tools, select the most appropriate tool.

Available tools: {tools_json}

User question: {question}

Rules:
1. Select the most relevant tool for the question
2. If no tool is suitable, return "direct"
3. Return ONLY the tool name, no markdown, no extra text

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
        if tool == "vector_search":
            return await self._mcp.call_tool("vector_search", {
                "query": question,
                "chat_history": chat_history,
                "top_k": 2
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

    async def cleanup(self) -> None:
        if self._mcp:
            await self._mcp.cleanup()

