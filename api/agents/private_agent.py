from __future__ import annotations

from typing import Any, Dict, List, Optional
import os

from mcp_client import MCPClient


class PrivateAgent:
    """Agent for private RAG search via private MCP server."""

    def __init__(self) -> None:
        self._mcp: MCPClient = MCPClient()

    async def initialize(self) -> None:
        if not self._mcp.session:
            base_dir = os.path.dirname(os.path.dirname(__file__))
            server_script = os.path.join(base_dir, "mcp_server_private.py")
            await self._mcp.connect_to_server(server_script)

    async def vector_search(self, query: str, chat_history: Optional[List[Dict[str, Any]]] = None, top_k: int = 2) -> Dict[str, Any]:
        await self.initialize()
        return await self._mcp.call_tool(
            "vector_search",
            {
                "query": query,
                "chat_history": chat_history,
                "top_k": top_k,
            },
        )

    async def cleanup(self) -> None:
        if self._mcp:
            await self._mcp.cleanup()


