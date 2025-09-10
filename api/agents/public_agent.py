from __future__ import annotations

from typing import Any, Dict, Optional
import os

from mcp_client import MCPClient


class PublicAgent:
    """Agent for public utilities and resources via public MCP server."""

    def __init__(self) -> None:
        self._mcp: MCPClient = MCPClient()

    async def initialize(self) -> None:
        if not self._mcp.session:
            base_dir = os.path.dirname(os.path.dirname(__file__))
            server_script = os.path.join(base_dir, "mcp_server_public.py")
            await self._mcp.connect_to_server(server_script)

    async def weather(self, question: str) -> Dict[str, Any]:
        await self.initialize()
        return await self._mcp.call_tool("weather", {"question": question})

    async def calculator(self, question: str) -> Dict[str, Any]:
        await self.initialize()
        return await self._mcp.call_tool("calculator", {"question": question})

    async def notify_owner(self, email: str, subject: Optional[str] = None, message: Optional[str] = None) -> Dict[str, Any]:
        await self.initialize()
        payload: Dict[str, Any] = {"email": email}
        if subject:
            payload["subject"] = subject
        if message:
            payload["message"] = message
        return await self._mcp.call_tool("notify_owner", payload)

    async def author_info(self) -> str:
        await self.initialize()
        result = await self._mcp.get_resource("resource://author")
        content = getattr(result, "content", result)
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, dict) and first.get("type") == "text":
                return first.get("text", "")
            return str(first)
        return str(content)

    async def author_email(self) -> str:
        await self.initialize()
        result = await self._mcp.get_resource("resource://author_email")
        content = getattr(result, "content", result)
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, dict) and first.get("type") == "text":
                return first.get("text", "")
            return str(first)
        return str(content)

    async def get_resource_text(self, uri: str) -> str:
        """Fetch any resource by URI and return text content if available."""
        await self.initialize()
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


