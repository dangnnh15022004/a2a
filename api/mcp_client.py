from typing import Optional, Dict, Any
import asyncio
from contextlib import AsyncExitStack
import json
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import sys


class MCPClient:
    def __init__(self):
        # Initialize session and client objects
        self.session: Optional[ClientSession] = None
        self.exit_stack = AsyncExitStack()
        self.tools = []
        self.resources = []

    # connect to the MCP server
    async def connect_to_server(self, server_script_path: str = "mcp_server.py"):
        try:
            is_python = server_script_path.endswith(".py")
            if not is_python:
                raise ValueError("Server script must be a .py file")

            server_params = StdioServerParameters(
                command=sys.executable or "python", args=[server_script_path], env=None
            )

            stdio_transport = await self.exit_stack.enter_async_context(
                stdio_client(server_params)
            )
            self.stdio, self.write = stdio_transport
            self.session = await self.exit_stack.enter_async_context(
                ClientSession(self.stdio, self.write)
            )

            await self.session.initialize()

            print("Connected to MCP server")

            # Fetch tools and resources concurrently (inline)
            tools_result, resources_result = await asyncio.gather(
                self.session.list_tools(),
                self.session.list_resources(),
            )
            self.tools = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.inputSchema,
                }
                for t in tools_result.tools
            ]
            self.resources = [str(getattr(r, "uri", r)) for r in resources_result.resources]
            print(f"Available tools: {[tool['name'] for tool in self.tools]}")
            print(f"Available resources: {self.resources}")

            return True

        except Exception as e:
            print(f"Error connecting to MCP server: {e}")
            raise

    async def get_mcp_tools(self):
        try:
            response = await self.session.list_tools()
            return response.tools
        except Exception as e:
            print(f"Error getting MCP tools: {e}")
            raise

    async def get_mcp_resources(self):
        try:
            response = await self.session.list_resources()
            return response.resources
        except Exception as e:
            print(f"Error getting MCP resources: {e}")
            raise

    async def get_resource(self, uri: str) -> Any:
        """Get a resource by URI and return its content directly."""
        if not self.session:
            raise RuntimeError("Not connected to MCP server")
        
        return await self.session.read_resource(uri)

    # call a specific tool
    async def call_tool(self, tool_name: str, args: Dict[str, Any]) -> Any:
        """Call a specific tool on the MCP server and return a simple Python object.
        Minimal unwrapping: return JSON `.data` for json parts, raw text for text parts.
        No JSON parsing or broad fallbacks here to keep behavior predictable.
        """
        if not self.session:
            raise RuntimeError("Not connected to MCP server")

        result = await self.session.call_tool(tool_name, args)
        content = result.content

        # List of content parts (return first meaningful part)
        if isinstance(content, list) and content:
            first = content[0]
            if isinstance(first, dict):
                ctype = first.get("type")
                if ctype == "json":
                    return first.get("data")
                if ctype == "text":
                    txt = first.get("text")
                    if isinstance(txt, str) and txt.lstrip().startswith(("{", "[")):
                        return json.loads(txt)
                    return txt
                return first
            if hasattr(first, "type"):
                ctype = getattr(first, "type", None)
                if ctype == "json" and hasattr(first, "data"):
                    return getattr(first, "data")
                if ctype == "text":
                    if hasattr(first, "text"):
                        txt = getattr(first, "text")
                    elif hasattr(first, "value"):
                        txt = getattr(first, "value")
                    else:
                        return first
                    if isinstance(txt, str) and txt.lstrip().startswith(("{", "[")):
                        return json.loads(txt)
                    return txt
                return first
            return first

        # Single content object
        if hasattr(content, "type"):
            ctype = getattr(content, "type", None)
            if ctype == "json" and hasattr(content, "data"):
                return getattr(content, "data")
            if ctype == "text":
                if hasattr(content, "text"):
                    txt = getattr(content, "text")
                elif hasattr(content, "value"):
                    txt = getattr(content, "value")
                else:
                    return content
                if isinstance(txt, str) and txt.lstrip().startswith(("{", "[")):
                    return json.loads(txt)
                return txt

        # Plain string or other
        if isinstance(content, str):
            if content.lstrip().startswith(("{", "[")):
                return json.loads(content)
            return content

        return content

    # cleanup
    async def cleanup(self):
        try:
            await self.exit_stack.aclose()
            print("Disconnected from MCP server")
        except Exception as e:
            print(f"Error during cleanup: {e}")
            raise