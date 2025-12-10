"""
MCP Client for Streamable HTTP

Connects to external MCP server and converts tools to LangChain format.
"""

import os
import asyncio
from typing import Any

from langchain_core.tools import StructuredTool
from mcp.client.streamable_http import streamablehttp_client
from mcp import ClientSession
from pydantic import BaseModel, Field, create_model

MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "https://vipfapwm3x.us-east-1.awsapprunner.com/mcp")

# Cache for tools
_mcp_tools: list[StructuredTool] = []
_tools_loaded = False


def _create_pydantic_model(name: str, schema: dict) -> type[BaseModel]:
    """Create a Pydantic model from JSON schema."""
    fields = {}
    properties = schema.get("properties", {})
    required = schema.get("required", [])

    for prop_name, prop_def in properties.items():
        # Determine type
        prop_type = str  # default
        if "type" in prop_def:
            type_map = {
                "string": str,
                "integer": int,
                "number": float,
                "boolean": bool,
                "array": list,
                "object": dict,
            }
            prop_type = type_map.get(prop_def["type"], str)
        elif "anyOf" in prop_def:
            # Handle optional types
            for t in prop_def["anyOf"]:
                if t.get("type") != "null":
                    type_map = {"string": str, "integer": int, "number": float, "boolean": bool}
                    prop_type = type_map.get(t.get("type"), str)
                    break

        # Determine if optional
        is_required = prop_name in required
        description = prop_def.get("title", prop_name)

        if is_required:
            fields[prop_name] = (prop_type, Field(description=description))
        else:
            fields[prop_name] = (prop_type | None, Field(default=None, description=description))

    return create_model(f"{name}Args", **fields)


async def _call_mcp_tool(tool_name: str, **kwargs: Any) -> str:
    """Execute an MCP tool and return the result."""
    # Filter out None values
    arguments = {k: v for k, v in kwargs.items() if v is not None}

    async with streamablehttp_client(MCP_SERVER_URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments)

            if result.content:
                text_parts = []
                for content in result.content:
                    if hasattr(content, "text"):
                        text_parts.append(content.text)
                return "\n".join(text_parts) if text_parts else str(result)
            return str(result)


def _make_tool_func(tool_name: str):
    """Create a tool function for the given tool name."""
    def tool_func(**kwargs: Any) -> str:
        return asyncio.run(_call_mcp_tool(tool_name, **kwargs))
    return tool_func


async def get_mcp_tools() -> list[StructuredTool]:
    """
    Get all tools from MCP server as LangChain StructuredTools.

    Returns:
        List of StructuredTool instances
    """
    global _mcp_tools, _tools_loaded

    if _tools_loaded:
        return _mcp_tools

    async with streamablehttp_client(MCP_SERVER_URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools_response = await session.list_tools()

            _mcp_tools = []
            for tool in tools_response.tools:
                # Create Pydantic model for args
                args_schema = None
                if tool.inputSchema and "properties" in tool.inputSchema:
                    args_schema = _create_pydantic_model(tool.name, tool.inputSchema)

                # Create the tool
                structured_tool = StructuredTool(
                    name=tool.name,
                    description=tool.description or f"Tool: {tool.name}",
                    func=_make_tool_func(tool.name),
                    args_schema=args_schema,
                )
                _mcp_tools.append(structured_tool)

            _tools_loaded = True
            return _mcp_tools


async def call_mcp_tool(tool_name: str, arguments: dict) -> str:
    """Public interface to call an MCP tool."""
    return await _call_mcp_tool(tool_name, **arguments)
