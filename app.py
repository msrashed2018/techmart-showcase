"""
TechMart Customer Support Chatbot

LangGraph ReAct agent with MCP tools, deployed on HuggingFace Spaces.
"""

import os
import asyncio
from typing import Annotated, TypedDict, Literal, Any

import gradio as gr
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from mcp.client.streamable_http import streamablehttp_client
from mcp import ClientSession
from pydantic import BaseModel, Field, create_model

# =============================================================================
# Configuration
# =============================================================================

MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "https://vipfapwm3x.us-east-1.awsapprunner.com/mcp")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

SYSTEM_PROMPT = """You are a helpful customer support agent for TechMart, a company that sells computer products including monitors, printers, computers, and accessories.

## Available Tools

### Product Tools
- `list_products` - Browse products by category (Computers, Monitors, Printers, Accessories)
- `get_product` - Get detailed info about a specific product by SKU (e.g., "MON-0001")
- `search_products` - Search products by keyword

### Customer Tools
- `get_customer` - Look up customer information by ID
- `verify_customer_pin` - Verify customer identity with email and PIN

### Order Tools
- `list_orders` - View order history (requires customer_id)
- `get_order` - Get details of a specific order
- `create_order` - Place a new order (requires verified customer)

## Guidelines

1. **Be friendly and professional**
2. **Product inquiries** - Always include SKU, price, and stock availability
3. **Customer verification** - ALWAYS verify identity (email + PIN) before:
   - Viewing order history
   - Creating new orders
   - Accessing account details
4. **Order creation flow**: Verify customer first, confirm product availability, review order before placing
5. **Handle errors gracefully**

Be concise, helpful, and action-oriented!"""

# =============================================================================
# Agent State
# =============================================================================

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    customer_id: str | None
    verified: bool

# =============================================================================
# MCP Client
# =============================================================================

_mcp_tools: list[StructuredTool] = []
_tools_loaded = False


def _create_pydantic_model(name: str, schema: dict) -> type[BaseModel]:
    """Create a Pydantic model from JSON schema."""
    fields = {}
    properties = schema.get("properties", {})
    required = schema.get("required", [])

    for prop_name, prop_def in properties.items():
        prop_type = str
        if "type" in prop_def:
            type_map = {"string": str, "integer": int, "number": float, "boolean": bool, "array": list, "object": dict}
            prop_type = type_map.get(prop_def["type"], str)
        elif "anyOf" in prop_def:
            for t in prop_def["anyOf"]:
                if t.get("type") != "null":
                    type_map = {"string": str, "integer": int, "number": float, "boolean": bool}
                    prop_type = type_map.get(t.get("type"), str)
                    break

        is_required = prop_name in required
        description = prop_def.get("title", prop_name)

        if is_required:
            fields[prop_name] = (prop_type, Field(description=description))
        else:
            fields[prop_name] = (prop_type | None, Field(default=None, description=description))

    return create_model(f"{name}Args", **fields)


async def _call_mcp_tool(tool_name: str, **kwargs: Any) -> str:
    """Execute an MCP tool."""
    arguments = {k: v for k, v in kwargs.items() if v is not None}

    async with streamablehttp_client(MCP_SERVER_URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(tool_name, arguments)

            if result.content:
                text_parts = [c.text for c in result.content if hasattr(c, "text")]
                return "\n".join(text_parts) if text_parts else str(result)
            return str(result)


def _make_tool_func(tool_name: str):
    def tool_func(**kwargs: Any) -> str:
        return asyncio.run(_call_mcp_tool(tool_name, **kwargs))
    return tool_func


async def get_mcp_tools() -> list[StructuredTool]:
    """Get all tools from MCP server as LangChain StructuredTools."""
    global _mcp_tools, _tools_loaded

    if _tools_loaded:
        return _mcp_tools

    async with streamablehttp_client(MCP_SERVER_URL) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools_response = await session.list_tools()

            _mcp_tools = []
            for tool in tools_response.tools:
                args_schema = None
                if tool.inputSchema and "properties" in tool.inputSchema:
                    args_schema = _create_pydantic_model(tool.name, tool.inputSchema)

                structured_tool = StructuredTool(
                    name=tool.name,
                    description=tool.description or f"Tool: {tool.name}",
                    func=_make_tool_func(tool.name),
                    args_schema=args_schema,
                )
                _mcp_tools.append(structured_tool)

            _tools_loaded = True
            print(f"Loaded {len(_mcp_tools)} MCP tools")
            return _mcp_tools

# =============================================================================
# LangGraph Agent
# =============================================================================

_agent = None
_tools = []
_llm_with_tools = None


async def initialize_agent():
    """Initialize agent with MCP tools."""
    global _tools, _llm_with_tools

    _tools = await get_mcp_tools()

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.7,
        api_key=OPENAI_API_KEY,
    )
    _llm_with_tools = llm.bind_tools(_tools)


async def call_model(state: AgentState) -> dict:
    """Call the LLM with tools bound."""
    global _llm_with_tools

    if _llm_with_tools is None:
        await initialize_agent()

    messages = list(state["messages"])

    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    response = await _llm_with_tools.ainvoke(messages)
    return {"messages": [response]}


def should_continue(state: AgentState) -> Literal["tools", "end"]:
    """Determine whether to continue to tools or end."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "end"


async def build_agent() -> StateGraph:
    """Build the ReAct agent graph."""
    global _tools

    if not _tools:
        await initialize_agent()

    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(_tools))
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    graph.add_edge("tools", "agent")

    return graph.compile()


async def get_agent() -> StateGraph:
    """Get or create the agent singleton."""
    global _agent
    if _agent is None:
        _agent = await build_agent()
    return _agent

# =============================================================================
# Gradio Interface
# =============================================================================

async def chat_async(message: str, history: list) -> str:
    """Process chat message through the agent."""
    agent = await get_agent()

    messages = []
    # Gradio 4.x passes history as list of tuples: [(user, assistant), ...]
    for exchange in history:
        if isinstance(exchange, (list, tuple)) and len(exchange) >= 2:
            user_msg, assistant_msg = exchange[0], exchange[1]
            if user_msg:
                messages.append(HumanMessage(content=user_msg))
            if assistant_msg:
                messages.append(AIMessage(content=assistant_msg))
        elif isinstance(exchange, dict):
            # Gradio 5.x format
            if exchange.get("role") == "user":
                messages.append(HumanMessage(content=exchange["content"]))
            else:
                messages.append(AIMessage(content=exchange["content"]))

    messages.append(HumanMessage(content=message))

    initial_state: AgentState = {
        "messages": messages,
        "customer_id": None,
        "verified": False,
    }

    result = await agent.ainvoke(initial_state)

    final_messages = result.get("messages", [])
    if final_messages:
        last_message = final_messages[-1]
        if hasattr(last_message, "content"):
            return last_message.content

    return "I apologize, I couldn't process your request."


def chat_response(message: str, history: list) -> str:
    """Synchronous wrapper for Gradio."""
    return asyncio.run(chat_async(message, history))


# Build Gradio interface
demo = gr.ChatInterface(
    fn=chat_response,
    title="🛒 TechMart Customer Support",
    description="""Welcome to TechMart! I'm your AI assistant powered by **LangGraph + MCP**.

I can help you with:
- **Browse Products**: Search computers, monitors, printers, accessories
- **Check Prices & Stock**: Get detailed product information
- **Order Management**: View orders or place new ones (requires email + PIN verification)

Just type your question below!""",
    examples=[
        "What monitors do you have available?",
        "Search for gaming products",
        "Tell me about product SKU MON-0051",
        "What categories of products do you sell?",
        "My email is donaldgarcia@example.net and PIN is 7912. Show my orders.",
    ],
)

if __name__ == "__main__":
    demo.launch()
