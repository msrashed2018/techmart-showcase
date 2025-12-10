"""
ReAct Agent Graph

LangGraph agent using ReAct pattern with MCP tools.
"""

import os
from typing import Literal

from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from app.agent.state import AgentState
from app.agent.prompts import SYSTEM_PROMPT
from app.tools.mcp_client import get_mcp_tools

# Global state
_agent = None
_tools = []
_llm_with_tools = None


async def initialize_agent():
    """Initialize agent with MCP tools."""
    global _tools, _llm_with_tools

    # Load MCP tools
    _tools = await get_mcp_tools()
    print(f"Loaded {len(_tools)} MCP tools")

    # Create LLM with tools
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.7,
        api_key=os.getenv("OPENAI_API_KEY"),
    )
    _llm_with_tools = llm.bind_tools(_tools)


async def call_model(state: AgentState) -> dict:
    """Call the LLM with tools bound."""
    global _llm_with_tools

    if _llm_with_tools is None:
        await initialize_agent()

    messages = list(state["messages"])

    # Add system prompt if not present
    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

    response = await _llm_with_tools.ainvoke(messages)
    return {"messages": [response]}


def should_continue(state: AgentState) -> Literal["tools", "end"]:
    """Determine whether to continue to tools or end."""
    messages = state["messages"]
    last_message = messages[-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return "end"


async def build_agent() -> StateGraph:
    """Build the ReAct agent graph."""
    global _tools

    # Initialize tools if not done
    if not _tools:
        await initialize_agent()

    # Create graph
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(_tools))

    # Set entry point
    graph.set_entry_point("agent")

    # Add edges
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "end": END},
    )
    graph.add_edge("tools", "agent")

    return graph.compile()


async def get_agent() -> StateGraph:
    """Get or create the agent singleton."""
    global _agent

    if _agent is None:
        _agent = await build_agent()
    return _agent
