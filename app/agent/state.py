"""
Agent State Definition

TypedDict for LangGraph agent state using MessagesState pattern.
"""

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    State for the ReAct customer support agent.

    Attributes:
        messages: Conversation history (managed by LangGraph)
        customer_id: Verified customer UUID (after PIN verification)
        verified: Whether customer identity has been verified
    """

    messages: Annotated[list[BaseMessage], add_messages]
    customer_id: str | None
    verified: bool
