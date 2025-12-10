"""
TechMart Customer Support Chatbot

Gradio UI for the LangGraph ReAct agent.
"""

import os
import asyncio

from dotenv import load_dotenv
load_dotenv()

import gradio as gr
from langchain_core.messages import HumanMessage, AIMessage

from app.agent.graph import get_agent
from app.agent.state import AgentState


async def chat_async(message: str, history: list[dict]) -> str:
    """Process chat message through the agent."""
    agent = await get_agent()

    # Convert history to LangChain messages
    messages = []
    for msg in history:
        if msg["role"] == "user":
            messages.append(HumanMessage(content=msg["content"]))
        else:
            messages.append(AIMessage(content=msg["content"]))

    # Add current message
    messages.append(HumanMessage(content=message))

    # Create initial state
    initial_state: AgentState = {
        "messages": messages,
        "customer_id": None,
        "verified": False,
    }

    # Run agent
    result = await agent.ainvoke(initial_state)

    # Extract response
    final_messages = result.get("messages", [])
    if final_messages:
        last_message = final_messages[-1]
        if hasattr(last_message, "content"):
            return last_message.content

    return "I apologize, I couldn't process your request."


def chat_response(message: str, history: list[dict]) -> str:
    """Synchronous wrapper for Gradio."""
    return asyncio.run(chat_async(message, history))


# Build Gradio interface
demo = gr.ChatInterface(
    fn=chat_response,
    title="TechMart Customer Support",
    description="""Welcome to TechMart! I can help you with:
- **Browse Products**: Search our catalog of computers, monitors, printers, and accessories
- **Check Prices & Availability**: Get detailed product information
- **Order Management**: View your orders or place new ones (requires verification)

Just type your question below!""",
    examples=[
        "What monitors do you have available?",
        "Search for gaming products",
        "Tell me about product SKU MON-0051",
        "What categories of products do you sell?",
    ],
)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
