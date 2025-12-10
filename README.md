---
title: TechMart Customer Support
emoji: 🛒
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
---

# TechMart Customer Support Chatbot

AI-powered customer support agent for TechMart, built with **LangGraph** and **MCP** (Model Context Protocol).

## Features

- 🔍 **Product Search**: Browse and search computer products
- 📦 **Order Management**: View order history and place new orders
- 🔐 **Customer Verification**: Secure PIN-based authentication
- 🤖 **ReAct Agent**: Intelligent tool-calling with GPT-4o-mini

## Architecture

```
Gradio UI → LangGraph ReAct Agent → MCP Client → External MCP Server
```

## Test Customers

| Email | PIN |
|-------|-----|
| donaldgarcia@example.net | 7912 |
| michellejames@example.com | 1520 |

## Built With

- LangGraph (ReAct pattern)
- LangChain + OpenAI
- MCP (Model Context Protocol)
- Gradio
