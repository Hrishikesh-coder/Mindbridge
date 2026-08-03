# MindBridge 🧠🌉

MindBridge is an advanced, AI-powered emotional support conversational system. It is designed to provide empathetic, context-aware responses while actively monitoring for potential crisis situations in real-time.

## Key Features

*   **Multi-Stage Reasoning Pipeline:** Incorporates emotion detection, context retrieval, response generation, and validation for safe and accurate conversations.
*   **Sub-1200ms Latency:** Highly optimized asynchronous pipeline ensuring real-time conversational flow without noticeable lag.
*   **Dual-Database Memory System:** 
    *   **Qdrant (Vector Database):** Provides fast semantic search over unstructured conversation history.
    *   **Neo4j (Graph Database):** Models complex entity relationships to track hard facts and structured memory.
*   **NLI-based Fact-Grounding:** Uses Natural Language Inference to cross-check AI responses against known facts, preventing hallucinations.
*   **Real-time Crisis Detection:** A high-priority classifier that bypasses standard generation to instantly provide professional helpline resources when severe distress or self-harm is detected.

## Tech Stack

*   **Backend:** Python, FastAPI (for async I/O performance)
*   **Frontend:** React (for a dynamic, component-driven chat interface)
*   **Vector DB:** Qdrant (Open-source, Rust-based similarity search)
*   **Graph DB:** Neo4j (Relationship traversal)
*   **AI/ML:** Various models for LLM generation, NLI verification, and fast emotion/crisis classification.

## Project Structure

*   `/frontend` - React application for the chat interface.
*   `/pipeline` - Core logic for the multi-stage reasoning pipeline.
*   `/memory` - Integrations for Qdrant and Neo4j databases.
*   `/models` - LLM clients and specialized ML models.
*   `/api_bridge.py` - FastAPI entry point.

## Getting Started

*(Instructions for local setup, environment variables, and starting the servers will go here)*
