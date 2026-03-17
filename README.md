# 🛒 AI Shopping Assistant

> Conversational AI agent for a grocery e-commerce platform. Customers can search for products in natural language, manage their cart, request support, and get escalated to a human agent when needed — all within a single chat interface.

---

## 📌 The Problem

E-commerce customer service relies heavily on human agents for repetitive queries: "Do you have gluten-free pasta?", "Add bananas to my cart", "I want a refund." This project replaces that first layer with an intelligent conversational agent that understands natural language, maintains context across turns, and knows when to hand off to a human.

**Dataset:** 49,000+ real grocery products with departments, aisles, and pricing. Historical order data for personalisation.

---

## 🏗️ Architecture

```
User message
     │
     ▼
LangGraph Orchestrator
     │
     ├──► Structured Search (SQL-style filtering — precise queries)
     │
     ├──► Semantic Search (ChromaDB + HuggingFace embeddings — natural language)
     │
     ├──► Cart Manager (add, remove, view, checkout)
     │
     └──► Human Escalation (refunds, defective products, complex issues)
```

**Hybrid retrieval:** The agent combines structured filtering (exact product lookups) with semantic vector search (understanding "healthy breakfast options" → relevant products). Both run over the same product catalog.

---

## ✨ Features

- **Natural language product search** — understands queries like "something for a quick breakfast" and returns relevant results
- **Multi-turn context** — remembers conversation history across multiple exchanges within a session
- **Cart management** — add, remove, view cart, and proceed to checkout via chat
- **Smart escalation** — detects when a request requires human intervention (refunds, defective items) and routes accordingly
- **Streamlit web interface** — chat UI with real-time responses
- **Full test suite** — unit and integration tests with Pytest

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | OpenAI GPT (via API) |
| Orchestration | LangGraph |
| LLM Integration | LangChain |
| Vector DB | ChromaDB |
| Embeddings | HuggingFace |
| Data processing | Pandas, Pydantic |
| Web interface | Streamlit |
| Testing | Pytest |
| Language | Python 3.10+ |

---

## 🚀 Getting Started

### Requirements

- Python 3.10+
- OpenAI API Key

### Installation

```bash
git clone https://github.com/LautaroSantos8/ai-shopping-assistant
cd ai-shopping-assistant

pip install -r requirements.txt

export OPENAI_API_KEY="your-api-key-here"
```

### Build the vector database (required before first run)

```bash
# See ASSIGNMENT.md for detailed instructions
python build_vector_db.py
```

### Run

```bash
# Web interface
streamlit run app.py

# Quick test from Python
from src.conversation_runner import run_single_turn
result = run_single_turn("Hi, I need some bananas", "session-001")
print(result)
```

### Tests

```bash
pytest tests/
```

---

## 📁 Project Structure

```
ai-shopping-assistant/
├── src/
│   ├── conversation_runner.py   # Entry point for single/multi-turn conversations
│   ├── agent/                   # LangGraph agent definition
│   ├── tools/                   # Search, cart, escalation tools
│   └── retrieval/               # ChromaDB + HuggingFace retrieval
├── tests/                       # Unit + integration tests
├── app.py                       # Streamlit web interface
├── build_vector_db.py           # ChromaDB ingestion script
└── requirements.txt
```

---

## 💡 Key Technical Decisions

**Hybrid retrieval:** Semantic search alone fails on exact product queries ("product ID 12345"). Structured filtering alone misses intent-based queries ("something healthy for kids"). Combining both covers the full range of customer needs.

**LangGraph for orchestration:** Enables explicit control flow between tools (search → cart → escalation) with persistent state across conversation turns — more reliable than a single prompt-based agent for multi-step workflows.

**Human escalation logic:** The agent classifies intent before acting. Requests involving refunds, defective products, or account issues trigger escalation immediately, avoiding bad automated responses on sensitive topics.

---

## 👤 Author

**Lautaro Santos Da Silveira**
[LinkedIn](https://www.linkedin.com/in/lautaro-santos-da-silveira-2a0852201/) · [GitHub](https://github.com/LautaroSantos8)
