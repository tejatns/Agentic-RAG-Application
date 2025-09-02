# 📄 Agentic RAG Application

This is a full-stack Retrieval-Augmented Generation (RAG) application that allows users to chat with their PDF documents. It's built with Python, Streamlit, and LangChain, featuring a sophisticated AI agent that can use multiple tools and switch between local and cloud-based language models.



## ✨ Features

* **PDF Document Upload**: Ingest multiple PDF files to create a custom knowledge base.
* **Conversational AI Agent**: Chat with your documents in a natural, conversational way.
* **Hybrid Search**: Combines dense (semantic) and sparse (BM25 keyword) search for more accurate and relevant answers.
* **Multi-Tool Capability**: The agent can use a document retriever and an optional web search tool (DuckDuckGo) for up-to-date information.
* **Dynamic Model Switching**: Easily toggle between a local LLM (via Ollama) and a cloud-based LLM (via OpenRouter) from the UI.
* **Persistent Vector Storage**: Uses **Supabase** (PostgreSQL) to store document embeddings, so your knowledge base is saved between sessions.

---
## 🛠️ Tech Stack

* **Backend & Orchestration**: Python, LangChain (LCEL)
* **Frontend**: Streamlit
* **Vector Database**: Supabase (PostgreSQL)
* **Local AI Models**: Ollama (`mxbai-embed-large`, `llama3.2:3b`)
* **Cloud AI Models**: OpenRouter (e.g., `GPT-4.1-Nano`)
* **Dependencies**: PyPDF, python-dotenv, rank_bm25, duckduckgo-search

---
## 🚀 Getting Started

Follow these steps to set up and run the project locally.

### 1. Prerequisites

* Python 3.9+
* [Ollama](https://ollama.com/) installed and running for local models.

### 2. Clone the Repository

```bash
git clone [https://github.com/tejatns/Agentic-RAG-Application.git](https://github.com/tejatns/Agentic-RAG-Application.git)
cd Agentic-RAG-Application
```

### 3. Install Dependencies

Install all the required Python packages from the `requirements.txt` file.

```bash
pip install -r requirements.txt
```

### 4. Pull Local Models

Pull the default local models using Ollama.

```bash
ollama pull mxbai-embed-large
ollama pull llama3.2:3b
```

### 5. Set Up Environment Variables

Create a file named `.env` in the root of the project directory and add the following variables.

```env
# --- Local Models (Ollama) ---
EMBEDDING_MODEL="mxbai-embed-large"
CHAT_MODEL="llama3.1"

# --- Cloud Models (OpenRouter) ---
OPENROUTER_API_KEY="YOUR_OPENROUTER_API_KEY"
CLOUD_LLM="openai/gpt-4.1-nano" # Or any other model from OpenRouter

# --- Supabase ---
SUPABASE_URL="YOUR_SUPABASE_URL"
SUPABASE_KEY="YOUR_SUPABASE_ANON_KEY"
SUPABASE_TABLE="documents" # Or your preferred table name
SUPABASE_FUNCTION="match_documents" # This is the standard Supabase function
```

### 6. Run the Application

Launch the Streamlit app from your terminal.

```bash
streamlit run app.py
```

The application should now be running in your web browser!

---
## ⚙️ How to Use

1.  **Upload PDFs**: Use the sidebar to upload one or more PDF documents.
2.  **Process Documents**: Click the "Process Documents" button to embed them and store them in your Supabase database.
3.  **Select a Model**: Use the toggle in the sidebar to switch between the local Ollama model and the cloud-based OpenRouter model.
4.  **Enable Web Search**: Use the toggle to give the agent the ability to search the web if it can't find an answer in your documents.
5.  **Start Chatting**: Ask questions in the chat input at the bottom of the page.