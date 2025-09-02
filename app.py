# =================================================================
# 1. IMPORTS & SETUP
# =================================================================
import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import SupabaseVectorStore
from supabase import create_client
from langchain_ollama import OllamaEmbeddings
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  
from langchain.tools import tool 
from langchain.tools.render import render_text_description_and_args 
from langchain.agents.output_parsers import JSONAgentOutputParser 
from langchain.agents import AgentExecutor 
from langchain.memory import ConversationBufferMemory 
from langchain_core.runnables import RunnablePassthrough 
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents.format_scratchpad import format_log_to_str
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

# Load environment variables from .env file
load_dotenv()

# =================================================================
# 2. CORE FUNCTIONS (PDF Processing & Vector Store)
# =================================================================
embeddings = OllamaEmbeddings(model=os.getenv("EMBEDDING_MODEL"))
def process_and_ingest_pdfs(uploaded_files):
    """ Creates a new, unique database, ingests PDFs, and cleans up old databases. """

    docs = []
    for file in uploaded_files:
        temp_filepath = os.path.join(".", file.name)
        with open(temp_filepath, "wb") as f:
            f.write(file.getbuffer())

        loader = PyPDFLoader(temp_filepath)
        docs.extend(loader.load())
        os.remove(temp_filepath)

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=40)
    chunks = text_splitter.split_documents(docs)

    st.info("Embedding chunks and creating the vector store...")
    supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
    SupabaseVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        client=supabase,
        table_name=os.getenv("SUPABASE_TABLE"),
        query_name=os.getenv("SUPABASE_FUNCTION"),
    )

    st.success("✅ Database created successfully!")
    return chunks


# =================================================================
# 3. STREAMLIT UI (Sidebar for Uploading)
# =================================================================
st.set_page_config(page_title="Agentic RAG with PDFs", page_icon="📄")
st.header("📄 Agentic RAG with PDF Upload")

with st.sidebar:
    st.subheader("Upload Your Documents")
    st.write("Upload PDFs to create a new knowledge base. This will replace the current one.")
    uploaded_files = st.file_uploader(
        "Choose PDF files", type="pdf", accept_multiple_files=True
    )
    if st.button("Process Documents"):
        if uploaded_files:
            with st.spinner("Processing documents..."):
                chunks = process_and_ingest_pdfs(uploaded_files)   
                st.session_state["chunks"] = chunks                
            st.rerun()
        else:
            st.warning("Please upload at least one PDF file.")

    # Toggle for model selection
    st.divider()
    st.subheader("Model Selection")
    use_online_model = st.toggle(
        "Use Online Model (OpenRouter)",
        value=False,
        help="Switch to a cloud-based model for potentially higher accuracy."
    )
    # Toggle for optional web search
    use_web_search = st.toggle(
        "Enable Web Search (DuckDuckGo)",
        value=False,
        help="Allow the agent to search the web if Supabase docs are insufficient."
    )


# =================================================================
# 4. AGENT & CHAT LOGIC
# =================================================================


# Conditional LLM initialization based on the toggle
if use_online_model:
    st.sidebar.info("Using Online Model: OpenAI via OpenRouter")
    llm = ChatOpenAI(
        model_name=os.getenv("CLOUD_LLM"),  
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        temperature=0,
        max_tokens=500,
        # Optional headers
        default_headers={
            "HTTP-Referer": "http://localhost",  # Replace with your actual site URL
            "X-Title": "Agentic RAG PDF Chat",  # Replace with your site name
        }
    )
else:
    st.sidebar.info("Using Local Model: Ollama")
    llm = ChatOllama(
        model=os.getenv("CHAT_MODEL"),
        temperature=0,
        stop=["Observation:"]
    )


supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
vector_store = SupabaseVectorStore(
    
    embedding=embeddings,
    client=supabase,
    table_name=os.getenv("SUPABASE_TABLE"),
    query_name=os.getenv("SUPABASE_FUNCTION"),
)


# --- Build BM25 retriever from Supabase documents ---
try:
    docs = vector_store.similarity_search("placeholder", k=10)  # fetch some docs (adjust k as needed)
    if docs:
        bm25 = BM25Retriever.from_documents(docs)
    else:
        st.warning("No documents found in Supabase for BM25 retriever.")
        bm25 = None
except Exception as e:
    st.error(f"BM25 initialization failed: {e}")
    bm25 = None

# Dense retriever (suupabase)
dense = vector_store.as_retriever(search_kwargs={"k": 4})

# Combine them
if bm25:
    retriever = EnsembleRetriever(
        retrievers=[bm25, dense],
        weights=[0.2, 0.8]   # adjust balance
    )
else:
    retriever = dense   # fallback if bm25 not built   

@tool
def information(question: str):
    """Get context from the uploaded PDFs with semantic similarity and sparse search match with the input (as tool input ,just pass only the string you want to check in the pdf for).
    Try to pass keywords regarding the users query or patial statements that the answer might contain, based on chat history , intermediate steps in scratchpad .
    Based on previous calls and input for this tool (information) try passing semantically different keywords or input related to user query"""
    # Return documents (LangChain AgentExecutor will display observation in verbose)
    return retriever.invoke(question)

extra_tool_instructions=""
if use_web_search:
    extra_tool_instructions = '- Use "web_search" to query DuckDuckGo when the answer is not in Supabase.'
    @tool
    def web_search(query: str):
        """Search the web using DuckDuckGo when Supabase database has no relevant info."""
        search = DuckDuckGoSearchRun()
        return search.run(query) 

    tools = [information, web_search]
else:
    tools = [information]

#  Define system + human prompts
system_prompt = """Respond to the human as helpfully and accurately as possible. ANSWER MUST BE FROM UPLOADED DATABASE WHICH YOU CAN ACCESS WITH THE INFORMATION TOOL OR FROM THE CHAT HISTORY.{extra_tool_instructions} You have access to the following tools: {tools}
Use a json blob to specify a tool by providing an action key (tool name) and an action_input key (tool input), for tool input Do NOT wrap the string in objects or add type metadata.
for that tool input try to rephrase the user question based on chat history and subsequent steps , you can pass possible words in the expected answer too .
Valid "action" values: "Final Answer" or {tool_names}
Provide only ONE action per $JSON_BLOB, as shown:"
```
{{
"action": $TOOL_NAME,
"action_input": $INPUT
}}
```
Follow this format:
Question: input question to answer
Thought: consider previous and subsequent steps
Action:
```
$JSON_BLOB
```
Observation: action result
... (repeat Thought/Action/Observation N times)
Thought: information acquired from observations or chat history is enough and relavent to answer users question
Action:
```
{{
"action": "Final Answer",
"action_input": "Final response to human"
}}
Begin! Reminder to ALWAYS respond with a valid json blob of a single action.
Respond directly if appropriate. Format is Action:```$JSON_BLOB```then Observation"""

human_prompt = """{input}
{agent_scratchpad}
(reminder to always respond in a JSON blob)"""

# Compose structured chat prompt: system + (optional) history + human
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        MessagesPlaceholder("chat_history", optional=True),
        ("human", human_prompt),
    ]
)

# Partial prompt injection with tool names + rendered descriptions
prompt = prompt.partial(
    tools=render_text_description_and_args(list(tools)),
    tool_names=", ".join([t.name for t in tools] + ["Final Answer"]),
    extra_tool_instructions=extra_tool_instructions
)

class FilteredMemory(ConversationBufferMemory):
    def add_message(self, message, **kwargs):
        """
        Only store messages that are either:
        - From human
        - Final Answer from the agent
        Ignore tool calls or intermediate actions.
        """
        if message.type == "human":
            super().add_message(message, **kwargs)
        elif message.type == "ai":
            # Only store AI messages if they are Final Answer
            if kwargs.get("is_final_answer", False):
                super().add_message(message, **kwargs)
        # Else: ignore tool action inputs

if "memory" not in st.session_state:
    st.session_state.memory = FilteredMemory(memory_key="chat_history", return_messages=True)
chain = (
    RunnablePassthrough.assign(
        agent_scratchpad=lambda x: format_log_to_str(x["intermediate_steps"])
    )
    | prompt
    | llm
    | JSONAgentOutputParser()
)

# AgentExecutor with our tool, memory, and verbose so we can see steps
agent_executor = AgentExecutor(
    agent=chain,
    tools=tools,
    handle_parsing_errors=True,
    verbose=True,
    memory=st.session_state.memory,
)

# --- Chat History UI  ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    role = "user" if isinstance(message, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(message.content)

# --- Chat Input ---
if user_question := st.chat_input("Ask a question..."):
    st.session_state.messages.append(HumanMessage(content=user_question))
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("🧠 Thinking..."):
            result = agent_executor.invoke(
                {"input": user_question},
                tags={"is_final_answer": True}  # <-- marking this response as final answer
            )
            ai_message = result["output"] if isinstance(result, dict) and "output" in result else str(result)
            st.markdown(ai_message)
            st.session_state.messages.append(AIMessage(content=ai_message))

