import os
import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import ConversationalRetrievalChain

# --- Configuration ---
DB_DIR = "chroma_db"
MODEL_NAME = "gemini-2.5-flash" # Fast and effective for RAG
EMBEDDING_MODEL = "sentence-transformers/multi-qa-mpnet-base-dot-v1"

# Load environment variables
load_dotenv()

# --- Initialization and Caching Functions ---

@st.cache_resource
def get_gemini_api_key():
    """Retrieves and validates the API key."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your_google_api_key_here":
        # Stop execution and display error in the UI
        st.error("❌ **GOOGLE_API_KEY not found or is placeholder.**")
        st.markdown(
            "Please check your `.env` file and replace `your_google_api_key_here` with your actual key."
        )
        return None
    return api_key

@st.cache_resource
def load_rag_components(api_key):
    """Initializes LLM, Embeddings, and Vector Store."""
    if not os.path.exists(DB_DIR):
        st.error(f"❌ **Vector Database '{DB_DIR}' not found.**")
        st.markdown("Please run `python build_index.py` in your terminal first to process your data.")
        return None

    try:
        # Load embeddings (downloaded locally)
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        
        # Load vector store from disk
        vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

        # Initialize LLM
        llm = ChatGoogleGenerativeAI(
            model=MODEL_NAME,
            google_api_key=api_key,
            temperature=0.0
        )

        # Prompt to keep bot grounded
        qa_prompt = PromptTemplate(
            input_variables=["context", "question"],
            template="""
You are an assistant that ONLY uses the provided Excel/CSV data (Context) to answer questions.
Do not use external knowledge. If the answer is not directly available in the data, reply: "I don't know the answer based on the provided data."

Context:
{context}

Question: {question}
Answer:
"""
        )

        # Retrieval chain
        qa_chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
            combine_docs_chain_kwargs={"prompt": qa_prompt},
            return_source_documents=False,
        )
        return qa_chain

    except Exception as e:
        st.error(f"An error occurred during component loading: {e}")
        st.markdown("This might be due to a corrupt index or missing dependencies. Check your console for details.")
        return None


# --- Streamlit UI ---
st.set_page_config(page_title="📊 Local Excel Chatbot", layout="centered")
st.title("📊 Local Excel/CSV Chatbot")
st.write("Ask me questions about your local data, powered by HuggingFace embeddings and Gemini.")

# 1. Check API Key
api_key = get_gemini_api_key()
if not api_key:
    st.stop()

# 2. Load RAG Chain
qa_chain = load_rag_components(api_key)
if not qa_chain:
    st.stop()


# 3. Chat Logic
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.chat_input("💬 Ask a question about your data...")

if user_input:
    # Append user question to history immediately for visual feedback
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    
    with st.spinner("Thinking..."):
        # Format history for the LangChain object: list of (question, answer) tuples
        langchain_history = [(q['content'], a['content']) 
                             for q, a in zip(st.session_state.chat_history[::2], st.session_state.chat_history[1::2])]
        
        try:
            result = qa_chain.invoke({
                "question": user_input, 
                "chat_history": langchain_history
            })
            
            answer = result.get("answer", "An error occurred while getting the answer from the model.")
        except Exception as e:
            answer = f"⚠️ An API error occurred: {e}. Check your API key and connection."

        # Append bot answer to history
        st.session_state.chat_history.append({"role": "assistant", "content": answer})

# 4. Display Chat History
st.subheader("Conversation")
# Display the history using Streamlit's native chat elements
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Optional cleanup to refresh the chat input box
if user_input:
    st.rerun()