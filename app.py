import streamlit as st
import os
import rag_pipeline
import importlib
importlib.reload(rag_pipeline)
from rag_pipeline import get_rag_chain

st.set_page_config(page_title="3GPP Telecom Assistant", page_icon="📡", layout="wide")

# Custom CSS for a beautiful, premium UI
st.markdown("""
<style>
    /* Main container styling */
    .stApp {
        background-color: #0e1117;
        color: #e6edf3;
    }
    
    /* Header styling */
    h1 {
        color: #58a6ff;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    /* Chat message container */
    .stChatMessage {
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid #30363d;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s ease;
    }
    .stChatMessage:hover {
        transform: translateY(-2px);
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background-color: #161b22;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #238636 0%, #2ea043 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        box-shadow: 0 0 15px rgba(46, 160, 67, 0.4);
        transform: scale(1.02);
    }
    
    /* Expander styling for sources */
    .streamlit-expanderHeader {
        background-color: #21262d;
        border-radius: 8px;
        color: #8b949e;
    }
</style>
""", unsafe_allow_html=True)

st.title("📡 3GPP Telecom Standards Chatbot")
st.markdown("Retrieval-Augmented Generation (RAG) assistant for navigating 3GPP documentation with **near-zero hallucinations**.")

# Sidebar for config
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Enter Google Gemini API Key:", type="password", help="Get your API key from Google AI Studio")
    if not api_key:
        st.warning("⚠️ API Key required to generate responses.")
    
    st.markdown("---")
    st.markdown("### 🛡️ Anti-Hallucination Features:")
    st.markdown("- **Temperature = 0.0**: Enforces deterministic, factual responses.")
    st.markdown("- **Strict System Prompt**: Refuses to answer if context is missing.")
    st.markdown("- **Source Citation**: Always links back to the retrieved 3GPP chunk.")
    
    st.markdown("---")
    st.markdown("### 📚 Knowledge Base Status:")
    if os.path.exists("vectorstore"):
        st.success("Vector DB Found: Ready to search.")
    else:
        st.error("Vector DB Missing. Please ingest documents first.")
        
    if st.button("Ingest Documents"):
        if not api_key:
            st.error("Please enter your API Key first to generate embeddings.")
        else:
            with st.spinner("Ingesting PDFs and generating vector database..."):
                try:
                    import subprocess
                    import sys
                    env = os.environ.copy()
                    env["GOOGLE_API_KEY"] = api_key
                    result = subprocess.run([sys.executable, "ingest.py"], capture_output=True, text=True, env=env)
                    if result.returncode == 0:
                        st.success("Ingestion complete! Please reload the page.")
                    else:
                        st.error(f"Error during ingestion: {result.stderr or result.stdout}")
                except Exception as e:
                    st.error(f"Error executing ingestion script: {e}")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []
    # Add initial greeting
    st.session_state.messages.append({
        "role": "assistant", 
        "content": "Hello! I am your 3GPP Telecom standard assistant. I can answer questions strictly based on the 3GPP documentation provided to me. How can I help you today?"
    })

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Ask a question about 3GPP standards (e.g., 'What is the function of the RRC protocol?'):"):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    if not api_key:
        with st.chat_message("assistant"):
            st.error("Please enter a Google Gemini API Key in the sidebar to continue.")
    else:
        with st.chat_message("assistant"):
            with st.spinner("Searching 3GPP knowledge base..."):
                try:
                    rag_chain = get_rag_chain(api_key)
                    response = rag_chain.invoke({"input": prompt})
                    
                    answer = response["answer"]
                    sources = response.get("context", [])
                    
                    st.markdown(answer)
                    
                    # Source citation display
                    if sources and "I cannot answer this based on the provided 3GPP documentation" not in answer:
                        with st.expander("📄 View Retrieved Sources (Citations)"):
                            for i, doc in enumerate(sources):
                                source_file = doc.metadata.get('source', 'Unknown Document')
                                page = doc.metadata.get('page', 'Unknown Page')
                                st.markdown(f"**Source {i+1}:** `{source_file}` (Page {page})")
                                st.text(doc.page_content)
                                st.markdown("---")
                                
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    
                except FileNotFoundError:
                    st.error("Vector database not found. Please place a 3GPP PDF in the `data/` folder and run `python ingest.py` first.")
                except Exception as e:
                    st.error(f"An error occurred: {e}")
