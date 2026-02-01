"""
MedQuest RAG Application - Neobrutalism Medical UI
Complete chatbot with source attribution, confidence scores, and conversation memory
"""

import streamlit as st
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from vector_store import MedQuestVectorStore
from rag_pipeline import MedQuestRAGPipeline
from document_loaders import MedQuestDocumentLoader
from chunking import MedicalDocumentChunker, DocumentPreprocessor

# Page configuration
st.set_page_config(
    page_title="MedQuest - Medical Research Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Neobrutalism Medical Theme CSS
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@700&family=Inter:wght@400;600&display=swap');

    /* Global Styles */
    * {
        font-family: 'Inter', sans-serif;
    }

    h1, h2, h3, h4, h5, h6 {
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 700 !important;
    }

    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%);
    }

    /* Header styling */
    .main-header {
        background: #06b6d4;
        color: #ffffff;
        padding: 2rem;
        border: 4px solid #000000;
        box-shadow: 8px 8px 0px #000000;
        margin-bottom: 2rem;
        border-radius: 0px;
    }

    .main-header h1 {
        color: #ffffff !important;
        font-size: 3rem;
        margin: 0;
        text-shadow: 3px 3px 0px #000000;
    }

    .main-header p {
        color: #f0f9ff;
        font-size: 1.1rem;
        margin: 0.5rem 0 0 0;
        font-weight: 600;
    }

    /* Cards */
    .neo-card {
        background: #ffffff;
        border: 4px solid #000000;
        box-shadow: 6px 6px 0px #000000;
        padding: 1.5rem;
        margin: 1rem 0;
        border-radius: 0px;
    }

    .neo-card-pink {
        background: #fdf2f8;
        border: 4px solid #000000;
        box-shadow: 6px 6px 0px #ec4899;
        padding: 1.5rem;
        margin: 1rem 0;
    }

    .neo-card-green {
        background: #f0fdf4;
        border: 4px solid #000000;
        box-shadow: 6px 6px 0px #22c55e;
        padding: 1.5rem;
        margin: 1rem 0;
    }

    .neo-card-yellow {
        background: #fefce8;
        border: 4px solid #000000;
        box-shadow: 6px 6px 0px #eab308;
        padding: 1.5rem;
        margin: 1rem 0;
    }

    .neo-card-cyan {
        background: #ecfeff;
        border: 4px solid #000000;
        box-shadow: 6px 6px 0px #06b6d4;
        padding: 1.5rem;
        margin: 1rem 0;
    }

    /* Buttons */
    .stButton > button {
        background: #06b6d4 !important;
        color: #ffffff !important;
        border: 3px solid #000000 !important;
        box-shadow: 4px 4px 0px #000000 !important;
        border-radius: 0px !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        padding: 0.75rem 2rem !important;
        transition: all 0.1s ease !important;
    }

    .stButton > button:hover {
        transform: translate(2px, 2px) !important;
        box-shadow: 2px 2px 0px #000000 !important;
    }

    .stButton > button:active {
        transform: translate(4px, 4px) !important;
        box-shadow: 0px 0px 0px #000000 !important;
    }

    /* Input fields */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {
        border: 3px solid #000000 !important;
        border-radius: 0px !important;
        padding: 0.75rem !important;
        font-size: 1rem !important;
        box-shadow: 4px 4px 0px #000000 !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #fef3c7 !important;
        border-right: 4px solid #000000 !important;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #000000 !important;
    }

    /* Source cards */
    .source-card {
        background: #ffffff;
        border: 3px solid #000000;
        box-shadow: 4px 4px 0px #22c55e;
        padding: 1rem;
        margin: 0.5rem 0;
    }

    /* Confidence badges */
    .confidence-high {
        background: #22c55e;
        color: #ffffff;
        border: 3px solid #000000;
        padding: 0.25rem 0.75rem;
        font-weight: 700;
        display: inline-block;
        box-shadow: 3px 3px 0px #000000;
    }

    .confidence-medium {
        background: #eab308;
        color: #000000;
        border: 3px solid #000000;
        padding: 0.25rem 0.75rem;
        font-weight: 700;
        display: inline-block;
        box-shadow: 3px 3px 0px #000000;
    }

    .confidence-low {
        background: #ef4444;
        color: #ffffff;
        border: 3px solid #000000;
        padding: 0.25rem 0.75rem;
        font-weight: 700;
        display: inline-block;
        box-shadow: 3px 3px 0px #000000;
    }

    /* Medical icons */
    .medical-icon {
        font-size: 2rem;
        margin-right: 1rem;
    }

    /* Stats boxes */
    .stat-box {
        background: #ffffff;
        border: 4px solid #000000;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 6px 6px 0px #ec4899;
    }

    .stat-box h2 {
        font-size: 2.5rem;
        color: #ec4899;
        margin: 0;
    }

    .stat-box p {
        font-size: 0.9rem;
        font-weight: 600;
        color: #000000;
        margin: 0.5rem 0 0 0;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Query result animation */
    @keyframes slideIn {
        from {
            transform: translateX(-20px);
            opacity: 0;
        }
        to {
            transform: translateX(0);
            opacity: 1;
        }
    }

    .answer-section {
        animation: slideIn 0.3s ease-out;
    }
</style>
""", unsafe_allow_html=True)


# Cache functions for performance
@st.cache_resource
def load_or_create_vector_store():
    """Load existing vector store or create new one"""
    vector_store = MedQuestVectorStore()

    if Path("./chroma_db").exists():
        try:
            vector_store.load_vector_store()
            return vector_store
        except Exception as e:
            st.error(f"Error loading vector store: {e}")
            return None
    else:
        st.error("Vector store not found! Please run setup.py first.")
        return None


@st.cache_resource
def initialize_rag_pipeline(_vector_store):
    """Initialize RAG pipeline with caching"""
    return MedQuestRAGPipeline(
        vector_store=_vector_store,
        llm_provider="openai",
        temperature=0.3,
        top_k=5
    )


def get_confidence_badge(confidence: float) -> str:
    """Generate confidence badge HTML"""
    if confidence >= 0.7:
        return f'<span class="confidence-high">HIGH: {confidence:.2%}</span>'
    elif confidence >= 0.5:
        return f'<span class="confidence-medium">MEDIUM: {confidence:.2%}</span>'
    else:
        return f'<span class="confidence-low">LOW: {confidence:.2%}</span>'


def display_source_card(source: Dict, idx: int):
    """Display a single source card with neobrutalism styling"""
    st.markdown(f"""
    <div class="source-card">
        <h4 style="margin: 0 0 0.5rem 0; color: #000000;">
            📄 Source {idx + 1}: {source.get('source', 'Unknown')}
        </h4>
        <p style="margin: 0.25rem 0; color: #666;">
            <strong>Type:</strong> {source.get('source_type', 'Unknown')} |
            <strong>Confidence:</strong> {source.get('confidence', 0):.2%}
        </p>
        <p style="margin: 0.5rem 0 0 0; color: #333; font-size: 0.9rem;">
            {source.get('content_preview', 'No preview available')}
        </p>
    </div>
    """, unsafe_allow_html=True)


def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🏥 MedQuest</h1>
        <p>AI-Powered Medical Research Assistant with RAG Pipeline</p>
    </div>
    """, unsafe_allow_html=True)

    # Initialize session state
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'query_count' not in st.session_state:
        st.session_state.query_count = 0

    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Settings")

        # Query mode
        st.markdown('<div class="neo-card-yellow">', unsafe_allow_html=True)
        query_mode = st.radio(
            "Query Mode",
            ["Standard", "Multi-Document Synthesis", "Conversational"],
            help="Choose how you want to query the knowledge base"
        )
        st.markdown('</div>', unsafe_allow_html=True)

        # Source filter
        st.markdown('<div class="neo-card-cyan">', unsafe_allow_html=True)
        st.markdown("**Filter by Source Type**")
        filter_pdf = st.checkbox("PDF Documents", value=True)
        filter_csv = st.checkbox("CSV Data", value=True)
        filter_json = st.checkbox("JSON Logs", value=True)
        filter_docx = st.checkbox("Word Documents", value=True)
        filter_txt = st.checkbox("Text Files", value=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Stats
        st.markdown('<div class="neo-card-green">', unsafe_allow_html=True)
        st.markdown("### 📊 Session Stats")
        st.metric("Queries Asked", st.session_state.query_count)
        st.metric("Chat History", len(st.session_state.chat_history))
        st.markdown('</div>', unsafe_allow_html=True)

        # Actions
        st.markdown('<div class="neo-card-pink">', unsafe_allow_html=True)
        if st.button("🗑️ Clear History"):
            st.session_state.chat_history = []
            st.session_state.query_count = 0
            st.success("History cleared!")
            st.rerun()

        if st.button("📝 Summarize Conversation"):
            if len(st.session_state.chat_history) > 0:
                st.session_state.show_summary = True
            else:
                st.warning("No conversation to summarize!")
        st.markdown('</div>', unsafe_allow_html=True)

    # Load vector store and RAG pipeline
    with st.spinner("🔄 Loading MedQuest AI System..."):
        vector_store = load_or_create_vector_store()

    if vector_store is None:
        st.error("❌ Failed to load vector store. Please run `python setup.py` first!")
        st.stop()

    with st.spinner("🤖 Initializing RAG Pipeline..."):
        try:
            rag_pipeline = initialize_rag_pipeline(vector_store)
        except Exception as e:
            st.error(f"❌ Failed to initialize RAG pipeline: {e}")
            st.info("💡 Make sure to set your OPENAI_API_KEY in the .env file!")
            st.stop()

    # Main content area
    col1, col2, col3 = st.columns([1, 1, 1])

    with col1:
        st.markdown("""
        <div class="stat-box" style="box-shadow: 6px 6px 0px #06b6d4;">
            <h2>🔍</h2>
            <p>SEMANTIC SEARCH</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="stat-box" style="box-shadow: 6px 6px 0px #22c55e;">
            <h2>📚</h2>
            <p>MULTI-FORMAT DATA</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="stat-box" style="box-shadow: 6px 6px 0px #eab308;">
            <h2>🎯</h2>
            <p>SOURCE ATTRIBUTION</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Query input
    st.markdown('<div class="neo-card">', unsafe_allow_html=True)
    st.markdown("### 💬 Ask MedQuest")

    query = st.text_area(
        "Enter your medical research question",
        height=100,
        placeholder="Example: What are the symptoms and treatments for gestational diabetes?"
    )

    col_query, col_clear = st.columns([3, 1])
    with col_query:
        search_button = st.button("🔍 Search Knowledge Base", use_container_width=True)
    with col_clear:
        if st.button("🔄 New Query", use_container_width=True):
            st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)

    # Process query
    if search_button and query:
        st.session_state.query_count += 1

        # Build filter
        filter_types = []
        if filter_pdf: filter_types.append("PDF")
        if filter_csv: filter_types.append("CSV")
        if filter_json: filter_types.append("JSON")
        if filter_docx: filter_types.append("DOCX")
        if filter_txt: filter_types.append("TXT")

        with st.spinner("🔎 Searching medical knowledge base..."):
            try:
                # Query based on mode
                if query_mode == "Standard":
                    result = rag_pipeline.query(query)
                elif query_mode == "Multi-Document Synthesis":
                    result = rag_pipeline.multi_document_query(query)
                else:  # Conversational
                    result = rag_pipeline.conversational_query(query)

                # Store in history
                st.session_state.chat_history.append({
                    "query": query,
                    "result": result,
                    "timestamp": datetime.now().isoformat()
                })

                # Display results
                st.markdown('<div class="answer-section">', unsafe_allow_html=True)

                # Answer card
                st.markdown('<div class="neo-card-cyan">', unsafe_allow_html=True)
                st.markdown("### 🎯 Answer")
                confidence_badge = get_confidence_badge(result.get('confidence', 0))
                st.markdown(f"**Overall Confidence:** {confidence_badge}", unsafe_allow_html=True)
                st.markdown(result['answer'])
                st.markdown('</div>', unsafe_allow_html=True)

                # Sources
                st.markdown('<div class="neo-card-green">', unsafe_allow_html=True)
                st.markdown(f"### 📚 Sources ({len(result.get('sources', []))} documents)")

                for idx, source in enumerate(result.get('sources', [])):
                    display_source_card(source, idx)

                st.markdown('</div>', unsafe_allow_html=True)

                st.markdown('</div>', unsafe_allow_html=True)

            except Exception as e:
                st.error(f"❌ Error processing query: {e}")
                st.info("💡 Check that your OPENAI_API_KEY is set correctly in .env file")

    # Display conversation summary if requested
    if hasattr(st.session_state, 'show_summary') and st.session_state.show_summary:
        st.markdown('<div class="neo-card-yellow">', unsafe_allow_html=True)
        st.markdown("### 📝 Conversation Summary")

        with st.spinner("Generating summary..."):
            try:
                summary = rag_pipeline.summarize_conversation()
                st.markdown(summary)
            except Exception as e:
                st.error(f"Error generating summary: {e}")

        st.markdown('</div>', unsafe_allow_html=True)
        st.session_state.show_summary = False

    # Display chat history
    if st.session_state.chat_history:
        st.markdown('<div class="neo-card">', unsafe_allow_html=True)
        st.markdown("### 📜 Query History")

        for idx, chat in enumerate(reversed(st.session_state.chat_history[-5:])):
            with st.expander(f"Query {len(st.session_state.chat_history) - idx}: {chat['query'][:50]}..."):
                st.markdown(f"**Question:** {chat['query']}")
                st.markdown(f"**Answer:** {chat['result']['answer'][:300]}...")
                st.markdown(f"**Confidence:** {chat['result'].get('confidence', 0):.2%}")
                st.markdown(f"**Sources:** {len(chat['result'].get('sources', []))}")

        st.markdown('</div>', unsafe_allow_html=True)

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        <strong>MedQuest RAG Pipeline</strong> | Powered by LangChain + ChromaDB + OpenAI<br>
        Built for AMC Hackathon 2025 | Problem Statement 3
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
