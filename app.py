"""
MedQuest - AI-Powered Medical Research Assistant
Streamlit Web Application
"""

import streamlit as st
import os
import sys
from pathlib import Path
from datetime import datetime
import json

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from document_loaders import MedQuestDocumentLoader
from chunking import MedicalDocumentChunker, DocumentPreprocessor
from vector_store import MedQuestVectorStore
from rag_pipeline import MedQuestRAGPipeline

# Page configuration
st.set_page_config(
    page_title="MedQuest - Medical Research Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #616161;
        text-align: center;
        margin-bottom: 2rem;
    }
    .source-card {
        background-color: #f5f5f5;
        border-left: 4px solid #1E88E5;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 4px;
    }
    .confidence-high {
        color: #4CAF50;
        font-weight: bold;
    }
    .confidence-medium {
        color: #FF9800;
        font-weight: bold;
    }
    .confidence-low {
        color: #F44336;
        font-weight: bold;
    }
    .stat-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state
def init_session_state():
    if 'rag_pipeline' not in st.session_state:
        st.session_state.rag_pipeline = None
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = None
    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []
    if 'system_initialized' not in st.session_state:
        st.session_state.system_initialized = False
    if 'total_queries' not in st.session_state:
        st.session_state.total_queries = 0


@st.cache_resource
def load_or_create_vector_store():
    """Load existing vector store or create new one"""
    vector_store = MedQuestVectorStore()

    # Try to load existing vector store
    try:
        if Path(vector_store.persist_directory).exists():
            vector_store.load_vector_store()
            st.success("✓ Loaded existing knowledge base")
            return vector_store
    except Exception as e:
        st.warning(f"Could not load existing knowledge base: {e}")

    # Create new vector store
    with st.spinner("Creating knowledge base (this may take a few minutes)..."):
        try:
            # Load documents
            loader = MedQuestDocumentLoader()
            documents = loader.load_all_documents()

            # Preprocess
            preprocessor = DocumentPreprocessor()
            processed_docs = preprocessor.preprocess_documents(documents)

            # Chunk
            chunker = MedicalDocumentChunker(chunk_size=1000, chunk_overlap=200)
            chunks = chunker.chunk_documents(processed_docs)

            # Create vector store
            vector_store.create_vector_store(chunks)

            st.success(f"✓ Created knowledge base with {len(chunks)} chunks")
            return vector_store

        except Exception as e:
            st.error(f"Error creating knowledge base: {e}")
            return None


@st.cache_resource
def initialize_rag_pipeline(_vector_store):
    """Initialize RAG pipeline"""
    try:
        # Check for API key
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            st.error("⚠️ OPENAI_API_KEY not found in environment variables!")
            st.info("Please create a .env file with your OpenAI API key or use Ollama for local LLM.")
            return None

        rag = MedQuestRAGPipeline(
            vector_store=_vector_store,
            llm_provider="openai",
            temperature=0.3,
            top_k=5
        )

        st.success("✓ RAG pipeline initialized")
        return rag

    except Exception as e:
        st.error(f"Error initializing RAG pipeline: {e}")
        return None


def format_confidence(confidence: float) -> str:
    """Format confidence score with color"""
    if confidence >= 0.7:
        return f'<span class="confidence-high">{confidence:.1%}</span>'
    elif confidence >= 0.5:
        return f'<span class="confidence-medium">{confidence:.1%}</span>'
    else:
        return f'<span class="confidence-low">{confidence:.1%}</span>'


def display_sources(sources: list):
    """Display source citations"""
    st.subheader("📚 Sources & Citations")

    for i, source in enumerate(sources):
        with st.expander(f"Source {i+1}: {source['source']} ({source['source_type']}) - Confidence: {source['confidence']:.1%}"):
            col1, col2 = st.columns([1, 3])

            with col1:
                st.write("**Type:**", source['source_type'])
                st.write("**Confidence:**", format_confidence(source['confidence']), unsafe_allow_html=True)

                if source.get('page'):
                    st.write("**Page:**", source['page'])

                if source.get('patient_id'):
                    st.write("**Patient ID:**", source['patient_id'])

                if source.get('trial_id'):
                    st.write("**Trial ID:**", source['trial_id'])

            with col2:
                st.write("**Content Preview:**")
                st.text(source['content_preview'])


def main():
    init_session_state()

    # Header
    st.markdown('<h1 class="main-header">🏥 MedQuest</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Medical Research Assistant with RAG</p>', unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/300x100/1E88E5/FFFFFF?text=MedQuest", use_column_width=True)

        st.header("⚙️ Configuration")

        # Initialize system
        if not st.session_state.system_initialized:
            if st.button("🚀 Initialize System", type="primary", use_container_width=True):
                with st.spinner("Initializing MedQuest..."):
                    # Load vector store
                    vector_store = load_or_create_vector_store()

                    if vector_store:
                        st.session_state.vector_store = vector_store

                        # Initialize RAG pipeline
                        rag_pipeline = initialize_rag_pipeline(vector_store)

                        if rag_pipeline:
                            st.session_state.rag_pipeline = rag_pipeline
                            st.session_state.system_initialized = True
                            st.success("✓ System initialized successfully!")
                            st.rerun()
        else:
            st.success("✓ System Ready")

            # Statistics
            st.header("📊 Statistics")

            if st.session_state.vector_store:
                stats = st.session_state.vector_store.get_collection_stats()

                st.metric("Documents in KB", stats.get('document_count', 0))
                st.metric("Total Queries", st.session_state.total_queries)
                st.metric("Conversations", len(st.session_state.conversation_history))

            # Query Mode
            st.header("🎯 Query Mode")
            query_mode = st.radio(
                "Select mode:",
                ["Standard Query", "Multi-Document Synthesis", "Conversational"],
                help="Standard: Basic Q&A | Multi-Doc: Synthesize from multiple sources | Conversational: Uses chat history"
            )

            # Filters
            st.header("🔍 Filters")
            source_type_filter = st.multiselect(
                "Source Types",
                ["PDF", "CSV", "JSON", "DOCX", "TXT"],
                help="Filter by document type"
            )

            # Actions
            st.header("🔧 Actions")

            if st.button("📝 Summarize Conversation", use_container_width=True):
                if st.session_state.rag_pipeline and st.session_state.conversation_history:
                    summary = st.session_state.rag_pipeline.summarize_conversation()
                    st.text_area("Conversation Summary", summary, height=200)
                else:
                    st.warning("No conversation to summarize")

            if st.button("🗑️ Clear Conversation", use_container_width=True):
                if st.session_state.rag_pipeline:
                    st.session_state.rag_pipeline.clear_conversation()
                    st.session_state.conversation_history = []
                    st.success("Conversation cleared")

            if st.button("🔄 Reset System", use_container_width=True):
                st.session_state.clear()
                st.rerun()

    # Main content
    if not st.session_state.system_initialized:
        st.info("👈 Please initialize the system using the sidebar")

        # Show system info
        st.header("🌟 About MedQuest")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("""
            ### 📖 Multi-Format Support
            - PDF Research Papers
            - CSV Patient Data
            - JSON Clinical Trials
            - Word Documents
            - Text Protocols
            """)

        with col2:
            st.markdown("""
            ### 🎯 Key Features
            - RAG Architecture
            - Source Attribution
            - Confidence Scores
            - Multi-Doc Synthesis
            - Conversation Memory
            """)

        with col3:
            st.markdown("""
            ### 🚀 Technology Stack
            - LangChain Framework
            - ChromaDB Vector Store
            - Sentence Transformers
            - OpenAI GPT-4
            - Streamlit UI
            """)

        return

    # Query interface
    st.header("💬 Ask MedQuest")

    # Query input
    query = st.text_input(
        "Enter your medical research question:",
        placeholder="e.g., What are the symptoms of diabetes? What clinical trials are active?",
        key="query_input"
    )

    col1, col2 = st.columns([3, 1])

    with col1:
        submit_button = st.button("🔍 Search", type="primary", use_container_width=True)

    with col2:
        clear_button = st.button("🗑️ Clear", use_container_width=True)

    if clear_button:
        st.session_state.conversation_history = []
        st.rerun()

    # Process query
    if submit_button and query:
        if not st.session_state.rag_pipeline:
            st.error("RAG pipeline not initialized!")
            return

        with st.spinner("🔍 Searching medical knowledge base..."):
            try:
                # Prepare filter
                filter_dict = None
                if source_type_filter:
                    filter_dict = {"source_type": {"$in": source_type_filter}}

                # Execute query based on mode
                if query_mode == "Standard Query":
                    result = st.session_state.rag_pipeline.query(query, filter=filter_dict)
                elif query_mode == "Multi-Document Synthesis":
                    result = st.session_state.rag_pipeline.multi_document_query(query, filter=filter_dict)
                else:  # Conversational
                    result = st.session_state.rag_pipeline.conversational_query(query, filter=filter_dict)

                # Update statistics
                st.session_state.total_queries += 1

                # Store in conversation history
                st.session_state.conversation_history.append({
                    "query": query,
                    "result": result,
                    "timestamp": datetime.now().isoformat(),
                    "mode": query_mode
                })

                # Display results
                st.success("✓ Query completed")

                # Metrics
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Overall Confidence", f"{result['confidence']:.1%}")

                with col2:
                    st.metric("Sources Found", result['num_sources'])

                with col3:
                    st.metric("Query Mode", query_mode.split()[0])

                # Answer
                st.subheader("💡 Answer")
                st.markdown(result['answer'])

                # Sources
                if result['sources']:
                    display_sources(result['sources'])

                # Export option
                st.subheader("📥 Export Results")
                col1, col2 = st.columns(2)

                with col1:
                    if st.button("📄 Export as JSON"):
                        export_data = {
                            "query": query,
                            "answer": result['answer'],
                            "sources": result['sources'],
                            "confidence": result['confidence'],
                            "timestamp": result['timestamp']
                        }
                        st.download_button(
                            "Download JSON",
                            data=json.dumps(export_data, indent=2),
                            file_name=f"medquest_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                            mime="application/json"
                        )

            except Exception as e:
                st.error(f"Error processing query: {e}")

    # Conversation history
    if st.session_state.conversation_history:
        st.header("📜 Conversation History")

        for i, conv in enumerate(reversed(st.session_state.conversation_history[-5:])):
            with st.expander(f"Q{len(st.session_state.conversation_history)-i}: {conv['query'][:100]}..."):
                st.write("**Query:**", conv['query'])
                st.write("**Answer:**", conv['result']['answer'][:500] + "...")
                st.write("**Confidence:**", f"{conv['result']['confidence']:.1%}")
                st.write("**Sources:**", conv['result']['num_sources'])
                st.write("**Time:**", conv['timestamp'])


if __name__ == "__main__":
    main()
