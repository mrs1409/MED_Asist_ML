"""
MedQuest RAG Application - With Document Upload
Upload documents and query them with RAG pipeline
"""

import streamlit as st
import os
import sys
import tempfile
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, List
import pandas as pd
import json

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from vector_store import MedQuestVectorStore
from rag_pipeline import MedQuestRAGPipeline
from document_loaders import MedQuestDocumentLoader
from chunking import MedicalDocumentChunker, DocumentPreprocessor
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from docx import Document as DocxDocument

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
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@700&family=Inter:wght@400;600&display=swap');

    * { font-family: 'Inter', sans-serif; }
    h1, h2, h3, h4, h5, h6 { font-family: 'Space Grotesk', sans-serif !important; font-weight: 700 !important; }

    .stApp { background: linear-gradient(135deg, #f0f9ff 0%, #e0f2fe 100%); }

    .main-header {
        background: #06b6d4;
        color: #ffffff;
        padding: 2rem;
        border: 4px solid #000000;
        box-shadow: 8px 8px 0px #000000;
        margin-bottom: 2rem;
    }

    .main-header h1 {
        color: #ffffff !important;
        font-size: 3rem;
        margin: 0;
        text-shadow: 3px 3px 0px #000000;
    }

    .neo-card {
        background: #ffffff;
        border: 4px solid #000000;
        box-shadow: 6px 6px 0px #000000;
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

    .stButton>button {
        background: #06b6d4;
        color: white;
        border: 3px solid #000000;
        box-shadow: 4px 4px 0px #000000;
        font-weight: 700;
        padding: 0.5rem 2rem;
        font-size: 1rem;
        transition: all 0.1s;
    }

    .stButton>button:hover {
        transform: translate(2px, 2px);
        box-shadow: 2px 2px 0px #000000;
    }

    .confidence-high { color: #22c55e; font-weight: 700; }
    .confidence-med { color: #eab308; font-weight: 700; }
    .confidence-low { color: #ef4444; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="main-header">
    <h1>🏥 MedQuest</h1>
    <p>Medical Research Assistant - Upload & Query Documents with RAG</p>
</div>
""", unsafe_allow_html=True)

# Initialize session state
if 'rag_pipeline' not in st.session_state:
    st.session_state.rag_pipeline = None
if 'vector_store' not in st.session_state:
    st.session_state.vector_store = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'uploaded_docs' not in st.session_state:
    st.session_state.uploaded_docs = []

def process_uploaded_file(uploaded_file, temp_dir):
    """Process a single uploaded file and return Document object"""
    file_path = os.path.join(temp_dir, uploaded_file.name)

    # Save uploaded file
    with open(file_path, 'wb') as f:
        f.write(uploaded_file.getbuffer())

    documents = []

    try:
        # Process based on file type
        if uploaded_file.name.endswith('.pdf'):
            loader = PyPDFLoader(file_path)
            pages = loader.load()
            for i, page in enumerate(pages):
                page.metadata.update({
                    "source": uploaded_file.name,
                    "source_type": "PDF",
                    "page": i + 1,
                    "uploaded_at": datetime.now().isoformat()
                })
                documents.append(page)

        elif uploaded_file.name.endswith('.txt'):
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            doc = Document(
                page_content=content,
                metadata={
                    "source": uploaded_file.name,
                    "source_type": "TXT",
                    "uploaded_at": datetime.now().isoformat()
                }
            )
            documents.append(doc)

        elif uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(file_path)
            for idx, row in df.iterrows():
                content = "\n".join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)])
                doc = Document(
                    page_content=content,
                    metadata={
                        "source": uploaded_file.name,
                        "source_type": "CSV",
                        "row_number": idx + 1,
                        "uploaded_at": datetime.now().isoformat()
                    }
                )
                documents.append(doc)

        elif uploaded_file.name.endswith('.docx'):
            docx_doc = DocxDocument(file_path)
            content = "\n".join([para.text for para in docx_doc.paragraphs if para.text.strip()])
            doc = Document(
                page_content=content,
                metadata={
                    "source": uploaded_file.name,
                    "source_type": "DOCX",
                    "uploaded_at": datetime.now().isoformat()
                }
            )
            documents.append(doc)

        elif uploaded_file.name.endswith('.json'):
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            content = json.dumps(data, indent=2)
            doc = Document(
                page_content=content,
                metadata={
                    "source": uploaded_file.name,
                    "source_type": "JSON",
                    "uploaded_at": datetime.now().isoformat()
                }
            )
            documents.append(doc)

    except Exception as e:
        st.error(f"Error processing {uploaded_file.name}: {e}")

    return documents

# Sidebar - Document Upload
with st.sidebar:
    st.markdown("### 📤 Upload Documents")

    uploaded_files = st.file_uploader(
        "Upload your medical documents",
        type=['pdf', 'txt', 'csv', 'docx', 'json'],
        accept_multiple_files=True,
        help="Upload PDF, TXT, CSV, DOCX, or JSON files"
    )

    if uploaded_files and st.button("Process Documents", type="primary"):
        with st.spinner("Processing uploaded documents..."):
            # Delete existing vector store if present
            if st.session_state.vector_store is not None:
                try:
                    st.session_state.vector_store.delete_collection()
                except:
                    pass

            # Clear session state
            st.session_state.rag_pipeline = None
            st.session_state.vector_store = None
            st.session_state.uploaded_docs = []

            # Create temporary directory
            temp_dir = tempfile.mkdtemp()

            all_documents = []
            for uploaded_file in uploaded_files:
                st.info(f"Processing: {uploaded_file.name}")
                docs = process_uploaded_file(uploaded_file, temp_dir)
                all_documents.extend(docs)
                st.session_state.uploaded_docs.append(uploaded_file.name)

            if all_documents:
                # Preprocess and chunk documents
                preprocessor = DocumentPreprocessor()
                processed_docs = preprocessor.preprocess_documents(all_documents)

                chunker = MedicalDocumentChunker()
                chunks = chunker.chunk_documents(processed_docs)

                # Create new vector store
                st.session_state.vector_store = MedQuestVectorStore(
                    persist_directory="./chroma_db_uploads",
                    collection_name=f"uploads_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                )
                st.session_state.vector_store.create_vector_store(chunks)

                # Initialize RAG pipeline
                st.session_state.rag_pipeline = MedQuestRAGPipeline(
                    vector_store=st.session_state.vector_store,
                    llm_provider="openai",
                    temperature=0.3
                )

                st.success(f"✓ Processed {len(all_documents)} documents into {len(chunks)} chunks!")

            # Cleanup temp directory
            shutil.rmtree(temp_dir)

    # Show uploaded documents
    if st.session_state.uploaded_docs:
        st.markdown("### 📄 Uploaded Documents")
        for doc in st.session_state.uploaded_docs:
            st.markdown(f"- {doc}")

    # Clear button
    if st.button("Clear All Documents"):
        # Delete collection first to release file locks
        if st.session_state.vector_store is not None:
            try:
                st.session_state.vector_store.delete_collection()
            except:
                pass

        st.session_state.rag_pipeline = None
        st.session_state.vector_store = None
        st.session_state.chat_history = []
        st.session_state.uploaded_docs = []

        # Try to remove directory, but don't fail if locked
        try:
            if os.path.exists("./chroma_db_uploads"):
                shutil.rmtree("./chroma_db_uploads")
        except PermissionError:
            st.warning("Database files cleared, but some files are still in use. They will be cleaned up automatically.")

        st.success("Cleared all documents!")
        st.rerun()

# Main content
if st.session_state.rag_pipeline is None:
    st.markdown("""
    <div class="neo-card">
        <h2>👋 Welcome to MedQuest!</h2>
        <p>Upload your medical documents using the sidebar to get started.</p>
        <p><strong>Supported formats:</strong> PDF, TXT, CSV, DOCX, JSON</p>
        <p><strong>Features:</strong></p>
        <ul>
            <li>📄 Multi-format document support</li>
            <li>🔍 Semantic search with RAG</li>
            <li>📚 Source attribution with confidence scores</li>
            <li>💬 Conversational AI assistant</li>
            <li>🎯 Answer ONLY from your uploaded documents</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
else:
    # Query interface
    col1, col2 = st.columns([3, 1])

    with col1:
        st.markdown("### 💬 Ask Your Question")
        query = st.text_area(
            "Enter your medical query",
            placeholder="e.g., What are the patient symptoms mentioned in the documents?",
            height=100
        )

    with col2:
        st.markdown("### 🎛️ Settings")
        query_mode = st.selectbox(
            "Query Mode",
            ["Standard", "Multi-Document Synthesis"],
            help="Standard: Direct answers | Multi-Doc: Synthesize from multiple sources"
        )

    if st.button("🔍 Search", type="primary") and query:
        with st.spinner("Searching through your documents..."):
            try:
                # Execute query
                if query_mode == "Multi-Document Synthesis":
                    result = st.session_state.rag_pipeline.multi_document_query(query)
                else:
                    result = st.session_state.rag_pipeline.query(query)

                # Add to chat history
                st.session_state.chat_history.append({
                    'query': query,
                    'result': result,
                    'timestamp': datetime.now()
                })

                # Display answer
                st.markdown(f"""
                <div class="neo-card-green">
                    <h3>📋 Answer</h3>
                    <p>{result['answer']}</p>
                </div>
                """, unsafe_allow_html=True)

                # Display confidence
                confidence = result['confidence']
                if confidence >= 0.7:
                    conf_class = "confidence-high"
                    conf_label = "HIGH"
                elif confidence >= 0.5:
                    conf_class = "confidence-med"
                    conf_label = "MEDIUM"
                else:
                    conf_class = "confidence-low"
                    conf_label = "LOW"

                st.markdown(f"""
                <div class="neo-card">
                    <h4>📊 Confidence Score: <span class="{conf_class}">{conf_label} ({confidence:.1%})</span></h4>
                    <p>Retrieved from {result['num_sources']} source(s)</p>
                </div>
                """, unsafe_allow_html=True)

                # Display sources
                st.markdown("### 📚 Sources")
                for i, source in enumerate(result['sources']):
                    with st.expander(f"Source {i+1}: {source['source']} ({source['source_type']})"):
                        st.write(f"**Confidence:** {source['confidence']:.3f}")
                        st.write(f"**Content Preview:**")
                        st.text(source['content_preview'])

            except Exception as e:
                st.error(f"Error processing query: {e}")

    # Chat history
    if st.session_state.chat_history:
        st.markdown("---")
        st.markdown("### 📜 Conversation History")

        for i, chat in enumerate(reversed(st.session_state.chat_history[-5:])):
            with st.expander(f"Q: {chat['query'][:100]}..."):
                st.write(f"**Asked:** {chat['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
                st.write(f"**Answer:** {chat['result']['answer']}")
                st.write(f"**Confidence:** {chat['result']['confidence']:.1%}")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #64748b; padding: 1rem;">
    <p>🏥 MedQuest - Medical Research Assistant | Powered by RAG & OpenAI</p>
</div>
""", unsafe_allow_html=True)
