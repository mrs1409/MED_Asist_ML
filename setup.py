"""
MedQuest Setup Script
Initializes the vector database and prepares the system
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from document_loaders import MedQuestDocumentLoader
from chunking import MedicalDocumentChunker, DocumentPreprocessor
from vector_store import MedQuestVectorStore


def setup_medquest():
    """Setup MedQuest system"""
    print("="*60)
    print("MedQuest - Medical Research Assistant Setup")
    print("="*60)

    # Step 1: Load documents
    print("\n[1/5] Loading documents from Data directory...")
    loader = MedQuestDocumentLoader(data_dir="Data")
    documents = loader.load_all_documents()

    stats = loader.get_statistics()
    print(f"   [OK] Loaded {stats['total_documents']} documents")
    print("   Document types:")
    for doc_type, count in stats['by_type'].items():
        print(f"     - {doc_type}: {count}")

    # Step 2: Preprocess documents
    print("\n[2/5] Preprocessing documents...")
    preprocessor = DocumentPreprocessor()
    processed_docs = preprocessor.preprocess_documents(documents)
    print(f"   [OK] Preprocessed {len(processed_docs)} documents")

    # Step 3: Chunk documents
    print("\n[3/5] Chunking documents...")
    chunker = MedicalDocumentChunker(chunk_size=1000, chunk_overlap=200)
    chunks = chunker.chunk_documents(processed_docs)
    print(f"   [OK] Created {len(chunks)} chunks")

    # Step 4: Create vector store
    print("\n[4/5] Creating vector database...")
    print("   This may take several minutes depending on dataset size...")

    vector_store = MedQuestVectorStore(
        persist_directory="./chroma_db",
        collection_name="medquest_knowledge_base"
    )

    vector_store.create_vector_store(chunks)
    print(f"   [OK] Vector database created and saved to ./chroma_db")

    # Step 5: Verify
    print("\n[5/5] Verifying setup...")
    stats = vector_store.get_collection_stats()
    print(f"   [OK] Vector store contains {stats['document_count']} chunks")
    print(f"   [OK] Embedding model: {stats['embedding_model']}")

    # Test query
    print("\n[Test] Running sample query...")
    test_query = "What are the symptoms of diabetes?"
    results = vector_store.similarity_search_with_score(test_query, k=3)

    print(f"   Query: '{test_query}'")
    print(f"   Found {len(results)} relevant results")
    for i, (doc, score) in enumerate(results):
        print(f"   Result {i+1}: {doc.metadata.get('source')} (Confidence: {score:.3f})")

    print("\n" + "="*60)
    print("[SUCCESS] Setup Complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Add your OPENAI_API_KEY to the .env file")
    print("2. Run the application: streamlit run app.py")
    print("3. Start querying the medical knowledge base!")


if __name__ == "__main__":
    try:
        setup_medquest()
    except Exception as e:
        print(f"\n[ERROR] Setup failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
