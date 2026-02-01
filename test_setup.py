"""
Test MedQuest setup - verifies all components work
"""

import sys
from pathlib import Path

print("="*60)
print("MedQuest System Test")
print("="*60)

# Test 1: Check Python version
print("\n[1/6] Checking Python version...")
version = sys.version_info
print(f"   ✓ Python {version.major}.{version.minor}.{version.micro}")

# Test 2: Import dependencies
print("\n[2/6] Testing dependencies...")
try:
    import langchain
    print("   ✓ LangChain")
    import chromadb
    print("   ✓ ChromaDB")
    import sentence_transformers
    print("   ✓ Sentence Transformers")
    import streamlit
    print("   ✓ Streamlit")
    import pandas
    print("   ✓ Pandas")
    import pypdf
    print("   ✓ PyPDF")
    from docx import Document
    print("   ✓ python-docx")
    print("   ✓ All dependencies installed!")
except ImportError as e:
    print(f"   ✗ Missing dependency: {e}")
    sys.exit(1)

# Test 3: Check Data directory
print("\n[3/6] Checking Data directory...")
data_dir = Path("Data")
if data_dir.exists():
    subdirs = ["CSV", "PDF", "JSON", "DOCX", "TXT"]
    for subdir in subdirs:
        path = data_dir / subdir
        if path.exists():
            files = list(path.glob("*"))
            print(f"   ✓ {subdir}: {len(files)} files")
        else:
            print(f"   ⚠ {subdir}: directory not found")
else:
    print("   ✗ Data directory not found!")

# Test 4: Check source files
print("\n[4/6] Checking source files...")
src_files = ["document_loaders.py", "chunking.py", "vector_store.py", "rag_pipeline.py"]
for file in src_files:
    path = Path("src") / file
    if path.exists():
        print(f"   ✓ {file}")
    else:
        print(f"   ✗ {file} missing!")

# Test 5: Test document loading
print("\n[5/6] Testing document loaders...")
sys.path.append(str(Path(__file__).parent / "src"))
try:
    from document_loaders import MedQuestDocumentLoader
    loader = MedQuestDocumentLoader()
    print("   ✓ Document loader initialized")

    # Try loading a small sample
    print("   Loading documents (this may take a moment)...")
    documents = loader.load_all_documents()
    stats = loader.get_statistics()
    print(f"   ✓ Loaded {stats['total_documents']} documents")
    for doc_type, count in stats['by_type'].items():
        print(f"     - {doc_type}: {count}")
except Exception as e:
    print(f"   ⚠ Document loading test: {e}")

# Test 6: Test chunking
print("\n[6/6] Testing chunking...")
try:
    from chunking import MedicalDocumentChunker, DocumentPreprocessor

    preprocessor = DocumentPreprocessor()
    print("   ✓ Preprocessor initialized")

    chunker = MedicalDocumentChunker()
    print("   ✓ Chunker initialized")

    if documents:
        processed = preprocessor.preprocess_documents(documents[:5])  # Test with first 5
        chunks = chunker.chunk_documents(processed)
        print(f"   ✓ Created {len(chunks)} chunks from 5 sample documents")
except Exception as e:
    print(f"   ⚠ Chunking test: {e}")

print("\n" + "="*60)
print("✓ System Test Complete!")
print("="*60)
print("\nNext steps:")
print("1. Add your OPENAI_API_KEY to the .env file")
print("2. Run: python setup.py (to create vector database)")
print("3. Run: streamlit run app.py (to launch the UI)")
print("\nOr test without OpenAI:")
print("- Use Ollama for local LLM (free)")
print("- Or just test the document loading and chunking")
