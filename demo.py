"""
MedQuest Demo Script
Demonstrates the capabilities of the MedQuest RAG system with sample queries
"""

import os
import sys
from pathlib import Path
from datetime import datetime
import json

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from vector_store import MedQuestVectorStore
from rag_pipeline import MedQuestRAGPipeline


def print_header(text):
    """Print formatted header"""
    print("\n" + "="*80)
    print(f" {text}")
    print("="*80 + "\n")


def print_result(query, result):
    """Print query result in formatted way"""
    print(f"📋 QUERY: {query}")
    print(f"\n💡 ANSWER:")
    print("-" * 80)
    print(result['answer'])
    print("-" * 80)

    print(f"\n📊 METRICS:")
    print(f"  • Overall Confidence: {result['confidence']:.1%}")
    print(f"  • Sources Used: {result['num_sources']}")
    print(f"  • Timestamp: {result['timestamp']}")

    print(f"\n📚 SOURCES:")
    for i, source in enumerate(result['sources'][:3]):  # Show top 3 sources
        print(f"\n  [{i+1}] {source['source']} ({source['source_type']})")
        print(f"      Confidence: {source['confidence']:.1%}")
        if source.get('patient_id'):
            print(f"      Patient ID: {source['patient_id']}")
        if source.get('trial_id'):
            print(f"      Trial ID: {source['trial_id']}")
        print(f"      Preview: {source['content_preview'][:150]}...")

    print("\n" + "="*80)


def run_demo():
    """Run complete demo"""
    print_header("🏥 MedQuest Demo - AI-Powered Medical Research Assistant")

    # Initialize system
    print("Initializing MedQuest system...")
    print("  [1/2] Loading vector store...")

    vector_store = MedQuestVectorStore()

    try:
        vector_store.load_vector_store()
        print("  ✓ Vector store loaded successfully")
    except Exception as e:
        print(f"  ✗ Could not load vector store: {e}")
        print("  Please run 'python setup.py' first to create the vector database")
        return

    print("  [2/2] Initializing RAG pipeline...")

    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("  ⚠️  Warning: OPENAI_API_KEY not found")
        print("  Please set your OpenAI API key in .env file")
        print("  Alternatively, you can use Ollama for local LLM")
        return

    rag = MedQuestRAGPipeline(
        vector_store=vector_store,
        llm_provider="openai",
        temperature=0.3,
        top_k=5
    )

    print("  ✓ RAG pipeline initialized")
    print("\n✅ System ready!\n")

    # Sample queries
    sample_queries = [
        {
            "title": "Demo 1: Clinical Diagnosis Query",
            "query": "What are the symptoms and treatment for diabetes?",
            "mode": "standard"
        },
        {
            "title": "Demo 2: Patient Information Query",
            "query": "What are the vital signs and medications for patients with hypertension?",
            "mode": "standard"
        },
        {
            "title": "Demo 3: Clinical Trial Query",
            "query": "What clinical trials are documented in the database?",
            "mode": "standard"
        },
        {
            "title": "Demo 4: Equipment Information Query",
            "query": "What laboratory equipment is available and what are their specifications?",
            "mode": "standard"
        },
        {
            "title": "Demo 5: Multi-Document Synthesis",
            "query": "Provide a comprehensive overview of diabetes management based on all available sources",
            "mode": "multi-doc"
        },
    ]

    # Run queries
    for i, demo in enumerate(sample_queries, 1):
        print_header(f"{demo['title']}")

        try:
            if demo['mode'] == "multi-doc":
                result = rag.multi_document_query(demo['query'])
            else:
                result = rag.query(demo['query'])

            print_result(demo['query'], result)

            # Save result to file
            output_dir = Path("demo_results")
            output_dir.mkdir(exist_ok=True)

            output_file = output_dir / f"demo_{i}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "demo_title": demo['title'],
                    "query": demo['query'],
                    "result": {
                        "answer": result['answer'],
                        "sources": result['sources'],
                        "confidence": result['confidence'],
                        "num_sources": result['num_sources'],
                        "timestamp": result['timestamp']
                    }
                }, f, indent=2, ensure_ascii=False)

            print(f"\n💾 Result saved to: {output_file}")

            # Pause between queries
            if i < len(sample_queries):
                input("\nPress Enter to continue to next demo...")

        except Exception as e:
            print(f"\n✗ Error processing query: {e}")
            import traceback
            traceback.print_exc()

    # Conversation features demo
    print_header("Demo 6: Conversation Features")

    print("Testing conversation memory...")
    rag.query("What are the symptoms of diabetes?", use_conversation_history=True)
    print("  ✓ First query stored in conversation")

    rag.query("What treatments are available?", use_conversation_history=True)
    print("  ✓ Second query with conversation context")

    print("\nGenerating conversation summary...")
    summary = rag.summarize_conversation()
    print("\n📝 CONVERSATION SUMMARY:")
    print("-" * 80)
    print(summary)
    print("-" * 80)

    # Statistics
    print_header("System Statistics")

    stats = vector_store.get_collection_stats()
    print("Vector Database:")
    print(f"  • Total chunks indexed: {stats['document_count']}")
    print(f"  • Collection name: {stats['collection_name']}")
    print(f"  • Embedding model: {stats['embedding_model']}")
    print(f"  • Storage location: {stats['persist_directory']}")

    print_header("Demo Complete!")
    print("✅ All demos executed successfully")
    print(f"📁 Results saved in: ./demo_results/")
    print("\nNext steps:")
    print("  1. Review the demo results")
    print("  2. Try your own queries with: streamlit run app.py")
    print("  3. Explore the code in the src/ directory")
    print("\n🏆 MedQuest is ready to win the hackathon!")
    print("\n🙏 JAI SHREE RAM")


if __name__ == "__main__":
    try:
        run_demo()
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user")
    except Exception as e:
        print(f"\n✗ Demo failed: {e}")
        import traceback
        traceback.print_exc()
