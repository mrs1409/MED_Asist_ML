"""
Vector Store Management for MedQuest RAG System
Handles embeddings generation and vector database operations
"""

import os
from typing import List, Dict, Optional
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()


class MedQuestVectorStore:
    """
    Vector store manager for MedQuest RAG system
    Handles embedding generation and similarity search with confidence scores
    """

    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        collection_name: str = "medquest_knowledge_base",
        embedding_model: str = None
    ):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model or os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/all-mpnet-base-v2"
        )

        # Initialize embeddings
        self.embeddings = self._initialize_embeddings()

        # Initialize or load vector store
        self.vector_store = None

    def _initialize_embeddings(self):
        """Initialize embedding model"""
        print(f"Initializing embedding model: {self.embedding_model_name}")

        # Check if using OpenAI embeddings
        if "openai" in self.embedding_model_name.lower():
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OpenAI API key not found in environment")
            print("Using OpenAI embeddings (text-embedding-3-small) - fast and efficient!")
            return OpenAIEmbeddings(api_key=api_key, model="text-embedding-3-small")

        # Use HuggingFace embeddings (default)
        return HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )

    def create_vector_store(self, documents: List[Document]) -> Chroma:
        """
        Create vector store from documents
        """
        print(f"Creating vector store with {len(documents)} documents...")

        # Create persist directory if it doesn't exist
        Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

        # Create Chroma vector store
        self.vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=self.collection_name,
            persist_directory=self.persist_directory
        )

        print(f"Vector store created and persisted to {self.persist_directory}")
        return self.vector_store

    def load_vector_store(self) -> Chroma:
        """
        Load existing vector store from disk
        """
        print(f"Loading vector store from {self.persist_directory}...")

        self.vector_store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory
        )

        print("Vector store loaded successfully")
        return self.vector_store

    def add_documents(self, documents: List[Document]):
        """
        Add new documents to existing vector store
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Call create_vector_store or load_vector_store first.")

        print(f"Adding {len(documents)} documents to vector store...")
        self.vector_store.add_documents(documents)
        print("Documents added successfully")

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 5,
        filter: Optional[Dict] = None
    ) -> List[tuple]:
        """
        Perform similarity search and return results with confidence scores

        Args:
            query: Search query
            k: Number of results to return
            filter: Metadata filter (e.g., {"source_type": "PDF"})

        Returns:
            List of (Document, score) tuples where score is similarity score (0-1)
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized")

        results = self.vector_store.similarity_search_with_score(
            query=query,
            k=k,
            filter=filter
        )

        # Chroma returns distance scores (lower is better)
        # Convert to similarity scores (higher is better, 0-1 range)
        results_with_confidence = []
        for doc, distance in results:
            # Convert L2 distance to similarity score (1 / (1 + distance))
            confidence = 1 / (1 + distance)
            results_with_confidence.append((doc, confidence))

        return results_with_confidence

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter: Optional[Dict] = None
    ) -> List[Document]:
        """
        Perform similarity search and return documents only
        """
        results = self.similarity_search_with_score(query, k, filter)
        return [doc for doc, score in results]

    def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 5,
        fetch_k: int = 20,
        filter: Optional[Dict] = None
    ) -> List[Document]:
        """
        Perform MMR search for diverse results
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized")

        return self.vector_store.max_marginal_relevance_search(
            query=query,
            k=k,
            fetch_k=fetch_k,
            filter=filter
        )

    def delete_collection(self):
        """Delete the vector store collection"""
        if self.vector_store is not None:
            self.vector_store.delete_collection()
            print(f"Collection '{self.collection_name}' deleted")

    def get_collection_stats(self) -> Dict:
        """Get statistics about the vector store"""
        if self.vector_store is None:
            return {"status": "not_initialized"}

        collection = self.vector_store._collection
        count = collection.count()

        return {
            "status": "initialized",
            "document_count": count,
            "collection_name": self.collection_name,
            "persist_directory": self.persist_directory,
            "embedding_model": self.embedding_model_name
        }


class HybridRetriever:
    """
    Advanced retriever combining multiple search strategies
    for better retrieval quality
    """

    def __init__(self, vector_store: MedQuestVectorStore):
        self.vector_store = vector_store

    def hybrid_search(
        self,
        query: str,
        k: int = 5,
        similarity_weight: float = 0.7,
        mmr_weight: float = 0.3
    ) -> List[tuple]:
        """
        Combine similarity search and MMR for balanced retrieval

        Returns:
            List of (Document, score) tuples
        """
        # Get similarity search results
        sim_results = self.vector_store.similarity_search_with_score(query, k=k)

        # Get MMR results for diversity
        mmr_results = self.vector_store.max_marginal_relevance_search(query, k=k)

        # Combine and re-rank results
        combined_results = {}

        # Add similarity results with weights
        for doc, score in sim_results:
            doc_id = self._get_doc_id(doc)
            combined_results[doc_id] = {
                'document': doc,
                'score': score * similarity_weight
            }

        # Add MMR results (assign scores based on position)
        for idx, doc in enumerate(mmr_results):
            doc_id = self._get_doc_id(doc)
            mmr_score = (k - idx) / k  # Higher rank = higher score

            if doc_id in combined_results:
                combined_results[doc_id]['score'] += mmr_score * mmr_weight
            else:
                combined_results[doc_id] = {
                    'document': doc,
                    'score': mmr_score * mmr_weight
                }

        # Sort by combined score
        sorted_results = sorted(
            combined_results.values(),
            key=lambda x: x['score'],
            reverse=True
        )[:k]

        return [(item['document'], item['score']) for item in sorted_results]

    def multi_query_search(
        self,
        queries: List[str],
        k: int = 5
    ) -> List[tuple]:
        """
        Search using multiple query formulations and aggregate results
        """
        all_results = {}

        for query in queries:
            results = self.vector_store.similarity_search_with_score(query, k=k)

            for doc, score in results:
                doc_id = self._get_doc_id(doc)
                if doc_id in all_results:
                    # Average scores from multiple queries
                    all_results[doc_id]['score'] = (
                        all_results[doc_id]['score'] + score
                    ) / 2
                    all_results[doc_id]['query_count'] += 1
                else:
                    all_results[doc_id] = {
                        'document': doc,
                        'score': score,
                        'query_count': 1
                    }

        # Sort by score and query count
        sorted_results = sorted(
            all_results.values(),
            key=lambda x: (x['score'], x['query_count']),
            reverse=True
        )[:k]

        return [(item['document'], item['score']) for item in sorted_results]

    def _get_doc_id(self, doc: Document) -> str:
        """Generate unique ID for document"""
        return f"{doc.metadata.get('source', '')}_{doc.metadata.get('chunk_id', '')}"


if __name__ == "__main__":
    # Test vector store creation
    from document_loaders import MedQuestDocumentLoader
    from chunking import MedicalDocumentChunker, DocumentPreprocessor

    print("=== MedQuest Vector Store Test ===\n")

    # Load and process documents
    print("1. Loading documents...")
    loader = MedQuestDocumentLoader()
    documents = loader.load_all_documents()

    print("\n2. Preprocessing...")
    preprocessor = DocumentPreprocessor()
    processed_docs = preprocessor.preprocess_documents(documents)

    print("\n3. Chunking...")
    chunker = MedicalDocumentChunker()
    chunks = chunker.chunk_documents(processed_docs)

    print("\n4. Creating vector store...")
    vector_store = MedQuestVectorStore()
    vector_store.create_vector_store(chunks)

    print("\n5. Testing search...")
    test_query = "What are the symptoms of diabetes?"
    results = vector_store.similarity_search_with_score(test_query, k=3)

    print(f"\nQuery: '{test_query}'")
    print("\nTop 3 Results:")
    for i, (doc, score) in enumerate(results):
        print(f"\n--- Result {i+1} (Confidence: {score:.3f}) ---")
        print(f"Source: {doc.metadata.get('source')}")
        print(f"Type: {doc.metadata.get('source_type')}")
        print(f"Content: {doc.page_content[:200]}...")

    print("\n6. Collection Stats:")
    stats = vector_store.get_collection_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
