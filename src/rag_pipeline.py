"""
RAG Pipeline for MedQuest - Retrieval-Augmented Generation
Handles query processing, retrieval, and response generation with source attribution
"""

import os
from typing import List, Dict, Tuple, Optional
from datetime import datetime

from langchain_openai import ChatOpenAI
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.documents import Document
from dotenv import load_dotenv

from vector_store import MedQuestVectorStore, HybridRetriever

load_dotenv()


class MedQuestRAGPipeline:
    """
    Complete RAG pipeline for medical query answering
    Features:
    - Source attribution with confidence scores
    - Multi-document synthesis
    - Conversation memory
    - Context-aware responses
    """

    def __init__(
        self,
        vector_store: MedQuestVectorStore,
        llm_provider: str = "openai",  # "openai" or "ollama"
        model_name: str = None,
        temperature: float = 0.3,
        top_k: int = 5
    ):
        self.vector_store = vector_store
        self.top_k = top_k
        self.temperature = temperature

        # Initialize LLM
        self.llm = self._initialize_llm(llm_provider, model_name, temperature)

        # Initialize hybrid retriever for better results
        self.retriever = HybridRetriever(vector_store)

        # Create prompt templates
        self.qa_prompt = self._create_qa_prompt()
        self.synthesis_prompt = self._create_synthesis_prompt()

    def _initialize_llm(self, provider: str, model_name: str, temperature: float):
        """Initialize Language Model"""
        print(f"Initializing LLM: {provider}")

        if provider.lower() == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OpenAI API key not found. Set OPENAI_API_KEY in .env")

            return ChatOpenAI(
                model=model_name or "gpt-4",
                temperature=temperature,
                api_key=api_key
            )

        elif provider.lower() == "ollama":
            # Use local Ollama installation
            return Ollama(
                model=model_name or "llama2",
                temperature=temperature,
                base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            )

        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")

    def _create_qa_prompt(self) -> ChatPromptTemplate:
        """Create prompt template for Q&A with source attribution"""
        template = """You are MedQuest, an AI assistant specialized in medical research and healthcare information retrieval.
You have access to a comprehensive medical knowledge base including clinical notes, patient reports, research papers, protocols, and equipment data.

Your task is to answer the user's question based ONLY on the provided context. Follow these guidelines:

1. Provide accurate, detailed answers based on the context
2. If the context doesn't contain enough information, say so clearly
3. Include specific citations to sources (document names, patient IDs, trial IDs, etc.)
4. Use clear, professional medical language
5. Structure your answer with relevant sections if appropriate
6. Highlight key findings and important details
7. If multiple sources provide relevant information, synthesize them coherently

Context (Retrieved from medical database):
{context}

Question: {question}

Provide your answer with clear source citations:"""

        return ChatPromptTemplate.from_template(template)

    def _create_synthesis_prompt(self) -> ChatPromptTemplate:
        """Create prompt for multi-document synthesis"""
        template = """You are MedQuest, synthesizing information from multiple medical documents.

You have retrieved information from {num_sources} different sources. Your task is to:
1. Integrate information from all sources into a coherent answer
2. Identify common patterns, agreements, and contradictions
3. Cite each source clearly
4. Provide a comprehensive yet concise response
5. Highlight if different sources provide complementary information

Retrieved Information:
{context}

Question: {question}

Synthesized Answer with Source Citations:"""

        return ChatPromptTemplate.from_template(template)

    def query(
        self,
        question: str,
        filter: Optional[Dict] = None
    ) -> Dict:
        """
        Process a query and return answer with source attribution

        Args:
            question: User's question
            filter: Metadata filter for retrieval (e.g., {"source_type": "PDF"})

        Returns:
            Dict with answer, sources, and confidence scores
        """
        print(f"\nProcessing query: '{question}'")

        # 1. Retrieve relevant documents with scores
        results = self.vector_store.similarity_search_with_score(
            query=question,
            k=self.top_k,
            filter=filter
        )

        if not results:
            return {
                "answer": "I couldn't find relevant information in the medical database to answer your question.",
                "sources": [],
                "confidence": 0.0,
                "timestamp": datetime.now().isoformat()
            }

        # 2. Extract documents and scores
        documents, scores = zip(*results)

        # 3. Calculate overall confidence (average of top results)
        overall_confidence = sum(scores) / len(scores)

        # 4. Prepare context from retrieved documents
        context = self._format_context_with_sources(documents, scores)

        # 5. Generate answer using LLM
        answer = self._generate_answer(question, context, len(documents))

        # 6. Format sources with citations
        sources = self._format_sources(documents, scores)

        return {
            "answer": answer,
            "sources": sources,
            "confidence": overall_confidence,
            "num_sources": len(documents),
            "timestamp": datetime.now().isoformat()
        }

    def multi_document_query(
        self,
        question: str,
        filter: Optional[Dict] = None
    ) -> Dict:
        """
        Query that explicitly synthesizes information from multiple documents
        """
        print(f"\nProcessing multi-document query: '{question}'")

        # Retrieve more documents for synthesis
        results = self.vector_store.similarity_search_with_score(
            query=question,
            k=self.top_k * 2,  # Retrieve more for synthesis
            filter=filter
        )

        if not results:
            return {
                "answer": "No relevant information found.",
                "sources": [],
                "confidence": 0.0
            }

        documents, scores = zip(*results)

        # Group documents by source type for better synthesis
        context = self._format_context_by_source_type(documents, scores)

        # Use synthesis prompt
        prompt = self.synthesis_prompt.format(
            num_sources=len(documents),
            context=context,
            question=question
        )

        answer = self.llm.invoke(prompt).content

        sources = self._format_sources(documents, scores)

        return {
            "answer": answer,
            "sources": sources,
            "confidence": sum(scores) / len(scores),
            "num_sources": len(documents),
            "synthesis_mode": True,
            "timestamp": datetime.now().isoformat()
        }


    def _format_context_with_sources(
        self,
        documents: List[Document],
        scores: List[float]
    ) -> str:
        """Format retrieved documents with source markers"""
        context_parts = []

        for i, (doc, score) in enumerate(zip(documents, scores)):
            source_name = doc.metadata.get('source', 'Unknown')
            source_type = doc.metadata.get('source_type', 'Unknown')

            context_parts.append(
                f"--- Source {i+1}: {source_name} ({source_type}) [Confidence: {score:.2f}] ---\n"
                f"{doc.page_content}\n"
            )

        return "\n".join(context_parts)

    def _format_context_by_source_type(
        self,
        documents: List[Document],
        scores: List[float]
    ) -> str:
        """Format context grouped by source type for synthesis"""
        grouped = {}

        for doc, score in zip(documents, scores):
            source_type = doc.metadata.get('source_type', 'Unknown')

            if source_type not in grouped:
                grouped[source_type] = []

            grouped[source_type].append((doc, score))

        context_parts = []

        for source_type, docs_scores in grouped.items():
            context_parts.append(f"\n=== Information from {source_type} Sources ===\n")

            for i, (doc, score) in enumerate(docs_scores):
                source_name = doc.metadata.get('source', 'Unknown')
                context_parts.append(
                    f"[{source_name}, Confidence: {score:.2f}]\n"
                    f"{doc.page_content}\n"
                )

        return "\n".join(context_parts)

    def _generate_answer(
        self,
        question: str,
        context: str,
        num_sources: int
    ) -> str:
        """Generate answer using LLM"""
        if num_sources > 3:
            # Use synthesis prompt for multiple sources
            prompt = self.synthesis_prompt.format(
                num_sources=num_sources,
                context=context,
                question=question
            )
        else:
            # Use standard QA prompt
            prompt = self.qa_prompt.format(
                context=context,
                question=question
            )

        answer = self.llm.invoke(prompt).content

        return answer

    def _format_sources(
        self,
        documents: List[Document],
        scores: List[float]
    ) -> List[Dict]:
        """Format source citations with metadata"""
        sources = []

        for doc, score in zip(documents, scores):
            source_info = {
                "source": doc.metadata.get('source', 'Unknown'),
                "source_type": doc.metadata.get('source_type', 'Unknown'),
                "confidence": round(float(score), 3),
                "page": doc.metadata.get('page'),
                "chunk_id": doc.metadata.get('chunk_id'),
                "content_preview": doc.page_content[:200] + "..."
            }

            # Add type-specific metadata
            if "patient_id" in doc.metadata:
                source_info["patient_id"] = doc.metadata["patient_id"]
            if "trial_id" in doc.metadata:
                source_info["trial_id"] = doc.metadata["trial_id"]
            if "equipment_id" in doc.metadata:
                source_info["equipment_id"] = doc.metadata["equipment_id"]

            sources.append(source_info)

        return sources


if __name__ == "__main__":
    # Test RAG pipeline
    from document_loaders import MedQuestDocumentLoader
    from chunking import MedicalDocumentChunker, DocumentPreprocessor

    print("=== MedQuest RAG Pipeline Test ===\n")

    # Setup (assuming vector store already created)
    print("1. Loading vector store...")
    vector_store = MedQuestVectorStore()

    try:
        vector_store.load_vector_store()
    except:
        print("   Vector store not found, creating new one...")
        loader = MedQuestDocumentLoader()
        docs = loader.load_all_documents()
        preprocessor = DocumentPreprocessor()
        processed = preprocessor.preprocess_documents(docs)
        chunker = MedicalDocumentChunker()
        chunks = chunker.chunk_documents(processed)
        vector_store.create_vector_store(chunks)

    print("\n2. Initializing RAG pipeline...")
    rag = MedQuestRAGPipeline(
        vector_store=vector_store,
        llm_provider="openai",  # Change to "ollama" for local LLM
        temperature=0.3
    )

    print("\n3. Testing queries...\n")

    # Test query 1
    result1 = rag.query("What are the symptoms and treatment for diabetes?")
    print(f"Q: What are the symptoms and treatment for diabetes?")
    print(f"A: {result1['answer']}")
    print(f"Confidence: {result1['confidence']:.3f}")
    print(f"Sources: {len(result1['sources'])}")

    # Test query 2
    print("\n" + "="*50 + "\n")
    result2 = rag.multi_document_query("What clinical trials are currently active?")
    print(f"Q: What clinical trials are currently active?")
    print(f"A: {result2['answer']}")
    print(f"Sources: {len(result2['sources'])}")
