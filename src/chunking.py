"""
Advanced Document Chunking with Metadata Preservation for MedQuest
Implements intelligent chunking strategies for medical documents
"""

from typing import List, Dict
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter
)
from langchain_core.documents import Document
import re


class MedicalDocumentChunker:
    """
    Advanced chunking strategy optimized for medical documents
    Preserves context and metadata while creating meaningful chunks
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        length_function: callable = len
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.length_function = length_function

        # Initialize different splitters for different document types
        self.recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=length_function,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        # Medical-specific splitter (preserves medical section headers)
        self.medical_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=length_function,
            separators=[
                "\n## ",  # Markdown headers
                "\n### ",
                "\n#### ",
                "\n\n",  # Double newlines
                "\nDiagnosis:",  # Medical section markers
                "\nMedications:",
                "\nVitals:",
                "\nHistory:",
                "\nAssessment:",
                "\nPlan:",
                "\n",
                ". ",
                " ",
                ""
            ]
        )

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Chunk documents with intelligent strategy based on document type
        """
        chunked_docs = []

        for doc in documents:
            source_type = doc.metadata.get("source_type", "")
            doc_type = doc.metadata.get("document_type", "")

            # Apply different chunking strategies based on document type
            if source_type == "CSV":
                # CSV rows are already granular, minimal chunking needed
                chunks = self._chunk_csv_document(doc)
            elif source_type == "PDF":
                # PDFs need medical-aware chunking
                chunks = self._chunk_pdf_document(doc)
            elif source_type == "TXT":
                # TXT files need context-preserving chunking
                chunks = self._chunk_txt_document(doc)
            elif source_type == "DOCX":
                # Word documents need structured chunking
                chunks = self._chunk_docx_document(doc)
            elif source_type == "JSON":
                # JSON is already structured, minimal chunking
                chunks = self._chunk_json_document(doc)
            else:
                # Default chunking
                chunks = self.recursive_splitter.split_documents([doc])

            # Add chunk-specific metadata
            for idx, chunk in enumerate(chunks):
                chunk.metadata.update({
                    "chunk_id": f"{doc.metadata.get('source', 'unknown')}_{idx}",
                    "chunk_index": idx,
                    "total_chunks": len(chunks),
                    "chunk_size": len(chunk.page_content)
                })

            chunked_docs.extend(chunks)

        print(f"Chunking complete: {len(documents)} documents -> {len(chunked_docs)} chunks")
        return chunked_docs

    def _chunk_csv_document(self, doc: Document) -> List[Document]:
        """
        CSV documents are already row-level, return as-is or split if too large
        """
        if len(doc.page_content) <= self.chunk_size:
            return [doc]
        else:
            # If CSV row is too large, chunk it
            return self.recursive_splitter.split_documents([doc])

    def _chunk_pdf_document(self, doc: Document) -> List[Document]:
        """
        Chunk PDF documents using medical-aware splitter
        """
        return self.medical_splitter.split_documents([doc])

    def _chunk_txt_document(self, doc: Document) -> List[Document]:
        """
        Chunk TXT documents while preserving clinical observation structure
        """
        content = doc.page_content

        # Check if it's a clinical observation (time-stamped entries)
        if re.search(r'\d{2}:\d{2}\s*(AM|PM)', content):
            # Split by time stamps to preserve observation entries
            chunks = self._split_by_timestamps(content, doc.metadata)
            if chunks:
                return chunks

        # Default to medical splitter
        return self.medical_splitter.split_documents([doc])

    def _chunk_docx_document(self, doc: Document) -> List[Document]:
        """
        Chunk Word documents using medical-aware splitter
        """
        return self.medical_splitter.split_documents([doc])

    def _chunk_json_document(self, doc: Document) -> List[Document]:
        """
        JSON documents are already structured, return as-is or split if too large
        """
        if len(doc.page_content) <= self.chunk_size:
            return [doc]
        else:
            return self.recursive_splitter.split_documents([doc])

    def _split_by_timestamps(self, content: str, metadata: Dict) -> List[Document]:
        """
        Split clinical observations by timestamps to preserve entries
        """
        # Pattern to match timestamps (e.g., "06:45 AM", "14:30 PM")
        timestamp_pattern = r'(\d{2}:\d{2}\s*(?:AM|PM))'

        # Split content by timestamps
        parts = re.split(timestamp_pattern, content)

        chunks = []
        current_chunk = ""
        current_timestamp = ""

        # Extract metadata section if exists
        metadata_section = ""
        if content.startswith("Metadata:"):
            metadata_end = content.find("Content:")
            if metadata_end != -1:
                metadata_section = content[:metadata_end]
                parts = re.split(timestamp_pattern, content[metadata_end:])

        for part in parts:
            if re.match(timestamp_pattern, part):
                # Save previous chunk if exists
                if current_chunk:
                    chunk_content = metadata_section + "\n" + current_timestamp + " " + current_chunk
                    chunk_doc = Document(
                        page_content=chunk_content,
                        metadata={
                            **metadata,
                            "timestamp": current_timestamp.strip()
                        }
                    )
                    chunks.append(chunk_doc)

                current_timestamp = part
                current_chunk = ""
            else:
                current_chunk += part

        # Add final chunk
        if current_chunk:
            chunk_content = metadata_section + "\n" + current_timestamp + " " + current_chunk
            chunk_doc = Document(
                page_content=chunk_content,
                metadata={
                    **metadata,
                    "timestamp": current_timestamp.strip()
                }
            )
            chunks.append(chunk_doc)

        return chunks if chunks else None

    def get_optimal_chunk_size(self, doc: Document) -> int:
        """
        Dynamically determine optimal chunk size based on document type
        """
        source_type = doc.metadata.get("source_type", "")

        if source_type == "CSV":
            return self.chunk_size  # Keep rows intact
        elif source_type == "PDF":
            return self.chunk_size  # Standard chunking for PDFs
        elif source_type == "TXT":
            # Clinical observations might need larger chunks
            if "clinical" in doc.metadata.get("document_type", "").lower():
                return int(self.chunk_size * 1.5)
            return self.chunk_size
        else:
            return self.chunk_size


class DocumentPreprocessor:
    """
    Preprocess documents before chunking
    Cleans, normalizes, and enhances medical text
    """

    def __init__(self):
        self.medical_abbreviations = {
            "BP": "Blood Pressure",
            "HR": "Heart Rate",
            "RR": "Respiratory Rate",
            "Temp": "Temperature",
            "SpO2": "Oxygen Saturation",
            "WBC": "White Blood Cell Count",
            "RBC": "Red Blood Cell Count",
            "Hb": "Hemoglobin",
            "Hct": "Hematocrit",
            "PLT": "Platelet Count"
        }

    def preprocess_documents(self, documents: List[Document]) -> List[Document]:
        """
        Preprocess all documents
        """
        processed_docs = []

        for doc in documents:
            processed_doc = self._preprocess_single_doc(doc)
            processed_docs.append(processed_doc)

        return processed_docs

    def _preprocess_single_doc(self, doc: Document) -> Document:
        """
        Preprocess a single document
        """
        content = doc.page_content

        # Clean whitespace
        content = self._clean_whitespace(content)

        # Remove special characters (preserve medical notation)
        content = self._clean_special_chars(content)

        # Normalize medical units
        content = self._normalize_medical_units(content)

        # Update document content
        doc.page_content = content

        return doc

    def _clean_whitespace(self, text: str) -> str:
        """Remove excessive whitespace"""
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        # Replace multiple newlines with double newline
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def _clean_special_chars(self, text: str) -> str:
        """Remove problematic special characters while preserving medical notation"""
        # Remove null bytes
        text = text.replace('\x00', '')
        # Remove other problematic characters
        text = re.sub(r'[\x01-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        return text

    def _normalize_medical_units(self, text: str) -> str:
        """Normalize medical units for consistency"""
        # Standardize temperature units
        text = re.sub(r'(\d+\.?\d*)\s*°C', r'\1 °C', text)
        text = re.sub(r'(\d+\.?\d*)\s*°F', r'\1 °F', text)

        # Standardize blood pressure format
        text = re.sub(r'(\d{2,3})/(\d{2,3})\s*mmHg', r'\1/\2 mmHg', text)

        # Standardize heart rate
        text = re.sub(r'(\d{2,3})\s*bpm', r'\1 bpm', text)

        return text


if __name__ == "__main__":
    # Test preprocessing and chunking
    from document_loaders import MedQuestDocumentLoader

    print("Loading documents...")
    loader = MedQuestDocumentLoader()
    documents = loader.load_all_documents()

    print("\nPreprocessing documents...")
    preprocessor = DocumentPreprocessor()
    processed_docs = preprocessor.preprocess_documents(documents)

    print("\nChunking documents...")
    chunker = MedicalDocumentChunker(chunk_size=1000, chunk_overlap=200)
    chunked_docs = chunker.chunk_documents(processed_docs)

    print(f"\nFinal result: {len(chunked_docs)} chunks from {len(documents)} documents")

    print("\n=== Sample Chunks ===")
    for i, chunk in enumerate(chunked_docs[:3]):
        print(f"\nChunk {i+1}:")
        print(f"Source: {chunk.metadata.get('source')}")
        print(f"Chunk ID: {chunk.metadata.get('chunk_id')}")
        print(f"Content: {chunk.page_content[:300]}...")
