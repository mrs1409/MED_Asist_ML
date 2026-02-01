"""
Document Loaders for MedQuest RAG System
Handles loading and preprocessing of multiple file formats: PDF, CSV, JSON, DOCX, TXT
"""

import os
import json
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
)
from docx import Document as DocxDocument


class MedQuestDocumentLoader:
    """Unified document loader for all medical data formats"""

    def __init__(self, data_dir: str = "Data"):
        self.data_dir = Path(data_dir)
        self.documents = []
        self.metadata_registry = []

    def load_all_documents(self) -> List[Document]:
        """Load all documents from all supported formats"""
        print("Loading all documents...")

        # Load each format
        self.documents.extend(self.load_pdf_documents())
        self.documents.extend(self.load_csv_documents())
        self.documents.extend(self.load_json_documents())
        self.documents.extend(self.load_word_documents())
        self.documents.extend(self.load_txt_documents())

        print(f"Total documents loaded: {len(self.documents)}")
        return self.documents

    def load_pdf_documents(self) -> List[Document]:
        """Load PDF documents with metadata"""
        pdf_dir = self.data_dir / "PDF"
        documents = []

        if not pdf_dir.exists():
            print(f"PDF directory not found: {pdf_dir}")
            return documents

        for pdf_file in pdf_dir.glob("*.pdf"):
            try:
                print(f"Loading PDF: {pdf_file.name}")
                loader = PyPDFLoader(str(pdf_file))
                pages = loader.load()

                # Add enhanced metadata
                for i, page in enumerate(pages):
                    page.metadata.update({
                        "source": pdf_file.name,
                        "source_type": "PDF",
                        "page": i + 1,
                        "total_pages": len(pages),
                        "file_path": str(pdf_file),
                        "loaded_at": datetime.now().isoformat()
                    })
                    documents.append(page)

            except Exception as e:
                print(f"Error loading PDF {pdf_file.name}: {e}")

        return documents

    def load_csv_documents(self) -> List[Document]:
        """Load CSV files as documents with row-level granularity"""
        csv_dir = self.data_dir / "CSV"
        documents = []

        if not csv_dir.exists():
            print(f"CSV directory not found: {csv_dir}")
            return documents

        for csv_file in csv_dir.glob("*.csv"):
            try:
                print(f"Loading CSV: {csv_file.name}")
                df = pd.read_csv(csv_file)

                # Determine document type from filename
                doc_type = self._get_csv_doc_type(csv_file.name)

                # Convert each row to a document for granular retrieval
                # OPTIMIZATION: Sample rows more aggressively for large datasets
                sample_rate = 20  # Take every 20th row after first 50
                for idx, row in df.iterrows():
                    # Take first 50 rows, then sample
                    if idx > 50 and idx % sample_rate != 0:
                        continue

                    # Create human-readable content
                    content = self._format_csv_row(row, doc_type)

                    # Create document with rich metadata
                    doc = Document(
                        page_content=content,
                        metadata={
                            "source": csv_file.name,
                            "source_type": "CSV",
                            "document_type": doc_type,
                            "row_number": idx + 1,
                            "file_path": str(csv_file),
                            "columns": str(list(df.columns)),  # Convert list to string for ChromaDB
                            "loaded_at": datetime.now().isoformat()
                        }
                    )
                    documents.append(doc)

            except Exception as e:
                print(f"Error loading CSV {csv_file.name}: {e}")

        return documents

    def load_json_documents(self) -> List[Document]:
        """Load JSON files as documents"""
        json_dir = self.data_dir / "JSON"
        documents = []

        if not json_dir.exists():
            print(f"JSON directory not found: {json_dir}")
            return documents

        for json_file in json_dir.glob("*.json"):
            try:
                print(f"Loading JSON: {json_file.name}")
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                # Handle different JSON structures
                if json_file.name == "clinical_trial_logs.json":
                    documents.extend(self._process_clinical_trials(data, json_file))
                elif json_file.name == "medical_equipment_inventory.json":
                    documents.extend(self._process_equipment_inventory(data, json_file))
                else:
                    # Generic JSON processing
                    content = json.dumps(data, indent=2)
                    doc = Document(
                        page_content=content,
                        metadata={
                            "source": json_file.name,
                            "source_type": "JSON",
                            "file_path": str(json_file),
                            "loaded_at": datetime.now().isoformat()
                        }
                    )
                    documents.append(doc)

            except Exception as e:
                print(f"Error loading JSON {json_file.name}: {e}")

        return documents

    def load_word_documents(self) -> List[Document]:
        """Load Word DOCX files"""
        word_dir = self.data_dir / "Word"
        documents = []

        if not word_dir.exists():
            print(f"Word directory not found: {word_dir}")
            return documents

        for docx_file in word_dir.glob("*.docx"):
            try:
                print(f"Loading Word: {docx_file.name}")
                doc = DocxDocument(str(docx_file))

                # Extract text from paragraphs
                content = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])

                # Create document with metadata
                langchain_doc = Document(
                    page_content=content,
                    metadata={
                        "source": docx_file.name,
                        "source_type": "DOCX",
                        "file_path": str(docx_file),
                        "paragraph_count": len(doc.paragraphs),
                        "loaded_at": datetime.now().isoformat()
                    }
                )
                documents.append(langchain_doc)

            except Exception as e:
                print(f"Error loading Word document {docx_file.name}: {e}")

        return documents

    def load_txt_documents(self) -> List[Document]:
        """Load TXT files"""
        txt_dir = self.data_dir / "TXT"
        documents = []

        if not txt_dir.exists():
            print(f"TXT directory not found: {txt_dir}")
            return documents

        for txt_file in txt_dir.glob("*.txt"):
            try:
                print(f"Loading TXT: {txt_file.name}")
                with open(txt_file, 'r', encoding='utf-8') as f:
                    content = f.read()

                # Extract metadata from filename and content
                doc_metadata = self._extract_txt_metadata(txt_file.name, content)

                doc = Document(
                    page_content=content,
                    metadata={
                        "source": txt_file.name,
                        "source_type": "TXT",
                        "file_path": str(txt_file),
                        "loaded_at": datetime.now().isoformat(),
                        **doc_metadata
                    }
                )
                documents.append(doc)

            except Exception as e:
                print(f"Error loading TXT {txt_file.name}: {e}")

        return documents

    # Helper methods

    def _get_csv_doc_type(self, filename: str) -> str:
        """Determine document type from CSV filename"""
        if "clinical_notes" in filename.lower():
            return "clinical_notes"
        elif "patient_admissions" in filename.lower():
            return "patient_admissions"
        elif "patient_reports" in filename.lower():
            return "patient_reports"
        else:
            return "general_csv"

    def _format_csv_row(self, row: pd.Series, doc_type: str) -> str:
        """Format CSV row as human-readable text"""
        content_parts = []

        if doc_type == "patient_reports":
            content_parts.append(f"Patient Report:")
            content_parts.append(f"Patient ID: {row.get('patient_id', 'N/A')}")
            content_parts.append(f"Name: {row.get('name', 'N/A')}")
            content_parts.append(f"Age: {row.get('age', 'N/A')}, Gender: {row.get('gender', 'N/A')}")
            content_parts.append(f"Diagnosis: {row.get('diagnosis', 'N/A')}")
            content_parts.append(f"Medications: {row.get('medications', 'N/A')}")
            content_parts.append(f"Vitals - BP: {row.get('blood_pressure', 'N/A')}, HR: {row.get('heart_rate', 'N/A')}, Temp: {row.get('temperature_c', 'N/A')}, SpO2: {row.get('spo2_percent', 'N/A')}%")
            if pd.notna(row.get('notes')):
                content_parts.append(f"Notes: {row['notes']}")
        else:
            # Generic formatting
            for col, val in row.items():
                if pd.notna(val):
                    content_parts.append(f"{col}: {val}")

        return "\n".join(content_parts)

    def _process_clinical_trials(self, data: Dict, file_path: Path) -> List[Document]:
        """Process clinical trial logs JSON"""
        documents = []

        # Extract trial entries
        if "trials" in data:
            for trial in data["trials"]:
                content = f"""
Clinical Trial: {trial.get('trial_id', 'N/A')}
Title: {trial.get('title', 'N/A')}
Status: {trial.get('status', 'N/A')}
Phase: {trial.get('phase', 'N/A')}
Start Date: {trial.get('start_date', 'N/A')}
Description: {trial.get('description', 'N/A')}
"""
                doc = Document(
                    page_content=content,
                    metadata={
                        "source": file_path.name,
                        "source_type": "JSON",
                        "document_type": "clinical_trial",
                        "trial_id": trial.get('trial_id', 'N/A'),
                        "file_path": str(file_path),
                        "loaded_at": datetime.now().isoformat()
                    }
                )
                documents.append(doc)

        return documents

    def _process_equipment_inventory(self, data: Dict, file_path: Path) -> List[Document]:
        """Process equipment inventory JSON"""
        documents = []

        if "equipment_records" in data:
            for equipment in data["equipment_records"]:
                content = f"""
Equipment: {equipment.get('equipment_name', 'N/A')}
ID: {equipment.get('equipment_id', 'N/A')}
Category: {equipment.get('category', 'N/A')}
Manufacturer: {equipment.get('manufacturer', 'N/A')}
Model: {equipment.get('model_number', 'N/A')}
Location: {equipment.get('location', {}).get('building', 'N/A')}, {equipment.get('location', {}).get('room', 'N/A')}
Status: {equipment.get('status', {}).get('operational_status', 'N/A')}
Specifications: {json.dumps(equipment.get('specifications', {}), indent=2)}
"""
                doc = Document(
                    page_content=content,
                    metadata={
                        "source": file_path.name,
                        "source_type": "JSON",
                        "document_type": "equipment_inventory",
                        "equipment_id": equipment.get('equipment_id', 'N/A'),
                        "file_path": str(file_path),
                        "loaded_at": datetime.now().isoformat()
                    }
                )
                documents.append(doc)

        return documents

    def _extract_txt_metadata(self, filename: str, content: str) -> Dict:
        """Extract metadata from TXT filename and content"""
        metadata = {}

        # Extract from filename patterns
        if "EXP" in filename:
            metadata["document_type"] = "experiment_protocol"
        elif "MTG" in filename:
            metadata["document_type"] = "meeting_notes"
        elif "P" in filename and "Clinical" in content:
            metadata["document_type"] = "clinical_observation"
        elif "Symptom" in filename:
            metadata["document_type"] = "symptom_diary"
        else:
            metadata["document_type"] = "general_text"

        # Try to extract IDs from filename
        parts = filename.replace(".txt", "").split("_")
        for part in parts:
            if part.startswith("P") and part[1:].isdigit():
                metadata["patient_id"] = part
            elif part.startswith("CT"):
                metadata["trial_id"] = part
            elif part.startswith("EXP"):
                metadata["experiment_id"] = part

        return metadata

    def get_statistics(self) -> Dict:
        """Get loading statistics"""
        stats = {
            "total_documents": len(self.documents),
            "by_type": {}
        }

        for doc in self.documents:
            doc_type = doc.metadata.get("source_type", "unknown")
            stats["by_type"][doc_type] = stats["by_type"].get(doc_type, 0) + 1

        return stats


if __name__ == "__main__":
    # Test the loader
    loader = MedQuestDocumentLoader()
    documents = loader.load_all_documents()

    print("\n=== Loading Statistics ===")
    stats = loader.get_statistics()
    print(f"Total documents: {stats['total_documents']}")
    print("Documents by type:")
    for doc_type, count in stats['by_type'].items():
        print(f"  {doc_type}: {count}")

    print("\n=== Sample Documents ===")
    for i, doc in enumerate(documents[:3]):
        print(f"\nDocument {i+1}:")
        print(f"Source: {doc.metadata.get('source')}")
        print(f"Type: {doc.metadata.get('source_type')}")
        print(f"Content preview: {doc.page_content[:200]}...")
