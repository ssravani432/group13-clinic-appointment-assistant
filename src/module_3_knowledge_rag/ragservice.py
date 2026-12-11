"""PDF ingestion, chunking, and Chroma retrieval."""

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
import fitz
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


class RAGServiceError(RuntimeError):
    """Raised when document retrieval or indexing cannot serve a request."""


class RAGService:
    """Build and run a persistent, citation-aware Chroma retrieval pipeline.

    Chroma's DefaultEmbeddingFunction uses the local all-MiniLM-L6-v2 ONNX
    embedding model.
    """

    max_retrieval_distance = 0.75

    def __init__(
        self,
        pdf_dir=None,
        chroma_path=None,
        chunk_words=180,
        overlap_words=30,
    ):
        """Configure paths, load documents, and initialize the Chroma collection."""
        self.pdf_dir = Path(pdf_dir or os.getenv(
            "PDF_DIR", ROOT / "data" / "knowledge"
        )).resolve()
        self.faq_json_path = Path(os.getenv(
            "FAQ_JSON",
            ROOT
            / "src"
            / "module_3_knowledge_rag"
            / "knowledgebase"
            / "medical_faq.json",
        )).resolve()
        self.chroma_path = Path(chroma_path or os.getenv(
            "CHROMA_PATH", ROOT / "data" / "chroma"
        )).resolve()
        self.chunk_words = chunk_words
        self.overlap_words = overlap_words

        documents = self.load_pdf_documents()
        documents.extend(self.load_faq_documents())
        self.client = chromadb.PersistentClient(path=str(self.chroma_path))
        self.collection = self.client.get_or_create_collection(
            name="clinic_knowledge",
            embedding_function=DefaultEmbeddingFunction(),
            metadata={"hnsw:space": "cosine"},
        )
        self._index_documents(documents)

    @staticmethod
    def chunk_text(text, max_words=180, overlap_words=30):
        """Split extracted text into deterministic overlapping word windows."""
        if max_words < 1:
            raise ValueError("max_words must be greater than zero.")
        if overlap_words < 0 or overlap_words >= max_words:
            raise ValueError(
                "overlap_words must be between zero and max_words - 1."
            )

        words = text.split()
        chunks = []
        start = 0
        while start < len(words):
            end = min(start + max_words, len(words))
            chunks.append(" ".join(words[start:end]))
            if end == len(words):
                break
            start = end - overlap_words
        return chunks

    def load_pdf_documents(self):
        """Extract each PDF page and return text chunks with citation metadata."""
        if not self.pdf_dir.is_dir():
            raise RAGServiceError(
                f"PDF directory does not exist: {self.pdf_dir}. "
                "Add clinic reference PDFs and restart the app."
            )

        pdf_paths = sorted(
            path for path in self.pdf_dir.rglob("*")
            if path.is_file() and path.suffix.lower() == ".pdf"
        )
        if not pdf_paths:
            raise RAGServiceError(
                f"No PDF documents were found in {self.pdf_dir}. "
                "Add at least one clinic reference PDF."
            )

        chunks = []
        for pdf_path in pdf_paths:
            try:
                document = fitz.open(pdf_path)
            except (fitz.FileDataError, OSError) as exc:
                raise RAGServiceError(
                    f"Could not open PDF '{pdf_path.name}': {exc}"
                ) from exc

            with document:
                for page_number, page in enumerate(document, start=1):
                    page_text = page.get_text("text").strip()
                    if not page_text:
                        continue
                    for chunk_number, content in enumerate(
                        self.chunk_text(
                            page_text,
                            max_words=self.chunk_words,
                            overlap_words=self.overlap_words,
                        )
                    ):
                        source = pdf_path.relative_to(self.pdf_dir).as_posix()
                        stable_id = hashlib.sha256(
                            f"{source}|{page_number}|{chunk_number}|{content}".encode(
                                "utf-8"
                            )
                        ).hexdigest()
                        chunks.append({
                            "id": stable_id,
                            "text": content,
                            "metadata": {
                                "source": source,
                                "page": page_number,
                                "chunk": chunk_number,
                                "citation": f"{source}, page {page_number}",
                            },
                        })

        if not chunks:
            raise RAGServiceError(
                f"No extractable text was found in the PDFs under {self.pdf_dir}. "
                "Scanned PDFs need OCR before ingestion."
            )
        return chunks

    def load_faq_documents(self):
        """Convert the curated FAQ JSON entries into embedding-ready records."""
        if not self.faq_json_path.is_file():
            raise RAGServiceError(
                f"FAQ JSON file not found: {self.faq_json_path}"
            )
        try:
            entries = json.loads(self.faq_json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RAGServiceError(
                f"Could not read FAQ JSON '{self.faq_json_path}': {exc}"
            ) from exc
        if not isinstance(entries, list):
            raise RAGServiceError("FAQ JSON must contain a list of question/answer objects.")

        documents = []
        source = self.faq_json_path.name
        for faq_number, entry in enumerate(entries, start=1):
            if not isinstance(entry, dict):
                raise RAGServiceError(
                    f"FAQ entry {faq_number} must be a JSON object."
                )
            question = entry.get("question")
            answer = entry.get("answer")
            if not isinstance(question, str) or not question.strip():
                raise RAGServiceError(
                    f"FAQ entry {faq_number} must have a non-empty question."
                )
            if not isinstance(answer, str) or not answer.strip():
                raise RAGServiceError(
                    f"FAQ entry {faq_number} must have a non-empty answer."
                )
            content = f"Question: {question.strip()}\nAnswer: {answer.strip()}"
            citation = f"{source}, FAQ {faq_number}"
            stable_id = hashlib.sha256(
                f"{source}|{faq_number}|{content}".encode("utf-8")
            ).hexdigest()
            documents.append({
                "id": stable_id,
                "text": content,
                "metadata": {
                    "source": source,
                    "page": 0,
                    "chunk": 0,
                    "citation": citation,
                    "question": question.strip(),
                    "answer": answer.strip(),
                },
            })
        return documents

    def _index_documents(self, documents):
        """Upsert current documents and delete records no longer in the source."""
        ids = [item["id"] for item in documents]
        texts = [item["text"] for item in documents]
        metadatas = [item["metadata"] for item in documents]
        existing = self.collection.get(include=["metadatas"])
        existing_ids = set(existing.get("ids") or [])
        if ids:
            self.collection.upsert(ids=ids, documents=texts, metadatas=metadatas)
        stale_ids = existing_ids.difference(ids)
        if stale_ids:
            self.collection.delete(ids=sorted(stale_ids))

    def retrieve(self, question, top_k=4):
        """Return the closest PDF chunks and their source/page citations."""
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")
        count = self.collection.count()
        if count == 0:
            return []

        matches = self.collection.query(
            query_texts=[question],
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        documents = matches.get("documents", [[]])[0]
        metadatas = matches.get("metadatas", [[]])[0]
        distances = matches.get("distances", [[]])[0]
        return [
            {
                "text": text,
                "source": metadata["source"],
                "page": metadata["page"],
                "citation": metadata.get(
                    "citation",
                    f"{metadata['source']}, page {metadata['page']}",
                ),
                "distance": distance,
            }
            for text, metadata, distance in zip(documents, metadatas, distances)
            if distance <= self.max_retrieval_distance
        ]

    def retrieve_faq(self, question):
        """Retrieve the closest curated FAQ record using cosine distance."""
        if not isinstance(question, str) or not question.strip():
            return None

        matches = self.collection.query(
            query_texts=[question.strip()],
            n_results=1,
            where={"source": self.faq_json_path.name},
            include=["metadatas", "distances"],
        )
        metadatas = matches.get("metadatas") or [[]]
        distances = matches.get("distances") or [[]]
        if not metadatas[0] or not distances[0]:
            return None

        metadata = metadatas[0][0]
        if distances[0][0] > self.max_retrieval_distance:
            return None
        if not isinstance(metadata, dict):
            raise RAGServiceError("The matched clinic FAQ has invalid metadata.")
        answer = metadata.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            raise RAGServiceError("The matched clinic FAQ has no answer.")

        return {
            "question": metadata.get("question", "").strip(),
            "answer": answer.strip(),
            "citation": metadata.get("citation", "medical_faq.json"),
            "distance": float(distances[0][0]),
        }

    def answer_faq(self, question):
        """Compatibility wrapper for callers that need only the stored answer."""
        match = self.retrieve_faq(question)
        if match is None:
            return (
                "I couldn't find a matching clinic FAQ. Try asking about "
                "clinic hours, location, specialties, or appointments."
            )
        return match["answer"]

    @staticmethod
    def _format_source_excerpts(passages):
        """Format retrieved passages with their citations for display."""
        return "\n\n".join(
            f"[{passage['citation']}]\n{passage['text']}"
            for passage in passages
        )

    def answer_from_sources(self, question):
        """Return cited retrieved text without requiring an Ollama service."""
        if not isinstance(question, str) or not question.strip():
            return "Please enter a question about the clinic."

        passages = self.retrieve(question.strip())
        if not passages:
            return (
                "I couldn't find relevant information in the clinic documents. "
                "Please contact the clinic directly for help."
            )
        return (
            "Here is information retrieved from the clinic references:\n\n"
            f"{self._format_source_excerpts(passages)}"
        )

    def answer(self, question):
        """Retrieve relevant PDF passages and return their cited excerpts."""
        if not isinstance(question, str) or not question.strip():
            return "Please enter a question about the clinic."

        passages = self.retrieve(question.strip())
        if not passages:
            return (
                "I couldn't find relevant information in the clinic documents. "
                "Please contact the clinic directly for help."
            )
        return (
            "Here is information retrieved from the clinic references:\n\n"
            f"{self._format_source_excerpts(passages)}"
        )
