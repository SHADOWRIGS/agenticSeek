"""
AgentGuard RAG Engine.

Retrieval-Augmented Generation over regulatory documents (EU AI Act,
DORA, BaFin memos) and internal bank policies. Provides context for
compliance checks and report generation.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger("agentguard.rag")


@dataclass
class RegulationChunk:
    source: str
    section: str
    text: str
    effective_date: str = ""
    version: str = ""
    relevance_score: float = 0.0


class RAGEngine:
    """Retrieval engine over regulatory and policy documents."""

    def __init__(self, knowledge_dir: str = "bank_knowledge"):
        self.knowledge_dir = Path(knowledge_dir)
        self.documents: list[RegulationChunk] = []
        self._index_built = False

    def load_documents(self):
        if not self.knowledge_dir.exists():
            logger.warning("Knowledge directory not found: %s", self.knowledge_dir)
            return

        for path in self.knowledge_dir.glob("**/*.json"):
            try:
                data = json.loads(path.read_text())
                for section in data.get("sections", []):
                    self.documents.append(RegulationChunk(
                        source=data.get("source", path.stem),
                        section=section.get("title", ""),
                        text=section.get("text", ""),
                        effective_date=data.get("effective_date", ""),
                        version=data.get("version", "1.0"),
                    ))
            except (json.JSONDecodeError, KeyError) as e:
                logger.error("Failed to load %s: %s", path, e)

        for path in self.knowledge_dir.glob("**/*.txt"):
            text = path.read_text()
            self.documents.append(RegulationChunk(
                source=path.stem,
                section="full",
                text=text,
            ))

        self._index_built = True
        logger.info("Loaded %d document chunks from %s", len(self.documents), self.knowledge_dir)

    def query(self, query: str, top_k: int = 5) -> list[RegulationChunk]:
        if not self._index_built:
            self.load_documents()

        query_terms = set(query.lower().split())
        scored = []
        for doc in self.documents:
            doc_terms = set(doc.text.lower().split())
            overlap = len(query_terms & doc_terms)
            if overlap > 0:
                score = overlap / max(len(query_terms), 1)
                doc.relevance_score = score
                scored.append(doc)

        scored.sort(key=lambda d: d.relevance_score, reverse=True)
        return scored[:top_k]

    def get_regulation_context(self, violation_category: str) -> list[RegulationChunk]:
        mapping = {
            "bias": ["EU AI Act", "discrimination", "protected", "fairness"],
            "pii_leakage": ["GDPR", "personal data", "data protection", "privacy"],
            "vendor_risk": ["BaFin", "vendor", "concentration", "outsourcing", "DORA"],
            "hallucination": ["accuracy", "reliability", "transparency", "AI Act"],
            "toxicity": ["harmful", "prohibited", "safety", "AI Act Art. 5"],
        }
        terms = mapping.get(violation_category, [violation_category])
        return self.query(" ".join(terms))

    def document_count(self) -> int:
        return len(self.documents)

    def list_sources(self) -> list[str]:
        return sorted(set(d.source for d in self.documents))
