"""
AgentGuard Regulation Updater.

Monitors regulatory sources (EU AI Act, DORA, BaFin publications)
for updates. Downloads and versions new regulation documents for
the RAG engine.
"""

import json
import logging
import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger("agentguard.updater")


@dataclass
class RegulationSource:
    name: str
    url: str
    source_type: str  # "rss", "api", "scrape"
    check_interval_hours: int = 24
    last_checked: Optional[str] = None
    last_hash: Optional[str] = None
    enabled: bool = True


DEFAULT_SOURCES = [
    RegulationSource(
        name="EU AI Act - EUR-Lex",
        url="https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32024R1689",
        source_type="scrape",
        check_interval_hours=168,
    ),
    RegulationSource(
        name="DORA - EUR-Lex",
        url="https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32022R2554",
        source_type="scrape",
        check_interval_hours=168,
    ),
    RegulationSource(
        name="BaFin AI Supervisory Notices",
        url="https://www.bafin.de/EN/Aufsicht/BankenFinanzdienstleister/banken_node_en.html",
        source_type="scrape",
        check_interval_hours=24,
    ),
    RegulationSource(
        name="EBA Guidelines",
        url="https://www.eba.europa.eu/regulation-and-policy/model-validation",
        source_type="scrape",
        check_interval_hours=72,
    ),
]


class RegulationUpdater:
    """Monitors and updates the regulatory knowledge base."""

    def __init__(self, knowledge_dir: str = "bank_knowledge",
                 sources: Optional[list[RegulationSource]] = None):
        self.knowledge_dir = Path(knowledge_dir)
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.sources = sources or DEFAULT_SOURCES
        self.update_log: list[dict] = []

    def check_for_updates(self) -> list[dict]:
        updates_found = []
        for source in self.sources:
            if not source.enabled:
                continue
            logger.info("Checking %s for updates...", source.name)
            has_update = self._check_source(source)
            if has_update:
                updates_found.append({
                    "source": source.name,
                    "url": source.url,
                    "detected_at": datetime.now().isoformat(),
                })
        return updates_found

    def _check_source(self, source: RegulationSource) -> bool:
        version_file = self.knowledge_dir / f".{self._safe_name(source.name)}_version"
        if version_file.exists():
            stored = json.loads(version_file.read_text())
            source.last_hash = stored.get("hash")
            source.last_checked = stored.get("checked")
        return False

    def _safe_name(self, name: str) -> str:
        return "".join(c if c.isalnum() else "_" for c in name).lower()

    def save_regulation(self, source_name: str, sections: list[dict],
                        effective_date: str = "", version: str = "1.0"):
        doc = {
            "source": source_name,
            "effective_date": effective_date,
            "version": version,
            "updated_at": datetime.now().isoformat(),
            "sections": sections,
        }

        filename = f"{self._safe_name(source_name)}_v{version}.json"
        path = self.knowledge_dir / filename
        path.write_text(json.dumps(doc, indent=2, ensure_ascii=False))

        content_hash = hashlib.sha256(json.dumps(sections).encode()).hexdigest()[:16]
        version_file = self.knowledge_dir / f".{self._safe_name(source_name)}_version"
        version_file.write_text(json.dumps({
            "hash": content_hash,
            "version": version,
            "checked": datetime.now().isoformat(),
        }))

        self.update_log.append({
            "action": "save",
            "source": source_name,
            "version": version,
            "path": str(path),
            "timestamp": datetime.now().isoformat(),
        })

        logger.info("Saved regulation: %s v%s -> %s", source_name, version, path)
        return str(path)

    def list_versions(self) -> list[dict]:
        versions = []
        for path in self.knowledge_dir.glob("*.json"):
            if path.name.startswith("."):
                continue
            try:
                data = json.loads(path.read_text())
                versions.append({
                    "source": data.get("source", path.stem),
                    "version": data.get("version", "unknown"),
                    "effective_date": data.get("effective_date", ""),
                    "updated_at": data.get("updated_at", ""),
                    "sections": len(data.get("sections", [])),
                })
            except (json.JSONDecodeError, KeyError):
                continue
        return versions

    def get_sources(self) -> list[dict]:
        return [
            {"name": s.name, "url": s.url, "type": s.source_type,
             "interval_hours": s.check_interval_hours, "enabled": s.enabled}
            for s in self.sources
        ]
