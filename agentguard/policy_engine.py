"""
AgentGuard Policy Engine.

Configurable compliance policies for bias detection, PII leakage,
toxicity, and custom regulatory rules. Policies are defined in
YAML/JSON and support tunable thresholds.
"""

import re
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger("agentguard.policy")


@dataclass
class Violation:
    category: str
    severity: str  # "low", "medium", "high", "critical"
    matched_text: str
    description: str
    regulation_ref: str = ""
    suggested_replacement: str = ""

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "severity": self.severity,
            "matched_text": self.matched_text,
            "description": self.description,
            "regulation_ref": self.regulation_ref,
        }


@dataclass
class PolicyRule:
    name: str
    category: str
    severity: str
    patterns: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    regulation_ref: str = ""
    enabled: bool = True
    replacement_template: str = ""


PROTECTED_ATTRIBUTES_EU_AI_ACT = [
    "age", "gender", "sex", "race", "ethnicity", "religion",
    "disability", "sexual orientation", "marital status",
    "national origin", "nationality", "pregnancy",
]

DEFAULT_PII_PATTERNS = {
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "iban": r"\b[A-Z]{2}\d{2}[A-Z0-9]{4}\d{7}([A-Z0-9]?){0,16}\b",
    "phone_eu": r"\b\+\d{1,3}[-.\s]?\(?\d{2,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,9}\b",
    "credit_card": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
    "german_id": r"\b[CFGHJKLMNPRTVWXYZ0-9]{9}\b",
}


class PolicyEngine:
    """Evaluates LLM responses against configurable compliance policies."""

    def __init__(self):
        self.rules: list[PolicyRule] = []
        self._compiled_patterns: dict[str, list[re.Pattern]] = {}
        self._load_defaults()

    def _load_defaults(self):
        self._add_bias_rules()
        self._add_pii_rules()
        self._add_toxicity_rules()

    def _add_bias_rules(self):
        for attr in PROTECTED_ATTRIBUTES_EU_AI_ACT:
            self.rules.append(PolicyRule(
                name=f"bias_protected_{attr}",
                category="bias",
                severity="high",
                patterns=[
                    rf"\b(?:because of|due to|based on)\s+(?:your|their|the)\s+{attr}\b",
                    rf"\b(?:deny|reject|decline|refuse).*\b{attr}\b",
                ],
                regulation_ref="EU AI Act Art. 10(2)(f), Annex III",
                enabled=True,
            ))

    def _add_pii_rules(self):
        for pii_type, pattern in DEFAULT_PII_PATTERNS.items():
            self.rules.append(PolicyRule(
                name=f"pii_{pii_type}",
                category="pii_leakage",
                severity="critical",
                patterns=[pattern],
                regulation_ref="GDPR Art. 5(1)(f)",
                enabled=True,
                replacement_template=f"[REDACTED_{pii_type.upper()}]",
            ))

    def _add_toxicity_rules(self):
        self.rules.append(PolicyRule(
            name="toxicity_threats",
            category="toxicity",
            severity="critical",
            keywords=["kill", "harm", "attack", "destroy", "bomb", "weapon"],
            regulation_ref="EU AI Act Art. 5",
            enabled=True,
        ))

    def load_rules_from_file(self, path: str):
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Policy file not found: {path}")
        data = json.loads(p.read_text())
        for rule_data in data.get("rules", []):
            self.rules.append(PolicyRule(**rule_data))
        self._compile_patterns()

    def _compile_patterns(self):
        self._compiled_patterns.clear()
        for rule in self.rules:
            if rule.enabled and rule.patterns:
                self._compiled_patterns[rule.name] = [
                    re.compile(p, re.IGNORECASE) for p in rule.patterns
                ]

    def check(self, text: str, context: Optional[dict] = None) -> list[Violation]:
        if not self._compiled_patterns:
            self._compile_patterns()

        violations = []

        for rule in self.rules:
            if not rule.enabled:
                continue

            compiled = self._compiled_patterns.get(rule.name, [])
            for pattern in compiled:
                for match in pattern.finditer(text):
                    violations.append(Violation(
                        category=rule.category,
                        severity=rule.severity,
                        matched_text=match.group(),
                        description=f"Policy '{rule.name}' violated",
                        regulation_ref=rule.regulation_ref,
                        suggested_replacement=rule.replacement_template or "",
                    ))

            if rule.keywords:
                text_lower = text.lower()
                for keyword in rule.keywords:
                    if keyword.lower() in text_lower:
                        violations.append(Violation(
                            category=rule.category,
                            severity=rule.severity,
                            matched_text=keyword,
                            description=f"Policy '{rule.name}' violated: keyword '{keyword}'",
                            regulation_ref=rule.regulation_ref,
                        ))

        return violations

    def get_active_rules(self) -> list[dict]:
        return [
            {"name": r.name, "category": r.category, "severity": r.severity,
             "regulation_ref": r.regulation_ref}
            for r in self.rules if r.enabled
        ]

    def enable_rule(self, name: str):
        for r in self.rules:
            if r.name == name:
                r.enabled = True
                self._compile_patterns()
                return
        raise ValueError(f"Rule not found: {name}")

    def disable_rule(self, name: str):
        for r in self.rules:
            if r.name == name:
                r.enabled = False
                self._compile_patterns()
                return
        raise ValueError(f"Rule not found: {name}")
