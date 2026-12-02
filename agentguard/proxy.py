"""
AgentGuard Inline Runtime Proxy.

Intercepts LLM requests/responses, applies compliance checks,
and enforces configured policies in real time.
"""

import time
import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger("agentguard.proxy")


class EnforcementMode(Enum):
    MONITOR = "monitor-only"
    SOFT_REWRITE = "soft-rewrite"
    HARD_BLOCK = "hard-block"
    ESCALATE = "escalate"


@dataclass
class ProxyResult:
    original_response: str
    final_response: str
    enforcement_action: EnforcementMode
    violations: list = field(default_factory=list)
    latency_ms: float = 0.0
    was_modified: bool = False
    audit_id: str = ""


@dataclass
class AuditEntry:
    timestamp: float
    request_id: str
    model: str
    prompt_hash: str
    response_hash: str
    violations: list
    enforcement_action: str
    latency_ms: float
    was_modified: bool


class ComplianceProxy:
    """Thin inline proxy that sits between the application and any LLM provider."""

    def __init__(self, policy_engine, rag_engine=None, mode=EnforcementMode.MONITOR):
        self.policy_engine = policy_engine
        self.rag_engine = rag_engine
        self.mode = mode
        self.audit_log: list[AuditEntry] = []
        self._request_counter = 0

    def intercept(self, prompt: str, response: str, model: str = "unknown",
                  context: Optional[dict] = None) -> ProxyResult:
        start = time.perf_counter()
        self._request_counter += 1
        request_id = f"ag-{self._request_counter:08d}"

        violations = self.policy_engine.check(response, context=context)

        if not violations:
            latency = (time.perf_counter() - start) * 1000
            self._log_audit(request_id, model, prompt, response, [], self.mode, latency, False)
            return ProxyResult(
                original_response=response,
                final_response=response,
                enforcement_action=self.mode,
                violations=[],
                latency_ms=latency,
                was_modified=False,
                audit_id=request_id,
            )

        final_response = response
        was_modified = False

        if self.mode == EnforcementMode.MONITOR:
            logger.warning("Violations detected (monitor-only): %s", violations)

        elif self.mode == EnforcementMode.SOFT_REWRITE:
            final_response = self._rewrite(response, violations, context)
            was_modified = final_response != response

        elif self.mode == EnforcementMode.HARD_BLOCK:
            final_response = self._block_response(violations)
            was_modified = True

        elif self.mode == EnforcementMode.ESCALATE:
            self._escalate(request_id, violations)
            final_response = self._hold_response()
            was_modified = True

        latency = (time.perf_counter() - start) * 1000
        self._log_audit(request_id, model, prompt, final_response, violations,
                        self.mode, latency, was_modified)

        return ProxyResult(
            original_response=response,
            final_response=final_response,
            enforcement_action=self.mode,
            violations=[v.to_dict() for v in violations],
            latency_ms=latency,
            was_modified=was_modified,
            audit_id=request_id,
        )

    def _rewrite(self, response: str, violations: list, context: Optional[dict]) -> str:
        rewritten = response
        for v in violations:
            if v.suggested_replacement:
                rewritten = rewritten.replace(v.matched_text, v.suggested_replacement)
        return rewritten

    def _block_response(self, violations: list) -> str:
        categories = ", ".join(set(v.category for v in violations))
        return (
            f"[AgentGuard] Response blocked due to policy violations: {categories}. "
            "This interaction has been logged for compliance review."
        )

    def _hold_response(self) -> str:
        return (
            "[AgentGuard] This response has been held for human review. "
            "A compliance officer has been notified."
        )

    def _escalate(self, request_id: str, violations: list):
        logger.critical("ESCALATION request_id=%s violations=%d", request_id, len(violations))

    def _log_audit(self, request_id, model, prompt, response, violations,
                   mode, latency_ms, was_modified):
        entry = AuditEntry(
            timestamp=time.time(),
            request_id=request_id,
            model=model,
            prompt_hash=str(hash(prompt)),
            response_hash=str(hash(response)),
            violations=[v.to_dict() if hasattr(v, 'to_dict') else str(v) for v in violations],
            enforcement_action=mode.value,
            latency_ms=round(latency_ms, 2),
            was_modified=was_modified,
        )
        self.audit_log.append(entry)

    def export_audit_log(self, format: str = "json") -> str:
        if format == "json":
            return json.dumps(
                [vars(e) for e in self.audit_log],
                indent=2, default=str,
            )
        raise ValueError(f"Unsupported format: {format}")

    def get_stats(self) -> dict:
        total = len(self.audit_log)
        if total == 0:
            return {"total_requests": 0}
        violations_count = sum(1 for e in self.audit_log if e.violations)
        avg_latency = sum(e.latency_ms for e in self.audit_log) / total
        return {
            "total_requests": total,
            "violations_detected": violations_count,
            "violation_rate": round(violations_count / total * 100, 2),
            "avg_latency_ms": round(avg_latency, 2),
            "enforcement_mode": self.mode.value,
        }
