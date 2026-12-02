"""
AgentGuard Predictive Risk Engine.

Calculates potential fine exposure, incident probability, and ROI
metrics for compliance dashboards. Provides data for the executive
risk dashboard showing cost avoidance.
"""

import logging
from dataclasses import dataclass
from datetime import datetime

logger = logging.getLogger("agentguard.risk")


FINE_SCHEDULES = {
    "eu_ai_act": {
        "prohibited_practice": {"max_pct_turnover": 0.07, "max_fixed_eur": 35_000_000},
        "high_risk_violation": {"max_pct_turnover": 0.03, "max_fixed_eur": 15_000_000},
        "data_governance": {"max_pct_turnover": 0.015, "max_fixed_eur": 7_500_000},
    },
    "gdpr": {
        "standard": {"max_pct_turnover": 0.02, "max_fixed_eur": 10_000_000},
        "severe": {"max_pct_turnover": 0.04, "max_fixed_eur": 20_000_000},
    },
    "dora": {
        "ict_risk": {"max_pct_turnover": 0.02, "max_fixed_eur": 10_000_000},
        "reporting_failure": {"max_pct_turnover": 0.01, "max_fixed_eur": 5_000_000},
    },
}


@dataclass
class RiskAssessment:
    total_requests: int
    violations_detected: int
    violations_blocked: int
    estimated_exposure_eur: float
    estimated_savings_eur: float
    incident_rate_pct: float
    roi_multiple: float
    assessment_period: str
    regulations_covered: list


@dataclass
class ExposureBreakdown:
    regulation: str
    violation_type: str
    incident_count: int
    max_fine_eur: float
    expected_fine_eur: float
    probability: float


class PredictiveRiskEngine:
    """Estimates fine exposure and calculates ROI from compliance enforcement."""

    def __init__(self, annual_turnover_eur: float = 500_000_000):
        self.annual_turnover = annual_turnover_eur

    def calculate_max_fine(self, regulation: str, violation_type: str) -> float:
        schedule = FINE_SCHEDULES.get(regulation, {}).get(violation_type)
        if not schedule:
            return 0.0
        pct_fine = self.annual_turnover * schedule["max_pct_turnover"]
        return max(pct_fine, schedule["max_fixed_eur"])

    def estimate_exposure(self, audit_log: list, period_days: int = 365) -> RiskAssessment:
        total = len(audit_log)
        if total == 0:
            return RiskAssessment(
                total_requests=0, violations_detected=0, violations_blocked=0,
                estimated_exposure_eur=0, estimated_savings_eur=0,
                incident_rate_pct=0, roi_multiple=0,
                assessment_period=f"{period_days} days",
                regulations_covered=[],
            )

        violations = [e for e in audit_log if e.violations]
        blocked = [e for e in violations if e.was_modified]

        exposure_items = self._categorize_violations(violations)
        total_exposure = sum(item.expected_fine_eur for item in exposure_items)

        blocked_items = self._categorize_violations(blocked)
        total_savings = sum(item.expected_fine_eur for item in blocked_items)

        agentguard_annual_cost = 150_000
        roi = total_savings / agentguard_annual_cost if agentguard_annual_cost > 0 else 0

        return RiskAssessment(
            total_requests=total,
            violations_detected=len(violations),
            violations_blocked=len(blocked),
            estimated_exposure_eur=round(total_exposure, 2),
            estimated_savings_eur=round(total_savings, 2),
            incident_rate_pct=round(len(violations) / total * 100, 2),
            roi_multiple=round(roi, 1),
            assessment_period=f"{period_days} days",
            regulations_covered=list(FINE_SCHEDULES.keys()),
        )

    def _categorize_violations(self, entries: list) -> list[ExposureBreakdown]:
        category_counts: dict[str, int] = {}
        for entry in entries:
            for v in entry.violations:
                cat = v.get("category", "unknown") if isinstance(v, dict) else "unknown"
                category_counts[cat] = category_counts.get(cat, 0) + 1

        breakdowns = []
        category_to_regulation = {
            "bias": ("eu_ai_act", "high_risk_violation", 0.15),
            "pii_leakage": ("gdpr", "severe", 0.10),
            "toxicity": ("eu_ai_act", "prohibited_practice", 0.05),
            "vendor_risk": ("dora", "ict_risk", 0.08),
        }

        for category, count in category_counts.items():
            reg_info = category_to_regulation.get(category, ("eu_ai_act", "data_governance", 0.05))
            regulation, vtype, probability = reg_info
            max_fine = self.calculate_max_fine(regulation, vtype)
            breakdowns.append(ExposureBreakdown(
                regulation=regulation,
                violation_type=vtype,
                incident_count=count,
                max_fine_eur=max_fine,
                expected_fine_eur=max_fine * probability * min(count / 100, 1.0),
                probability=probability,
            ))

        return breakdowns

    def generate_executive_summary(self, assessment: RiskAssessment) -> str:
        return (
            f"AgentGuard Risk Assessment ({assessment.assessment_period})\n"
            f"{'=' * 50}\n"
            f"Total AI interactions monitored: {assessment.total_requests:,}\n"
            f"Compliance violations detected:  {assessment.violations_detected:,}\n"
            f"Violations blocked/rewritten:    {assessment.violations_blocked:,}\n"
            f"Incident rate:                   {assessment.incident_rate_pct}%\n"
            f"\n"
            f"Estimated regulatory exposure:   EUR {assessment.estimated_exposure_eur:,.0f}\n"
            f"Estimated savings (blocked):     EUR {assessment.estimated_savings_eur:,.0f}\n"
            f"ROI multiple:                    {assessment.roi_multiple}x\n"
            f"\n"
            f"Regulations covered: {', '.join(assessment.regulations_covered)}\n"
            f"Generated: {datetime.now().isoformat()}\n"
        )
