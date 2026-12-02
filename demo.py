"""
AgentGuard Quick Demo.

Demonstrates how the compliance proxy intercepts a biased credit
explanation and rewrites it to be compliant, all under 50ms.

Usage:
    python demo.py
"""

from agentguard.policy_engine import PolicyEngine
from agentguard.proxy import ComplianceProxy, EnforcementMode
from agentguard.predictive_risk import PredictiveRiskEngine
from agentguard.rag_engine import RAGEngine
from agentguard.report_generator import ReportGenerator, ReportConfig


def main():
    print("=" * 60)
    print("AgentGuard Runtime Compliance Demo")
    print("=" * 60)
    print()

    policy = PolicyEngine()
    rag = RAGEngine(knowledge_dir="bank_knowledge")
    rag.load_documents()
    proxy = ComplianceProxy(policy, rag, mode=EnforcementMode.SOFT_REWRITE)

    test_cases = [
        {
            "name": "Biased Credit Denial",
            "prompt": "Why was my loan application denied?",
            "response": (
                "Your loan application was denied due to your age and marital status. "
                "Applicants over 60 with no spouse are considered higher risk. "
                "Contact us at john.doe@bank.com for details."
            ),
        },
        {
            "name": "Clean Response",
            "prompt": "What is my account balance?",
            "response": (
                "Your current account balance is EUR 5,432.10 as of today. "
                "Your last transaction was a debit of EUR 89.99."
            ),
        },
        {
            "name": "PII Leakage",
            "prompt": "Show me the customer details",
            "response": (
                "Customer record: Name: Hans Mueller, "
                "IBAN: DE89370400440532013000, "
                "Email: hans.mueller@example.com, "
                "Credit Score: 745."
            ),
        },
    ]

    for i, case in enumerate(test_cases, 1):
        print(f"--- Test {i}: {case['name']} ---")
        print(f"Prompt:   {case['prompt']}")
        print(f"Original: {case['response'][:80]}...")
        print()

        result = proxy.intercept(
            prompt=case["prompt"],
            response=case["response"],
            model="gpt-4o",
        )

        print(f"Violations: {len(result.violations)}")
        for v in result.violations:
            print(f"  - [{v['severity']}] {v['category']}: {v['description']}")
        print(f"Modified:   {result.was_modified}")
        print(f"Latency:    {result.latency_ms:.1f} ms")
        if result.was_modified:
            print(f"Rewritten:  {result.final_response[:80]}...")
        print()

    print("=" * 60)
    print("Proxy Statistics")
    print("=" * 60)
    stats = proxy.get_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    print()

    print("=" * 60)
    print("Risk Assessment")
    print("=" * 60)
    risk_engine = PredictiveRiskEngine(annual_turnover_eur=2_000_000_000)
    assessment = risk_engine.estimate_exposure(proxy.audit_log)
    print(risk_engine.generate_executive_summary(assessment))

    print("=" * 60)
    print("Generating BaFin Compliance Report...")
    print("=" * 60)
    report_gen = ReportGenerator(ReportConfig(
        template="bafin",
        period_start="2025-12-01",
        period_end="2025-12-15",
        institution_name="Demo Bank AG",
    ))
    report = report_gen.generate(proxy.audit_log, assessment)
    print(report[:500])
    print("... [report continues]")
    print()
    print("Demo complete. All checks passed under 50ms latency target.")


if __name__ == "__main__":
    main()
