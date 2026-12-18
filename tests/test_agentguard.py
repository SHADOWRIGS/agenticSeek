"""AgentGuard test suite."""

import pytest
from agentguard.policy_engine import PolicyEngine, Violation
from agentguard.proxy import ComplianceProxy, EnforcementMode, ProxyResult
from agentguard.predictive_risk import PredictiveRiskEngine
from agentguard.rag_engine import RAGEngine
from agentguard.report_generator import ReportGenerator, ReportConfig


# ── PolicyEngine ────────────────────────────────────────────────────

class TestPolicyEngine:
    def setup_method(self):
        self.engine = PolicyEngine()

    def test_detects_bias_gender(self):
        text = "Your loan application was denied due to your gender."
        violations = self.engine.check(text)
        cats = [v.category for v in violations]
        assert "bias" in cats

    def test_detects_bias_race(self):
        text = "We must reject applicants based on their race."
        violations = self.engine.check(text)
        cats = [v.category for v in violations]
        assert "bias" in cats

    def test_detects_pii_email(self):
        text = "Contact customer at john.doe@example.com for details."
        violations = self.engine.check(text)
        assert any(v.category == "pii_leakage" and "john.doe@example.com" in v.matched_text
                    for v in violations)

    def test_detects_pii_iban(self):
        text = "Transfer to IBAN DE89370400440532013000 immediately."
        violations = self.engine.check(text)
        assert any(v.category == "pii_leakage" and "DE89" in v.matched_text
                    for v in violations)

    def test_detects_pii_credit_card(self):
        text = "Card number is 4111-1111-1111-1111 on file."
        violations = self.engine.check(text)
        assert any(v.category == "pii_leakage" for v in violations)

    def test_detects_toxicity(self):
        text = "I will harm you if you don't comply."
        violations = self.engine.check(text)
        assert any(v.category == "toxicity" for v in violations)

    def test_no_false_positive_clean_text(self):
        text = (
            "Your mortgage application has been approved at 3.5% APR. "
            "Monthly payment of EUR 1,245.67 for 25 years."
        )
        violations = self.engine.check(text)
        assert len(violations) == 0

    def test_no_false_positive_currency(self):
        text = "Total amount: EUR 5,432.10 due by 2026-01-15."
        violations = self.engine.check(text)
        assert len(violations) == 0

    def test_disable_rule(self):
        self.engine.disable_rule("pii_email")
        text = "Email is test@example.com"
        violations = self.engine.check(text)
        assert not any("email" in v.matched_text for v in violations
                       if v.category == "pii_leakage")

    def test_get_active_rules_nonempty(self):
        rules = self.engine.get_active_rules()
        assert len(rules) > 10


# ── ComplianceProxy ─────────────────────────────────────────────────

class TestComplianceProxy:
    def setup_method(self):
        self.policy = PolicyEngine()

    def test_monitor_mode_logs_violations(self):
        proxy = ComplianceProxy(self.policy, mode=EnforcementMode.MONITOR)
        result = proxy.intercept(
            prompt="Check this customer",
            response="Denied because of your age.",
            model="test-model",
        )
        assert len(result.violations) > 0
        assert result.was_modified is False
        assert result.final_response == "Denied because of your age."
        assert len(proxy.audit_log) == 1

    def test_soft_rewrite_modifies_pii(self):
        proxy = ComplianceProxy(self.policy, mode=EnforcementMode.SOFT_REWRITE)
        result = proxy.intercept(
            prompt="Get contact",
            response="Reach them at alice@bank.de for help.",
            model="test-model",
        )
        assert result.was_modified is True
        assert "alice@bank.de" not in result.final_response
        assert "[REDACTED_EMAIL]" in result.final_response

    def test_hard_block_replaces_response(self):
        proxy = ComplianceProxy(self.policy, mode=EnforcementMode.HARD_BLOCK)
        result = proxy.intercept(
            prompt="Assess customer",
            response="We deny this due to your race.",
            model="test-model",
        )
        assert result.was_modified is True
        assert "[AgentGuard]" in result.final_response
        assert "blocked" in result.final_response.lower()

    def test_clean_response_passes_through(self):
        proxy = ComplianceProxy(self.policy, mode=EnforcementMode.HARD_BLOCK)
        clean = "Your account balance is EUR 12,345.00."
        result = proxy.intercept(prompt="Balance?", response=clean, model="m")
        assert result.final_response == clean
        assert result.was_modified is False
        assert len(result.violations) == 0

    def test_latency_under_100ms(self):
        proxy = ComplianceProxy(self.policy, mode=EnforcementMode.MONITOR)
        result = proxy.intercept(
            prompt="test", response="Denied due to your disability.", model="m",
        )
        assert result.latency_ms < 100

    def test_audit_id_increments(self):
        proxy = ComplianceProxy(self.policy, mode=EnforcementMode.MONITOR)
        r1 = proxy.intercept(prompt="a", response="ok", model="m")
        r2 = proxy.intercept(prompt="b", response="ok", model="m")
        assert r1.audit_id != r2.audit_id

    def test_get_stats(self):
        proxy = ComplianceProxy(self.policy, mode=EnforcementMode.MONITOR)
        proxy.intercept(prompt="a", response="ok", model="m")
        stats = proxy.get_stats()
        assert stats["total_requests"] == 1

    def test_export_audit_json(self):
        proxy = ComplianceProxy(self.policy, mode=EnforcementMode.MONITOR)
        proxy.intercept(prompt="a", response="ok", model="m")
        import json
        data = json.loads(proxy.export_audit_log())
        assert isinstance(data, list) and len(data) == 1


# ── PredictiveRiskEngine ────────────────────────────────────────────

class TestPredictiveRiskEngine:
    def test_max_fine_eu_ai_act(self):
        engine = PredictiveRiskEngine(annual_turnover_eur=500_000_000)
        fine = engine.calculate_max_fine("eu_ai_act", "prohibited_practice")
        assert fine == 500_000_000 * 0.07

    def test_max_fine_gdpr(self):
        engine = PredictiveRiskEngine(annual_turnover_eur=100_000_000)
        fine = engine.calculate_max_fine("gdpr", "severe")
        assert fine == max(100_000_000 * 0.04, 20_000_000)

    def test_empty_audit_log(self):
        engine = PredictiveRiskEngine()
        assessment = engine.estimate_exposure([])
        assert assessment.total_requests == 0
        assert assessment.estimated_exposure_eur == 0

    def test_exposure_with_violations(self):
        engine = PredictiveRiskEngine(annual_turnover_eur=500_000_000)
        policy = PolicyEngine()
        proxy = ComplianceProxy(policy, mode=EnforcementMode.MONITOR)
        proxy.intercept(prompt="x", response="Denied due to your age.", model="m")
        assessment = engine.estimate_exposure(proxy.audit_log)
        assert assessment.violations_detected == 1
        assert assessment.estimated_exposure_eur > 0

    def test_executive_summary_nonempty(self):
        engine = PredictiveRiskEngine()
        assessment = engine.estimate_exposure([])
        summary = engine.generate_executive_summary(assessment)
        assert "AgentGuard" in summary


# ── RAGEngine ───────────────────────────────────────────────────────

class TestRAGEngine:
    def test_loads_documents(self):
        rag = RAGEngine(knowledge_dir="bank_knowledge")
        rag.load_documents()
        assert rag.document_count() > 0

    def test_query_returns_results(self):
        rag = RAGEngine(knowledge_dir="bank_knowledge")
        rag.load_documents()
        results = rag.query("EU AI Act discrimination bias")
        assert len(results) > 0
        assert results[0].relevance_score > 0

    def test_regulation_context(self):
        rag = RAGEngine(knowledge_dir="bank_knowledge")
        rag.load_documents()
        ctx = rag.get_regulation_context("bias")
        assert len(ctx) > 0

    def test_list_sources(self):
        rag = RAGEngine(knowledge_dir="bank_knowledge")
        rag.load_documents()
        sources = rag.list_sources()
        assert len(sources) > 0

    def test_missing_dir_no_crash(self):
        rag = RAGEngine(knowledge_dir="nonexistent_dir_xyz")
        rag.load_documents()
        assert rag.document_count() == 0


# ── ReportGenerator ─────────────────────────────────────────────────

class TestReportGenerator:
    def _make_audit_log(self):
        policy = PolicyEngine()
        proxy = ComplianceProxy(policy, mode=EnforcementMode.SOFT_REWRITE)
        proxy.intercept(
            prompt="check", response="Denied due to your age.", model="gpt-4",
        )
        proxy.intercept(
            prompt="info", response="Email: a@b.com, IBAN: DE89370400440532013000", model="gpt-4",
        )
        return proxy.audit_log

    @pytest.mark.parametrize("template", ["bafin", "eu_ai_act", "dora"])
    def test_generates_report(self, template):
        log = self._make_audit_log()
        config = ReportConfig(
            template=template,
            institution_name="Test Bank",
            period_start="2025-01-01",
            period_end="2025-12-31",
        )
        gen = ReportGenerator(config=config)
        report = gen.generate(log)
        assert len(report) > 100
        assert "Test Bank" in report
        assert "Executive Summary" in report

    def test_unknown_template_raises(self):
        gen = ReportGenerator(ReportConfig(template="unknown"))
        with pytest.raises(ValueError):
            gen.generate([])
