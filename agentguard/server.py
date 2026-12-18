"""
AgentGuard Compliance API Server.

FastAPI service exposing the runtime compliance proxy, risk assessment,
and report generation over HTTP.
"""

import logging
import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from enum import Enum
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agentguard import __version__
from agentguard.policy_engine import PolicyEngine
from agentguard.predictive_risk import PredictiveRiskEngine
from agentguard.proxy import ComplianceProxy, EnforcementMode
from agentguard.rag_engine import RAGEngine
from agentguard.report_generator import ReportConfig, ReportGenerator

logger = logging.getLogger("agentguard.server")

# ---------------------------------------------------------------------------
# Global engine instances — initialised in lifespan
# ---------------------------------------------------------------------------
proxy: ComplianceProxy | None = None
risk_engine: PredictiveRiskEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global proxy, risk_engine

    knowledge_dir = os.getenv("AGENTGUARD_KNOWLEDGE_DIR", "bank_knowledge")
    mode_str = os.getenv("AGENTGUARD_MODE", "monitor-only")
    turnover = float(os.getenv("AGENTGUARD_TURNOVER_EUR", "500000000"))

    mode = EnforcementMode(mode_str)
    policy = PolicyEngine()
    rag = RAGEngine(knowledge_dir=knowledge_dir)
    rag.load_documents()

    proxy = ComplianceProxy(policy_engine=policy, rag_engine=rag, mode=mode)
    risk_engine = PredictiveRiskEngine(annual_turnover_eur=turnover)

    logger.info("AgentGuard v%s ready — mode=%s, docs=%d",
                __version__, mode.value, rag.document_count())
    yield
    logger.info("AgentGuard shutting down")


app = FastAPI(
    title="AgentGuard",
    description="Runtime Compliance Layer for Agentic AI in Regulated Industries",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class ModeEnum(str, Enum):
    monitor = "monitor-only"
    soft_rewrite = "soft-rewrite"
    hard_block = "hard-block"
    escalate = "escalate"


class InterceptRequest(BaseModel):
    prompt: str
    response: str
    model: str = "unknown"
    mode: Optional[ModeEnum] = None


class InterceptResponse(BaseModel):
    audit_id: str
    final_response: str
    was_modified: bool
    enforcement_action: str
    violations: list
    latency_ms: float


class RiskRequest(BaseModel):
    period_days: int = Field(default=365, ge=1, le=3650)


class ReportRequest(BaseModel):
    template: str = Field(default="bafin", pattern="^(bafin|eu_ai_act|dora)$")
    institution_name: str = ""
    period_start: str = ""
    period_end: str = ""


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    return {
        "name": "AgentGuard",
        "version": __version__,
        "description": "Runtime Compliance Layer for Agentic AI",
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "version": __version__,
        "timestamp": datetime.utcnow().isoformat(),
        "mode": proxy.mode.value if proxy else "uninitialised",
    }


@app.post("/v1/intercept", response_model=InterceptResponse)
async def intercept(req: InterceptRequest):
    if not proxy:
        raise HTTPException(503, "Proxy not initialised")

    active_proxy = proxy
    if req.mode and EnforcementMode(req.mode.value) != proxy.mode:
        active_proxy = ComplianceProxy(
            policy_engine=proxy.policy_engine,
            rag_engine=proxy.rag_engine,
            mode=EnforcementMode(req.mode.value),
        )

    result = active_proxy.intercept(
        prompt=req.prompt, response=req.response, model=req.model,
    )

    if active_proxy is not proxy:
        proxy.audit_log.extend(active_proxy.audit_log)

    return InterceptResponse(
        audit_id=result.audit_id,
        final_response=result.final_response,
        was_modified=result.was_modified,
        enforcement_action=result.enforcement_action.value,
        violations=result.violations,
        latency_ms=round(result.latency_ms, 2),
    )


@app.get("/v1/stats")
async def stats():
    if not proxy:
        raise HTTPException(503, "Proxy not initialised")
    return proxy.get_stats()


@app.get("/v1/audit")
async def audit(limit: int = 100):
    if not proxy:
        raise HTTPException(503, "Proxy not initialised")
    entries = proxy.audit_log[-limit:]
    return [
        {
            "request_id": e.request_id,
            "timestamp": e.timestamp,
            "model": e.model,
            "enforcement_action": e.enforcement_action,
            "violations": len(e.violations),
            "latency_ms": e.latency_ms,
            "was_modified": e.was_modified,
        }
        for e in reversed(entries)
    ]


@app.post("/v1/risk-assessment")
async def risk_assessment(req: RiskRequest):
    if not proxy or not risk_engine:
        raise HTTPException(503, "Engines not initialised")
    assessment = risk_engine.estimate_exposure(proxy.audit_log, period_days=req.period_days)
    return asdict(assessment)


@app.post("/v1/report")
async def generate_report(req: ReportRequest):
    if not proxy:
        raise HTTPException(503, "Proxy not initialised")

    config = ReportConfig(
        template=req.template,
        institution_name=req.institution_name,
        period_start=req.period_start or datetime.utcnow().strftime("%Y-01-01"),
        period_end=req.period_end or datetime.utcnow().strftime("%Y-%m-%d"),
    )
    generator = ReportGenerator(config=config)

    assessment = None
    if risk_engine:
        assessment = risk_engine.estimate_exposure(proxy.audit_log)

    report = generator.generate(proxy.audit_log, risk_assessment=assessment)
    return {"template": req.template, "report_markdown": report}


@app.get("/v1/policies")
async def list_policies():
    if not proxy:
        raise HTTPException(503, "Proxy not initialised")
    return proxy.policy_engine.get_active_rules()


@app.get("/v1/regulations")
async def list_regulations():
    if not proxy or not proxy.rag_engine:
        raise HTTPException(503, "RAG engine not initialised")
    return {
        "document_count": proxy.rag_engine.document_count(),
        "sources": proxy.rag_engine.list_sources(),
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    import uvicorn
    host = os.getenv("AGENTGUARD_HOST", "0.0.0.0")
    port = int(os.getenv("AGENTGUARD_PORT", "8420"))
    uvicorn.run("agentguard.server:app", host=host, port=port, reload=True)


if __name__ == "__main__":
    main()
