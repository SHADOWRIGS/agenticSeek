FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir fastapi>=0.115.0 uvicorn>=0.34.0 pydantic>=2.10.0

COPY agentguard/ agentguard/
COPY bank_knowledge/ bank_knowledge/
COPY demo.py .

EXPOSE 8420

CMD ["uvicorn", "agentguard.server:app", "--host", "0.0.0.0", "--port", "8420"]
