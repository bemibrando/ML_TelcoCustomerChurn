# Streamlit front end. Build context is the repository root (docker-compose: context ., dockerfile
# portal/Dockerfile). The portal is an HTTP client of the API: it does not copy src/ or the model.
FROM python:3.11-slim

RUN useradd --create-home --uid 1000 portal
WORKDIR /app

COPY portal/requirements.txt portal/requirements.txt
RUN pip install --no-cache-dir -r portal/requirements.txt

COPY --chown=portal:portal .streamlit/ .streamlit/
COPY --chown=portal:portal portal/ portal/

ENV PYTHONUNBUFFERED=1 \
    PORTAL_API_BASE_URL=http://api:8000

USER portal
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=3)" || exit 1

CMD ["streamlit", "run", "portal/Home.py", "--server.address=0.0.0.0", "--server.port=8501"]
