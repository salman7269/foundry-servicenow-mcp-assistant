FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WEB_DIR=/app/web

WORKDIR /app
COPY pyproject.toml README.md ./
COPY backend ./backend
COPY mcp_server ./mcp_server
COPY web ./web
RUN pip install --no-cache-dir ".[entra]" && useradd --create-home app
USER app

EXPOSE 8000 8001
# The backend is the default; docker-compose.yml runs the MCP server from the same image.
CMD ["uvicorn", "backend.main:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
