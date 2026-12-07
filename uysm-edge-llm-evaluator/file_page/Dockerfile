# Build context is the project root. Only the code the page needs is copied, never .env.
FROM python:3.11-slim
WORKDIR /app
COPY file_page/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY rag rag
COPY web_backend/__init__.py web_backend/compat.py web_backend/jobs.py web_backend/
COPY file_page file_page
USER nobody
CMD ["uvicorn", "file_page.app:app", "--host", "127.0.0.1", "--port", "8765"]
