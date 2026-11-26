FROM python:3.11-slim
WORKDIR /app
COPY web_backend/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY web_backend /app/web_backend
COPY configs/pipeline/web_model.yaml /app/configs/pipeline/web_model.yaml
EXPOSE 8000
CMD ["python","-m","uvicorn","web_backend.app:app","--host","0.0.0.0","--port","8000"]
