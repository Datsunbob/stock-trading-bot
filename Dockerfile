FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY tradebots tradebots
COPY outlook outlook
CMD ["sh", "-c", "if [ \"$MODE\" = lab ]; then exec python -m tradebots.lab; else exec uvicorn tradebots.server:app --host 0.0.0.0 --port ${PORT:-8080}; fi"]
