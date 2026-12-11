# STAIR Textbook Assistant (Streamlit) - production image
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    STAIR_APP_DATA=/data

WORKDIR /app
COPY requirements.txt requirements-app.txt ./
RUN pip install -r requirements-app.txt

COPY stair ./stair
COPY app ./app
COPY .streamlit ./.streamlit
COPY config.yaml ./
COPY data ./data

# run as a normal user; /data holds uploaded books + chat history (a Docker volume)
RUN useradd --create-home appuser && mkdir -p /data && chown appuser /data
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)"

CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", \
     "--browser.gatherUsageStats=false", "--server.maxUploadSize=100"]
