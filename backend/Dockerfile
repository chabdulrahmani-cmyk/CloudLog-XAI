FROM python:3.12-slim
WORKDIR /cloudlog
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY backend/app ./app
COPY data ./data
COPY research ./research
ENV CLOUDLOG_ROOT=/cloudlog CLOUDLOG_DB=/cloudlog/storage/cloudlog.sqlite3 PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn","app.api:app","--host","0.0.0.0","--port","8000"]
