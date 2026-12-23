FROM python:3.13-slim
WORKDIR /app
COPY neural neural
RUN useradd --system neural && mkdir /data && chown neural /data
USER neural
VOLUME /data
ENV HOST=0.0.0.0 PORT=8000 NEURAL_DATA=/data PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=10s --start-period=5s CMD ["python", "-c", "import os as o, urllib.request as u; u.urlopen(f'http://127.0.0.1:{o.environ[\"PORT\"]}/saude', timeout=5)"]
CMD ["python", "-m", "neural.hub"]
