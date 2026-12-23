FROM python:3.13-slim
WORKDIR /app
COPY neural neural
ENV HOST=0.0.0.0 PORT=8000 NEURAL_DATA=/data PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["python", "-m", "neural.hub"]
