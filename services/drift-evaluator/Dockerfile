FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

COPY evaluator/ ./evaluator/

EXPOSE 8080

USER 10001

CMD ["uvicorn", "evaluator.main:app", "--host", "0.0.0.0", "--port", "8080"]
