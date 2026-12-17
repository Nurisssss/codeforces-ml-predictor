FROM python:3.12-slim

WORKDIR /srv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY cfpredict ./cfpredict
COPY app ./app
COPY problems.csv .

# Train the two served models at build time so the image is self-contained.
RUN python -m cfpredict.train --models text_svd_meta_gbm text_svd_meta_gbm+letter blend+letter+division

RUN useradd --create-home appuser
USER appuser
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
