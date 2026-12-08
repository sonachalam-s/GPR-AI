FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . /app
RUN mkdir -p static/uploads dataset && chown -R user /app
USER user

EXPOSE 7860
CMD ["sh", "-c", "gunicorn -b 0.0.0.0:${PORT:-7860} -w 1 --timeout 120 app:app"]
