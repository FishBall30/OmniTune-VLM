FROM python:3.11-slim
WORKDIR /workspace
COPY requirements.txt requirements-exercises.txt ./
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -r requirements-exercises.txt --index-url https://download.pytorch.org/whl/cpu
COPY . .
CMD ["python", "-m", "pytest", "-q"]
