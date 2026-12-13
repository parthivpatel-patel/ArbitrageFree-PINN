FROM python:3.12-slim

WORKDIR /app

# Install C++17 compiler toolchain for pybind11 quant_math extension
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

COPY . .

# Compile C++17 pybind11 quant_math extension
RUN python3 setup.py build_ext --inplace

ENV PYTHONPATH=/app
ENV PORT=8000
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1
ENV TORCH_NUM_THREADS=1
EXPOSE 8000

CMD ["sh", "-c", "uvicorn src_python.api_server:app --host 0.0.0.0 --port ${PORT:-8000}"]
