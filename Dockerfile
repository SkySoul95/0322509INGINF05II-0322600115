FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ner ./ner
COPY train.py predict.py benchmark.py ./
ENV PYTHONUNBUFFERED=1 HF_HOME=/cache
CMD ["torchrun", "--standalone", "--nproc-per-node=2", "train.py"]
