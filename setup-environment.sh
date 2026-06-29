#!/usr/bin/bash

echo "Setting up Python environment..."
python -m pip install -U pip

echo "Setting up UV environment..."
pip install uv

echo "Initializing project..."
uv init --no-workspace
uv add onnxruntime tokenizers numpy tqdm minsearch gitsource
uv add --dev huggingface-hub jupyter

echo "Downloading embedder scripts..."
PREFIX=https://raw.githubusercontent.com/DataTalksClub/llm-zoomcamp/main/02-vector-search/embed
wget -N $PREFIX/download.py
wget -N $PREFIX/embedder.py

echo "Downloading models..."
uv run python download.py
