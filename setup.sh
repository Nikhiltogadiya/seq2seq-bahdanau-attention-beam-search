#!/bin/bash
set -e

echo "Setting up virtual environment..."
uv venv

echo "Activating virtual environment..."
source .venv/bin/activate

echo "Installing PyTorch (GPU version)..."
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "Installing other dependencies..."
uv pip install spacy matplotlib numpy tqdm datasets nltk

echo "Installing pip (required by spacy download)..."
uv pip install pip

echo "Downloading Spacy Language Models..."
uv run python -m spacy download de_core_news_sm
uv run python -m spacy download en_core_web_sm

echo "Setup Complete!"
echo "Run the application with: uv run python main.py"
