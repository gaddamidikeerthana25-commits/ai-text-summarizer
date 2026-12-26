---
title: AI Text Summarizer
sdk: docker
app_port: 7860
---
# AI-Powered Text Summarization Tool

Compares abstractive (DistilBART) and extractive (Sumy LSA) summaries. English text.

## Run locally (Python 3.10)
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install torch==2.5.1
    pip install -r requirements.txt
    python -c "import nltk; nltk.download('punkt_tab')"
    python app.py
Open http://localhost:7860. The first summary downloads the model (over 1 GB).

## Push to GitHub
Create an empty repository, then:

    git init && git add . && git commit -m "AI text summarizer"
    git branch -M main
    git remote add origin https://github.com/<user>/ai-text-summarizer.git
    git push -u origin main

## Deploy to Hugging Face Spaces (Docker)
Docker Spaces on CPU Basic currently need a paid plan (PRO).

1. Create a Space, choose Docker, blank template, public.
2. `git remote add space https://huggingface.co/spaces/<user>/<space>`
3. `git push --force space main` (use a write access token as the password).
4. Wait for the build, then open the Space URL.

## How it works
Text is split at sentence boundaries into chunks of up to 900 tokens. Each chunk is
summarized, and the results are re-chunked and summarized until one chunk remains.
