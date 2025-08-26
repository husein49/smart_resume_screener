# Smart Resume Screener

## Overview
AI-powered resume screening app that matches resumes against job descriptions using TF-IDF + cosine similarity.

## Setup
```bash
pip install -r requirements.txt
python app.py
```

## Usage
1. Run the Flask app.
2. Upload resume file (PDF/DOCX/TXT).
3. Paste a job description.
4. Get a fit score and matched skills.

## Project Structure
- app.py – Flask app entry
- utils/parser.py – Resume text extraction
- model/nlp_model.py – Matching logic
- templates/ – Frontend HTML pages
- data/ – Sample resumes & job descriptions
