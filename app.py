from flask import Flask, render_template, request
import io, re
import pdfplumber
import docx
import docx2txt
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

app = Flask(__name__)

# ----- Models: spaCy + SentenceTransformer -----
nlp = spacy.load("en_core_web_sm")
sbert = SentenceTransformer("all-MiniLM-L6-v2")  # small & fast, good semantic matching

# ----- Helpers: text extraction -----
def extract_text_from_resume(file_storage):
    """Return raw text from uploaded resume (pdf/docx/txt)."""
    filename = (file_storage.filename or "").lower()
    raw = file_storage.read()  # bytes
    # Reset file pointer for downstream (if needed)
    try:
        file_storage.stream.seek(0)
    except Exception:
        pass

    if filename.endswith(".pdf"):
        try:
            text_parts = []
            with pdfplumber.open(io.BytesIO(raw)) as pdf:
                for p in pdf.pages:
                    t = p.extract_text() or ""
                    text_parts.append(t)
            return "\n".join(text_parts)
        except Exception:
            # fallback: try decode
            try:
                return raw.decode("utf-8", errors="ignore")
            except:
                return ""
    elif filename.endswith(".docx"):
        # docx2txt accepts a file path or file-like; use bytes via temp approach
        try:
            # docx2txt can take a file path; fallback use python-docx to parse from bytes
            doc = docx.Document(io.BytesIO(raw))
            return "\n".join([p.text for p in doc.paragraphs])
        except Exception:
            try:
                return docx2txt.process(io.BytesIO(raw))  # sometimes works
            except Exception:
                try:
                    return raw.decode("utf-8", errors="ignore")
                except:
                    return ""
    else:
        try:
            return raw.decode("utf-8", errors="ignore")
        except:
            return ""

# ----- Helpers: cleaning -----
def normalize_text(text: str) -> str:
    if not text:
        return ""
    t = text.lower()
    t = re.sub(r"[^\w\s\+\-#\.]", " ", t)  # keep some tech tokens
    t = re.sub(r"\s+", " ", t).strip()
    return t

# ----- Candidate extraction from JD using spaCy -----
GENERIC_FILTER = {
    "experience", "responsibilities", "years", "work", "team", "ability",
    "knowledge", "skills", "requirements", "including", "role", "candidate",
    "strong", "excellent", "degree"
}

def extract_jd_candidates(jd_text: str):
    jd_text = jd_text or ""
    doc = nlp(jd_text)
    candidates = set()

    # noun chunks
    for chunk in doc.noun_chunks:
        phrase = normalize_text(chunk.text)
        if phrase and len(phrase.split()) <= 5:
            candidates.add(phrase)

    # entities (ORG, PRODUCT, LANGUAGE, etc.)
    for ent in doc.ents:
        phrase = normalize_text(ent.text)
        if phrase and len(phrase.split()) <= 5:
            candidates.add(phrase)

    # single nouns / compound tokens
    for token in doc:
        if token.pos_ in ("PROPN", "NOUN") and not token.is_stop:
            candidates.add(token.lemma_.lower())

    # filter out generic/noisy items
    filtered = set()
    for c in candidates:
        words = set(c.split())
        if words & GENERIC_FILTER:
            continue
        if len(c) <= 1:
            continue
        if any(ch.isdigit() for ch in c):
            continue
        # limit length
        if len(c.split()) > 5:
            continue
        filtered.add(c.strip())

    # final cleanup: remove duplicates that are substrings - keep longer phrases if they contain others
    final = set()
    sorted_c = sorted(filtered, key=lambda x: (-len(x), x))
    for cand in sorted_c:
        if not any((cand != other and cand in other) for other in final):
            final.add(cand)
    return sorted(final)

# ----- Resume sentence segmentation & embedding -----
def split_resume_into_chunks(resume_text: str, chunk_size=60):
    """
    Split resume into smaller chunks (approx chunk_size words) for embedding semantic matching.
    Returns list of text chunks.
    """
    words = resume_text.split()
    if len(words) <= chunk_size:
        return [resume_text]
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks

# ----- Semantic matching: SBERT embeddings -----
def is_candidate_in_resume(candidate: str, resume_text: str, resume_chunks_emb=None, threshold=0.65):
    """
    Return True if candidate semantically appears in resume.
    We compare candidate embedding to resume chunk embeddings and use max similarity.
    threshold: semantic similarity threshold (0-1). Tuneable.
    """
    if not candidate or not resume_text:
        return False

    candidate_emb = sbert.encode(candidate, convert_to_numpy=True, normalize_embeddings=True)
    # prepare resume chunks and embeddings
    chunks = split_resume_into_chunks(resume_text)
    if resume_chunks_emb is None:
        resume_chunks_emb = sbert.encode(chunks, convert_to_numpy=True, normalize_embeddings=True)

    # compute cosine similarities (dot product since normalized)
    sims = np.dot(resume_chunks_emb, candidate_emb)
    max_sim = float(np.max(sims)) if sims.size else 0.0
    return max_sim >= threshold, max_sim

# ----- TF-IDF similarity for overall score -----
def tfidf_similarity(resume_text: str, jd_text: str):
    try:
        vec = TfidfVectorizer(stop_words="english").fit([resume_text, jd_text])
        tf = vec.transform([resume_text, jd_text])
        sim = cosine_similarity(tf[0:1], tf[1:2])[0,0]
        return float(sim)
    except Exception:
        return 0.0

# ----- Suggestions generator -----
def generate_suggestions(matched, missing, score, resume_text):
    suggestions = []
    if missing:
        suggestions.append("Consider adding these missing skills/keywords: " + ", ".join(missing))
    if score < 0.6:
        suggestions.append("Tailor your resume summary and experience bullets to include top JD keywords.")
    if len(resume_text.split()) < 150:
        suggestions.append("Expand resume with project bullet points and technologies used.")
    if matched:
        suggestions.append("Emphasize matched skills with concrete achievements (metrics, project links).")
    return suggestions

# ----- Flask routes -----
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    resume_file = request.files.get("resume")
    jd_text = request.form.get("jd", "") or ""

    if not resume_file:
        return render_template("result.html",
                               score=0,
                               matched_skills=[],
                               missing_skills=[],
                               suggestions=["Please upload a resume file."],
                               jd=jd_text)

    # Extract resume text
    resume_text = extract_text_from_resume(resume_file) or ""
    resume_text_norm = normalize_text(resume_text)
    jd_text_norm = normalize_text(jd_text)

    # Prepare resume embeddings once (for speed)
    resume_chunks = split_resume_into_chunks(resume_text_norm, chunk_size=80)
    if resume_chunks:
        resume_chunks_emb = sbert.encode(resume_chunks, convert_to_numpy=True, normalize_embeddings=True)
    else:
        resume_chunks_emb = np.zeros((1, sbert.get_sentence_embedding_dimension()))

    # 1) Extract candidate phrases/skills from JD (spaCy)
    jd_candidates = extract_jd_candidates(jd_text)

    # 2) For robustness also include a few heuristics from JD (split by punctuation)
    heuristics = [c.strip() for c in re.split(r"[,\n;/·•-]", jd_text) if len(c.strip())>1]
    for h in heuristics:
        h_norm = normalize_text(h)
        if h_norm and h_norm not in jd_candidates:
            jd_candidates.append(h_norm)

    # Deduplicate and filter short tokens
    jd_candidates = [c for c in dict.fromkeys(jd_candidates) if len(c.split()) <= 6 and len(c) > 1]

    # 3) Semantic match each candidate against resume
    matched = []
    missing = []
    similarity_scores = {}
    for cand in jd_candidates:
        present, simscore = is_candidate_in_resume(cand, resume_text_norm, resume_chunks_emb=resume_chunks_emb, threshold=0.62)
        similarity_scores[cand] = round(simscore, 3)
        if present:
            matched.append(cand.title())
        else:
            # small heuristic: direct substring check (exact tokens)
            if cand in resume_text_norm:
                matched.append(cand.title())
            else:
                missing.append(cand.title())

    # 4) Aggregate resume-detected skills (from matched list)
    resume_detected = matched.copy()

    # 5) Compute overall TF-IDF similarity (0..1)
    tfidf_sim = tfidf_similarity(resume_text_norm, jd_text_norm)

    # 6) Combine scores: weighted average (0.6 TF-IDF + 0.4 skill-match ratio)
    skill_ratio = (len(matched) / len(jd_candidates)) if jd_candidates else 0.0
    overall_score = 0.6 * tfidf_sim + 0.4 * skill_ratio
    overall_score_pct = int(round(overall_score * 100))

    # 7) Suggestions
    suggestions = generate_suggestions(matched, missing, overall_score, resume_text)

    return render_template(
        "result.html",
        score=overall_score_pct,
        matched_skills=matched,
        missing_skills=missing,
        suggestions=suggestions,
        jd=jd_text
    )

if __name__ == "__main__":
    app.run(debug=True)
