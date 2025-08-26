from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

skills_list = ["python", "flask", "django", "machine learning", "deep learning",
               "sql", "javascript", "html", "css", "docker", "git", "linux"]

def compute_score(resume_text, jd_text):
    vectorizer = TfidfVectorizer().fit([resume_text, jd_text])
    vectors = vectorizer.transform([resume_text, jd_text])
    similarity = cosine_similarity(vectors[0], vectors[1])[0][0]
    matched = [skill for skill in skills_list if skill in resume_text.lower()]
    bonus = len(matched) * 0.02
    score = min(round((similarity + bonus) * 100, 2), 100)
    return score, matched
