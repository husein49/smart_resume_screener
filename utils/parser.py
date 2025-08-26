import pdfplumber
import docx

def parse_resume(file):
    filename = file.filename.lower()
    if filename.endswith('.pdf'):
        with pdfplumber.open(file) as pdf:
            return ' '.join([page.extract_text() for page in pdf.pages if page.extract_text()])
    elif filename.endswith('.docx'):
        doc = docx.Document(file)
        return ' '.join([para.text for para in doc.paragraphs])
    else:
        return file.read().decode('utf-8')
