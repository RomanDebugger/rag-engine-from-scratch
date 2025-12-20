from pypdf import PdfReader

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    all_text = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            cleaned = text.replace("\t", " ").strip()
            all_text.append(cleaned)
    return "\n".join(all_text)