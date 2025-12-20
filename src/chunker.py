import re

def split_into_sentences(text):
    sentences = re.split(r'(?<=[.?!])\s+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 0]
    return sentences

def chunk_sentences(sentences, max_chars=500):
    chunks = []
    current = ""

    for s in sentences:
        if len(current) + len(s) + 1 <= max_chars:
            current += " " + s
        else:
            chunks.append(current.strip())
            current = s

    if current:
        chunks.append(current.strip())

    return chunks

def chunk_text(text, max_chars=500):
    sentences = split_into_sentences(text)
    return chunk_sentences(sentences, max_chars)
