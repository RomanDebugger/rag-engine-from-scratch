import re

def split_into_sentences(text):
    # Use regex to split on punctuation followed by a space or newline
    sentences = re.split(r'(?<=[.?!])\s+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 0]
    return sentences

def chunk_sentences(sentences, max_chars=500):
    chunks = []
    current = ""

    for s in sentences:
        # If adding the next sentence stays within limit → add it
        if len(current) + len(s) + 1 <= max_chars:
            current += " " + s
        else:
            # Start a new chunk
            chunks.append(current.strip())
            current = s

    # Add final chunk
    if current:
        chunks.append(current.strip())

    return chunks

def chunk_text(text, max_chars=500):
    sentences = split_into_sentences(text)
    return chunk_sentences(sentences, max_chars)
