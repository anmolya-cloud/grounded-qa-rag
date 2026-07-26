def load_documents(filepath: str) -> str:
    """open a file and return its entire content as a single string."""
    with open(filepath, 'r', encoding='utf-8') as file:
        return file.read()


def chunk_text(text: str, chunk_size: int) -> list[str]:
    """"Splits text into a list of chunks, each chunksize characters long."""
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i: i + chunk_size])
    return chunks
