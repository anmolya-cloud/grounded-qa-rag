from src.document_loader import load_documents, chunk_text
from src.embeddings import embed_texts, get_top_k_chunks
from src.llm_client import ask_llm_plain

document_text = load_documents("sample_doc.txt")
chunks = chunk_text(document_text, chunk_size=200)

print(f"Loaded {len(chunks)} chunks")

chunk_embeddings = embed_texts(chunks)
print(f"Embeddings shape: {chunk_embeddings.shape}")

question = "How does AI help with cancer detection?"
question_embedding = embed_texts([question])

top_chunks, similarities, top_indices = get_top_k_chunks(question_embedding, chunk_embeddings, chunks, k=3 )
for i in top_indices:
    print(f"[{i}] similarity= {similarities[i]:.3f} -> {chunks[i][:80]}...")

context = "\n\n".join(top_chunks)
rag_prompt = f"Answer the question based only on this context:\n\n{context}\n\nQuestion: {question}"
answer = ask_llm_plain(rag_prompt)
print("Answer:", answer)