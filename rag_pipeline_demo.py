
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim
import ollama


# STEP 1: Load text from a PDF
def load_pdf_text(pdf_path: str) -> str:
    """
    Reads a PDF file and returns ALL its text as one big string.
    """
    reader = PdfReader(pdf_path)

    full_text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            full_text += page_text + "\n"

    return full_text


# STEP 2: Split text into chunks
def split_into_chunks(text: str):
    """
    Splits a large string of text into smaller, overlapping chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    return splitter.split_text(text)


# STEP 3: Convert chunks into embeddings
def embed_chunks(chunks, model):
    """
    Takes a list of text chunks and returns a list of vectors.
    """
    return model.encode(chunks)

# STEP 4: Retrieve the most relevant chunks for a question


def retrieve_top_chunks(question, chunks, chunk_vectors, model, top_k=3, min_score=None):
    """
    Finds the chunks whose vectors are MOST SIMILAR to the question's vector.

    min_score -> optional similarity threshold. Chunks scoring below this
                 get filtered out, even if they would've made top_k.
                 This stops irrelevant chunks from being forced in.
    """
    question_vector = model.encode(question)
    similarity_scores = cos_sim(question_vector, chunk_vectors)[0]

    chunk_score_pairs = list(zip(chunks, similarity_scores))
    chunk_score_pairs.sort(key=lambda pair: pair[1], reverse=True)

    top_results = chunk_score_pairs[:top_k]

    if min_score is not None:
        top_results = [pair for pair in top_results if pair[1] >= min_score]

    return top_results


# STEP 5 (NEW): Generate a real answer using Ollama
def generate_answer(question, retrieved_chunks, model_name="llama3.2"):
    """
    Sends the question + retrieved chunks to a local LLM (via Ollama)
    and returns a generated answer.

    If retrieved_chunks is empty, we don't even call the LLM —
    we already know there's nothing relevant to answer from.
    """
    if not retrieved_chunks:
        return "I don't have enough relevant information in this document to answer that question."

    # Combine the retrieved chunk texts into one block of "context"
    context_text = "\n\n".join([chunk for chunk, score in retrieved_chunks])

    prompt = f"""You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not contained in the context, say "I cannot find this in the document."
Do not use any outside knowledge.

Context:
{context_text}

Question: {question}

Answer:"""

    response = ollama.generate(model=model_name, prompt=prompt)
    return response["response"]


# STEP 6: Run the full pipeline end-to-end
def ask_question(question, chunks, chunk_vectors, model, min_score=0.5):
    """
    Runs the FULL pipeline for one question:
    retrieve -> generate -> print everything clearly.
    """
    print(f"Question: {question}\n")

    retrieved = retrieve_top_chunks(
        question, chunks, chunk_vectors, model,
        top_k=3, min_score=min_score
    )

    print(f"Retrieved {len(retrieved)} relevant chunk(s):")
    for rank, (chunk_text, score) in enumerate(retrieved, start=1):
        preview = chunk_text[:80].replace("\n", " ")
        print(f"  Rank {rank} (score {score:.4f}): {preview}...")
    print()

    print("Generating answer (this may take 10-40+ seconds on CPU)...")
    answer = generate_answer(question, retrieved)

    print(f"\nANSWER:\n{answer}\n")
    print("=" * 60)


if __name__ == "__main__":
    pdf_path = "sample.pdf"  # CHANGE THIS if your file has a different name

    print("Loading PDF...")
    raw_text = load_pdf_text(pdf_path)
    print(f"Total characters extracted: {len(raw_text)}\n")

    print("Splitting into chunks...")
    chunks = split_into_chunks(raw_text)
    print(f"Total chunks created: {len(chunks)}\n")

    print("Loading embedding model...")
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Creating embeddings for all chunks...")
    chunk_vectors = embed_chunks(chunks, embed_model)
    print(f"Total vectors created: {len(chunk_vectors)}\n")

    print("=" * 60)
    print("Ready! Running the full RAG pipeline on a test question.")
    print("=" * 60 + "\n")

    ask_question("What is a short story?", chunks, chunk_vectors, embed_model)
