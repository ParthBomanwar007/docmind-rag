import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim
import ollama

def load_pdf_text(uploaded_file) -> str:

    reader = PdfReader(uploaded_file)
    full_text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            full_text += page_text + "\n"
    return full_text

def split_into_chunks(text: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    return splitter.split_text(text)


def embed_chunks(chunks, model):
    return model.encode(chunks)


def retrieve_top_chunks(question, chunks, chunk_vectors, model, top_k=3, min_score=0.5):
    question_vector = model.encode(question)
    similarity_scores = cos_sim(question_vector, chunk_vectors)[0]

    chunk_score_pairs = list(zip(chunks, similarity_scores))
    chunk_score_pairs.sort(key=lambda pair: pair[1], reverse=True)

    top_results = chunk_score_pairs[:top_k]

    if min_score is not None:
        top_results = [pair for pair in top_results if pair[1] >= min_score]

    return top_results


def generate_answer(question, retrieved_chunks, model_name="llama3.2"):
    if not retrieved_chunks:
        return "I don't have enough relevant information in this document to answer that question."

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

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

#Streamline layout

st.set_page_config(page_title="DocMind", page_icon="📄")

st.title("📄 DocMind")
st.write("Upload a PDF and ask questions about it. Answers are grounded *only* in the document's content.")

embed_model = load_embedding_model()

# File upload
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file is not None:
    # Process the PDF (every time a new one is uploaded)
    with st.spinner("Reading and processing your PDF..."):
        raw_text = load_pdf_text(uploaded_file)
        chunks = split_into_chunks(raw_text)
        chunk_vectors = embed_chunks(chunks, embed_model)

    st.success(f"Processed! Split into {len(chunks)} chunks.")

    # Question input
    question = st.text_input("Ask a question about this document:")

    if st.button("Get Answer") and question:
        with st.spinner("Retrieving relevant context..."):
            retrieved = retrieve_top_chunks(question, chunks, chunk_vectors, embed_model)

        if retrieved:
            st.write(f"Found {len(retrieved)} relevant chunk(s).")
        else:
            st.warning("No relevant content found in the document for this question.")

        with st.spinner("Generating answer (this may take 10-40+ seconds on CPU)..."):
            answer = generate_answer(question, retrieved)

        st.subheader("Answer")
        st.write(answer)
else:
    st.info("Upload a PDF above to get started.")
