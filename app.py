import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Page Configuration
st.set_page_config(
    page_title="Legal Intelligence Assistant",
    page_icon="⚖️",
    layout="wide"
)

st.title("⚖️ Legal Intelligence Assistant")
st.write("Ask legal questions and retrieve relevant legal context.")

# Load Embedding Model
@st.cache_resource
def load_retriever():
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma(
        persist_directory="chroma_db",
        embedding_function=embedding_model
    )

    retriever = vectordb.as_retriever(
        search_kwargs={"k": 5}
    )

    return retriever

retriever = load_retriever()

# User Input
question = st.text_input("Enter your legal question:")

if question:

    docs = retriever.invoke(question)

    # Combine retrieved text
    context = " ".join([doc.page_content for doc in docs])

    # Simple summary
    sentences = context.split(".")
    summary = ". ".join(sentences[:4])

    st.subheader("Generated Summary")
    st.success(summary)

    st.subheader("Retrieved Legal Context")

    for i, doc in enumerate(docs, 1):
        with st.expander(f"Source {i}"):
            st.write(doc.page_content)