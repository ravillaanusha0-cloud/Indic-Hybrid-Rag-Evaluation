
import json
from pathlib import Path

import streamlit as st

from src.chunker import chunk_document
from src.retriever import HybridRetriever
from src.generator import synthesize_answer
from src.evaluator import run_evaluation


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Indic Hybrid RAG",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        padding: 28px;
        border-radius: 16px;
        background: linear-gradient(120deg, #142b45, #203b55);
        border: 1px solid #34516d;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        margin-bottom: 8px;
    }

    .hero p {
        color: #c5d8e9;
        font-size: 16px;
    }

    .result-card {
        background: #19232e;
        border: 1px solid #34495e;
        border-radius: 12px;
        padding: 20px;
        margin: 12px 0;
    }

    .small-note {
        color: #aab8c5;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DOCUMENTS
# --------------------------------------------------

DATA_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "sample_docs.json"
)


def load_default_documents():
    with open(DATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def build_chunks(documents):
    return [
        chunk
        for document in documents
        for chunk in chunk_document(document)
    ]


if "retriever" not in st.session_state:
    st.session_state.retriever = HybridRetriever()

    default_documents = load_default_documents()
    default_chunks = build_chunks(default_documents)

    st.session_state.retriever.index(default_chunks)

    st.session_state.document_count = len(default_documents)
    st.session_state.uploaded_count = 0


retriever = st.session_state.retriever


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.title("🌐 Indic Hybrid RAG")

    st.caption("Multilingual Retrieval & Evaluation")

    st.divider()

    st.subheader("Supported languages")

    st.markdown("""
    - 🇬🇧 English
    - 🇮🇳 తెలుగు Telugu
    - 🇮🇳 ಕನ್ನಡ Kannada
    - 🇮🇳 हिन्दी Hindi
    """)

    st.divider()

    st.subheader("System status")

    st.success("Retriever initialized")

    st.metric(
        "Indexed chunks",
        len(retriever.chunks),
    )

    st.metric(
        "Documents loaded",
        st.session_state.document_count,
    )

    st.divider()

    st.caption("Retrieval architecture")

    st.markdown("""
    1. BM25 word retrieval
    2. Character n-gram similarity
    3. Reciprocal Rank Fusion
    4. Extractive answer generation
    """)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🌐 Indic Hybrid RAG Evaluation</h1>
    <p>
        A multilingual retrieval-augmented question answering
        system for English, Telugu, Kannada and Hindi.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MAIN NAVIGATION
# --------------------------------------------------

tab_query, tab_upload, tab_evaluation, tab_about = st.tabs([
    "💬 Ask Questions",
    "📁 Upload Documents",
    "📊 Evaluation",
    "ℹ️ About",
])


# --------------------------------------------------
# QUESTION ANSWERING
# --------------------------------------------------

with tab_query:

    st.subheader("Ask your question")

    st.write(
        "Enter a question in English, Telugu, Kannada or Hindi."
    )

    query = st.text_area(
        "Your question",
        placeholder="Example: What is UPI instant payment?",
        height=100,
    )

    col1, col2 = st.columns([1, 3])

    with col1:
        top_k = st.slider(
            "Retrieved results",
            min_value=1,
            max_value=10,
            value=3,
        )

    with col2:
        st.write("")
        st.write("")
        ask_button = st.button(
            "🔍 Search and Generate Answer",
            type="primary",
            use_container_width=True,
        )

    if ask_button:

        if not query.strip():
            st.warning("Please enter a question.")

        else:
            with st.spinner("Searching multilingual documents..."):

                try:
                    results = retriever.retrieve(
                        query,
                        top_k=top_k,
                    )

                    response = synthesize_answer(
                        query,
                        results,
                    )

                    st.divider()

                    st.subheader("Generated Answer")

                    st.markdown(
                        f"""
                        <div class="result-card">
                            {response.answer}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    score_col1, score_col2 = st.columns(2)

                    with score_col1:
                        st.metric(
                            "Retrieved citations",
                            len(response.citations),
                        )

                    with score_col2:
                        st.metric(
                            "Retrieval evidence indicator",
                            f"{response.grounding_score:.2f}",
                        )

                    st.caption(
                        "The retrieval evidence indicator is a "
                        "heuristic based on the number of citations. "
                        "It is not a verified factual faithfulness score."
                    )

                    st.subheader("Source citations")

                    if response.citations:

                        for index, citation in enumerate(
                            response.citations,
                            start=1,
                        ):
                            with st.expander(
                                f"Source {index}: {citation.doc_id}"
                            ):
                                st.write(
                                    f"**Document ID:** {citation.doc_id}"
                                )
                                st.write(
                                    f"**Chunk ID:** {citation.chunk_id}"
                                )
                                st.write(
                                    f"**Language:** {citation.lang}"
                                )
                                st.write(
                                    f"**RRF retrieval score:** "
                                    f"{citation.score:.6f}"
                                )

                                matching_chunk = next(
                                    (
                                        chunk
                                        for chunk, _ in results
                                        if chunk["chunk_id"]
                                        == citation.chunk_id
                                    ),
                                    None,
                                )

                                if matching_chunk:
                                    st.write(
                                        matching_chunk["text"]
                                    )

                    else:
                        st.info(
                            "No relevant documents were found."
                        )

                except Exception as error:
                    st.error(f"Query failed: {error}")


# --------------------------------------------------
# DOCUMENT UPLOAD
# --------------------------------------------------

with tab_upload:

    st.subheader("Add your own documents")

    st.write(
        "Upload JSON documents to extend the existing retrieval index."
    )

    st.info(
        'Expected fields: "id", "text", optionally "lang" and "title". '
        "You can upload one JSON object or a JSON list."
    )

    uploaded_files = st.file_uploader(
        "Choose JSON files",
        type=["json"],
        accept_multiple_files=True,
    )

    if st.button(
        "📥 Index uploaded documents",
        type="primary",
    ):

        if not uploaded_files:
            st.warning("Please upload at least one JSON file.")

        else:
            new_documents = []

            try:
                for uploaded_file in uploaded_files:

                    content = json.loads(
                        uploaded_file.getvalue().decode("utf-8")
                    )

                    if isinstance(content, dict):
                        content = [content]

                    if not isinstance(content, list):
                        raise ValueError(
                            "Each JSON file must contain an object "
                            "or a list of objects."
                        )

                    for document in content:

                        if not isinstance(document, dict):
                            raise ValueError(
                                "Every document must be a JSON object."
                            )

                        new_documents.append(document)

                chunks = build_chunks(new_documents)

                if not chunks:
                    raise ValueError(
                        "No valid document chunks were generated."
                    )

                retriever.index(
                    chunks,
                    append=True,
                )

                st.session_state.document_count += len(
                    new_documents
                )

                st.session_state.uploaded_count += len(
                    new_documents
                )

                st.success(
                    f"Successfully indexed "
                    f"{len(new_documents)} documents!"
                )

                st.metric(
                    "Total indexed chunks",
                    len(retriever.chunks),
                )

            except Exception as error:
                st.error(f"Document ingestion failed: {error}")


# --------------------------------------------------
# EVALUATION DASHBOARD
# --------------------------------------------------

with tab_evaluation:

    st.subheader("Multilingual Retrieval Evaluation")

    st.write(
        "Evaluate retrieval performance using the four built-in "
        "multilingual sample queries."
    )

    if st.button(
        "▶ Run Evaluation",
        type="primary",
    ):

        with st.spinner("Running evaluation..."):

            try:
                evaluation = run_evaluation(top_k=2)

                st.success("Evaluation completed!")

                metric1, metric2, metric3 = st.columns(3)

                metric1.metric(
                    "Recall@2",
                    f"{evaluation['recall_at_k']:.3f}",
                )

                metric2.metric(
                    "Mean Reciprocal Rank",
                    f"{evaluation['mrr']:.3f}",
                )

                metric3.metric(
                    "P95 Latency",
                    f"{evaluation['p95_latency_ms']:.2f} ms",
                )

                st.divider()

                st.subheader("Language-wise results")

                language_names = {
                    "en": "English",
                    "te": "Telugu",
                    "kn": "Kannada",
                    "hi": "Hindi",
                }

                rows = []

                for language, result in (
                    evaluation["language_results"].items()
                ):

                    rows.append({
                        "Language": language_names.get(
                            language,
                            language,
                        ),
                        "Retrieval Hit": (
                            "PASS" if result["hit"] else "FAIL"
                        ),
                        "Reciprocal Rank": result[
                            "reciprocal_rank"
                        ],
                        "Latency (ms)": result["latency_ms"],
                    })

                st.dataframe(
                    rows,
                    use_container_width=True,
                    hide_index=True,
                )

                st.caption(
                    "Benchmark scope: four built-in queries over "
                    "the small in-memory sample dataset. These results "
                    "are not production-scale performance claims."
                )

            except Exception as error:
                st.error(f"Evaluation failed: {error}")


# --------------------------------------------------
# ABOUT
# --------------------------------------------------

with tab_about:

    st.subheader("About this project")

    st.markdown("""
    **Indic Hybrid RAG Evaluation** is a multilingual
    retrieval-augmented question answering project.

    ### Supported languages

    - English
    - Telugu
    - Kannada
    - Hindi

    ### Technical architecture

    | Component | Technology |
    |---|---|
    | Backend API | FastAPI |
    | User interface | Streamlit |
    | Word retrieval | BM25 |
    | Character retrieval | Character n-gram TF-IDF-style cosine similarity |
    | Ranking | Reciprocal Rank Fusion |
    | Answer generation | Extractive answer generation |
    | Evaluation | Recall@K, MRR, P95 latency |

    ### Important implementation details

    - Answers are extracted from retrieved document chunks.
    - Citations identify the retrieved source documents.
    - The retrieval system uses lexical hybrid retrieval, not neural
      dense embeddings.
    - Uploaded documents are held in memory and are not persisted
      across application restarts.
    """)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    "<p class='small-note' style='text-align:center;'>"
    "Indic Hybrid RAG Evaluation | Multilingual AI Project"
    "</p>",
    unsafe_allow_html=True,
)
