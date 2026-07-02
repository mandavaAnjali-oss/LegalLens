from __future__ import annotations

import streamlit as st
from pathlib import Path
from typing import Any

# Use absolute import to allow running `streamlit run app/streamlit_app.py`
from app.legal_assistant import LegalRAGPipeline


@st.cache_resource
def get_pipeline(project_root: str | Path) -> Any:
    return LegalRAGPipeline(project_root=project_root)


def main() -> None:
    st.set_page_config(page_title="LegalLens", layout="wide")
    st.title("LegalLens — Legal Document Assistant")

    project_root = Path(__file__).resolve().parent.parent
    pipeline = get_pipeline(project_root)

    with st.sidebar:
        st.header("Query options")
        top_k = st.slider("Initial retrieval top_k", min_value=1, max_value=20, value=6)
        rerank_top_k = st.slider("Rerank top_k", min_value=1, max_value=10, value=4)
        batch_size = st.number_input("Index batch size", min_value=32, max_value=2048, value=256)
        rebuild = st.button("Rebuild index (full corpus)")

    if rebuild:
        with st.spinner("Rebuilding index — this may take a while..."):
            pipeline.index_documents(force_rebuild=True, batch_size=int(batch_size))
        st.success("Index rebuilt")

    query = st.text_area("Enter your legal question", height=120)
    if st.button("Ask"):
        if not query or not query.strip():
            st.warning("Please enter a question before asking.")
        else:
            with st.spinner("Retrieving and composing answer..."):
                result = pipeline.answer_query(query, top_k=top_k, rerank_top_k=rerank_top_k)

            st.subheader("Answer")
            st.write(result.get("answer", "No answer produced"))

            st.subheader("Citations")
            citations = result.get("citations", [])
            if citations:
                for c in citations:
                    st.write(f"- {c}")
            else:
                st.write("No citations available.")

            st.subheader("Retrieved Passages")
            for idx, item in enumerate(result.get("results", []), start=1):
                with st.expander(f"Passage {idx} — {item['metadata'].get('title')} (page {item['metadata'].get('page_number')})"):
                    st.write(item.get("text"))
                    st.write(item.get("metadata"))
                    st.write({"scores": {k: item.get(k) for k in ("bm25_score", "dense_score", "combined_score", "rerank_score")}})


if __name__ == "__main__":
    main()
