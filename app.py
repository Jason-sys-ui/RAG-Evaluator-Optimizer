
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="RAG Intelligence | Analytics",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    base = Path("results")

    chunk = pd.read_csv(base / "chunk_summary.csv")
    retrieval = pd.read_csv(base / "retrieval_summary.csv")
    baseline = pd.read_csv(base / "baseline_evaluation.csv")
    chunk_details = pd.read_csv(base / "chunk_experiments.csv")
    retrieval_details = pd.read_csv(base / "retrieval_experiments.csv")

    return chunk, retrieval, baseline, chunk_details, retrieval_details

chunk, retrieval, baseline, chunk_details, retrieval_details = load_data()

# ---------------- DESIGN SYSTEM ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F5F7FB;
}

[data-testid="stSidebar"] {
    background: #111C32;
}

[data-testid="stSidebar"] * {
    color: #E8EEF8 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: transparent;
    border-radius: 8px;
    padding: 7px;
}

.main-title {
    font-size: 31px;
    font-weight: 800;
    color: #17243B;
    letter-spacing: -1px;
}

.subtitle {
    color: #718096;
    font-size: 14px;
    margin-bottom: 24px;
}

.metric-card {
    background: white;
    border: 1px solid #E8ECF3;
    border-radius: 15px;
    padding: 20px;
    min-height: 125px;
    box-shadow: 0 3px 12px rgba(20,40,70,0.035);
}

.metric-label {
    color: #77849A;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.metric-value {
    color: #17243B;
    font-size: 30px;
    font-weight: 800;
    margin-top: 9px;
}

.metric-note {
    color: #8491A5;
    font-size: 12px;
    margin-top: 4px;
}

.section-heading {
    font-size: 19px;
    font-weight: 700;
    color: #17243B;
    margin-top: 18px;
    margin-bottom: 10px;
}

.insight-card {
    background: #172A49;
    border-radius: 15px;
    padding: 22px;
    color: white;
}

.insight-card h3 {
    color: #A9C5F5;
    font-size: 12px;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.insight-card p {
    color: white;
    font-size: 15px;
    line-height: 1.7;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E8ECF3;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## 🧠 RAG INTELLIGENCE")
    st.caption("EVALUATION & OPTIMIZATION")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Chunking Analysis",
            "Retrieval Analysis",
            "Experiment Data"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.caption("SYSTEM INFORMATION")
    st.markdown("**Embedding Model**")
    st.caption("all-MiniLM-L6-v2")
    st.markdown("**Language Model**")
    st.caption("FLAN-T5 Base")
    st.markdown("**Vector Database**")
    st.caption("FAISS")
    st.divider()
    st.caption("RAG Evaluation Platform · 2026")

# ---------------- HELPERS ----------------

def metric_card(label, value, note):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def style_chart(fig):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#34435A"),
        margin=dict(l=15, r=15, t=55, b=15),
        title_font=dict(size=17, color="#17243B"),
        legend_title_text=""
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E9EDF4")
    return fig


# ---------------- OVERVIEW ----------------

if page == "Overview":

    st.markdown('<div class="main-title">System Overview</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Monitor retrieval quality, answer accuracy and system performance.</div>',
        unsafe_allow_html=True
    )

    best = chunk.sort_values(
        "answer_accuracy", ascending=False
    ).iloc[0]

    best_topk = retrieval.sort_values(
        "answer_accuracy", ascending=False
    ).iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "Best Answer Accuracy",
            f'{best["answer_accuracy"]:.2f}%',
            f'Chunk size: {int(best["chunk_size"])} words'
        )

    with c2:
        metric_card(
            "Best Source Accuracy",
            f'{best["source_accuracy"]:.2f}%',
            "Across tested chunk sizes"
        )

    with c3:
        metric_card(
            "Best Retrieval Accuracy",
            f'{best_topk["answer_accuracy"]:.2f}%',
            f'Top-K: {int(best_topk["top_k"])}'
        )

    with c4:
        metric_card(
            "Test Questions",
            str(len(baseline)),
            "Initial evaluation benchmark"
        )

    st.markdown('<div class="section-heading">Performance at a glance</div>',
                unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:
        fig = px.bar(
            chunk,
            x="chunk_size",
            y="answer_accuracy",
            text="answer_accuracy",
            title="Answer Accuracy by Chunk Size",
            labels={
                "chunk_size": "Chunk Size (words)",
                "answer_accuracy": "Accuracy (%)"
            }
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_yaxes(range=[0, 110])
        st.plotly_chart(style_chart(fig), use_container_width=True)

    with right:
        fig = px.bar(
            retrieval,
            x="top_k",
            y="answer_accuracy",
            text="answer_accuracy",
            title="Answer Accuracy by Retrieval Top-K",
            labels={
                "top_k": "Retrieved Chunks (Top-K)",
                "answer_accuracy": "Accuracy (%)"
            }
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_yaxes(range=[0, 110])
        st.plotly_chart(style_chart(fig), use_container_width=True)

    st.markdown("""
    <div class="insight-card">
        <h3>Optimization insight</h3>
        <p>The 30-word chunk configuration achieved 85.71% answer accuracy
        in the current benchmark, outperforming the other tested chunk sizes.
        This is a preliminary result from a small synthetic dataset and should
        be validated with a larger benchmark.</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- CHUNKING ANALYSIS ----------------

elif page == "Chunking Analysis":

    st.markdown('<div class="main-title">Chunking Analysis</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Understand how document segmentation affects RAG performance.</div>',
        unsafe_allow_html=True
    )

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=chunk["chunk_size"],
        y=chunk["answer_accuracy"],
        name="Answer Accuracy",
        text=chunk["answer_accuracy"].round(1),
        texttemplate="%{text}%",
        textposition="outside"
    ))

    fig.update_layout(
        title="Answer Accuracy Across Chunk Configurations",
        xaxis_title="Chunk Size (words)",
        yaxis_title="Answer Accuracy (%)",
        yaxis_range=[0, 110]
    )

    st.plotly_chart(style_chart(fig), use_container_width=True)

    left, right = st.columns(2)

    with left:
        fig = px.line(
            chunk,
            x="chunk_size",
            y="avg_response_time",
            markers=True,
            title="Average Response Time",
            labels={
                "chunk_size": "Chunk Size (words)",
                "avg_response_time": "Time (seconds)"
            }
        )
        st.plotly_chart(style_chart(fig), use_container_width=True)

    with right:
        fig = px.bar(
            chunk,
            x="chunk_size",
            y="source_accuracy",
            title="Source Retrieval Accuracy",
            labels={
                "chunk_size": "Chunk Size (words)",
                "source_accuracy": "Accuracy (%)"
            }
        )
        fig.update_yaxes(range=[0, 110])
        st.plotly_chart(style_chart(fig), use_container_width=True)

    st.markdown("### Configuration comparison")
    st.dataframe(chunk, use_container_width=True, hide_index=True)

    st.info(
        "Note: Current response-time averages include fast refusals for "
        "unanswerable questions. They should not be interpreted as pure "
        "LLM generation latency."
    )


# ---------------- RETRIEVAL ANALYSIS ----------------

elif page == "Retrieval Analysis":

    st.markdown('<div class="main-title">Retrieval Analysis</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Measure how retrieval depth influences answer quality.</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:
        fig = px.line(
            retrieval,
            x="top_k",
            y="answer_accuracy",
            markers=True,
            title="Answer Accuracy vs Top-K",
            labels={
                "top_k": "Top-K",
                "answer_accuracy": "Accuracy (%)"
            }
        )
        fig.update_yaxes(range=[0, 110])
        st.plotly_chart(style_chart(fig), use_container_width=True)

    with right:
        fig = px.bar(
            retrieval,
            x="top_k",
            y="source_retrieval_accuracy",
            title="Source Retrieval Accuracy vs Top-K",
            labels={
                "top_k": "Top-K",
                "source_retrieval_accuracy": "Accuracy (%)"
            }
        )
        fig.update_yaxes(range=[0, 110])
        st.plotly_chart(style_chart(fig), use_container_width=True)

    fig = px.line(
        retrieval,
        x="top_k",
        y="average_response_time",
        markers=True,
        title="Average Response Time vs Top-K",
        labels={
            "top_k": "Top-K",
            "average_response_time": "Time (seconds)"
        }
    )
    st.plotly_chart(style_chart(fig), use_container_width=True)

    st.markdown("### Retrieval configuration comparison")
    st.dataframe(retrieval, use_container_width=True, hide_index=True)

    st.info(
        "Higher Top-K retrieves more context, but may increase processing "
        "time and introduce irrelevant information."
    )


# ---------------- EXPERIMENT DATA ----------------

elif page == "Experiment Data":

    st.markdown('<div class="main-title">Experiment Data</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Inspect the underlying evaluation records.</div>',
        unsafe_allow_html=True
    )

    dataset = st.selectbox(
        "Select experiment dataset",
        [
            "Chunk Summary",
            "Retrieval Summary",
            "Baseline Evaluation",
            "Chunk Experiments",
            "Retrieval Experiments"
        ]
    )

    datasets = {
        "Chunk Summary": chunk,
        "Retrieval Summary": retrieval,
        "Baseline Evaluation": baseline,
        "Chunk Experiments": chunk_details,
        "Retrieval Experiments": retrieval_details
    }

    selected = datasets[dataset]

    st.write(f"**{len(selected)} records**")
    st.dataframe(
        selected,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download selected dataset",
        data=selected.to_csv(index=False),
        file_name=dataset.lower().replace(" ", "_") + ".csv",
        mime="text/csv"
    )

