import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(page_title="Pharmacy Stock Assistant", page_icon="💊", layout="centered")

# ── Step 0: Load environment variables (API key) ────────────────────────────
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY", None)

if not GROQ_API_KEY:
    st.error(
        "GROQ_API_KEY not found. Add it to a `.env` file (local) or to "
        "`st.secrets` (Streamlit Cloud: Settings → Secrets) as:\n\n"
        "GROQ_API_KEY = \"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\""
    )
    st.stop()


# ── Step 1 & 2: Load data + build retriever (cached so it only runs once) ──
@st.cache_resource(show_spinner="Loading pharmacy stock database...")
def build_rag_chain():
    DATA_FILE = Path(__file__).parent / "pharmacy_stock_database.xlsx"
    df = pd.read_excel(DATA_FILE)
    if "Expiry Date" in df.columns:
        df["Expiry Date"] = pd.to_datetime(df["Expiry Date"]).dt.strftime("%B %d, %Y")
    df = df.fillna("")
    medicines = df.to_dict(orient="records")

    docs = []
    for m in medicines:
        content = (
            f"{m['Medicine Name']} (ID {m['Medicine ID']}), category {m['Category']}, "
            f"manufactured by {m['Manufacturer']}, batch {m['Batch No.']}. "
            f"Quantity in stock: {m['Quantity in Stock']} units. Reorder level: {m['Reorder Level']}. "
            f"Unit price: ${m['Unit Price ($)']}. Total stock value: ${m['Total Stock Value ($)']}. "
            f"Status: {m['Stock Status']}. Expiry date: {m['Expiry Date']} "
            f"({m['Days to Expiry']} days remaining as of the data snapshot)."
        )
        docs.append(Document(page_content=content, metadata=m))

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(documents=docs, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 6})

    llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)

    system_prompt = (
        "You are a friendly assistant for a pharmacy's stock room. "
        "Answer questions about medicine availability, quantities, expiry dates, "
        "prices, manufacturers, and batch numbers using ONLY the context below. "
        "If something isn't in the context, say you don't have that item in the "
        "database - don't guess. Keep answers short and conversational. "
        "Proactively mention if something is Low Stock or Out of Stock. "
        "You are a stock lookup tool, not a pharmacist - for medical or dosage "
        "questions, say to consult the licensed pharmacist on duty."
        "\n\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, question_answer_chain), len(docs)


rag_chain, num_meds = build_rag_chain()


def ask_agent(query: str) -> str:
    result = rag_chain.invoke({"input": query})
    return result["answer"]


# ── UI ───────────────────────────────────────────────────────────────────
st.title("💊 Pharmacy Stock Assistant")
st.caption(f"Ask about any of the {num_meds} medicines in stock.")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()

# Show chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Chat input
if query := st.chat_input("e.g. Do we have Paracetamol in stock?"):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Looking it up..."):
            answer = ask_agent(query)
        st.write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})

    with st.chat_message("assistant"):
        with st.spinner("Looking it up..."):
            answer = ask_agent(query)
        st.write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
