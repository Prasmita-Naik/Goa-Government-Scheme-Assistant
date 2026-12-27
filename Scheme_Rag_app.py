
import os
from pathlib import Path

import streamlit as st
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Goa Scheme Connect",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM WEBSITE DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background: #F3F6FC;
    color: #172B4D;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

section[data-testid="stSidebar"] {
    background: #102F4F;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #FFFFFF !important;
}

.hero {
    background: linear-gradient(120deg, #102F4F, #176B87, #168C82);
    padding: 42px;
    border-radius: 22px;
    margin-bottom: 32px;
    box-shadow: 0 10px 25px rgba(16,47,79,0.18);
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 43px !important;
    font-weight: 800 !important;
    margin-top: 12px;
    margin-bottom: 12px;
}

.hero h4 {
    color: #AEEDE2 !important;
    letter-spacing: 2px;
    font-size: 13px !important;
}

.hero p {
    color: #F0F8FF !important;
    font-size: 18px;
}

.section-heading {
    color: #123B5D;
    font-size: 27px;
    font-weight: 800;
    margin-top: 25px;
    margin-bottom: 16px;
}

.scheme-card {
    background: #FFFFFF;
    padding: 24px;
    border-radius: 18px;
    border: 1px solid #DCE6F1;
    min-height: 240px;
    box-shadow: 0 5px 18px rgba(20,55,90,0.07);
    margin-bottom: 18px;
    transition: 0.2s ease;
}

.scheme-card h3 {
    color: #123B5D !important;
    font-size: 21px;
    font-weight: 800;
}

.scheme-card p {
    color: #334155 !important;
    font-size: 15px;
    line-height: 1.6;
}

.scheme-benefit {
    color: #087E70 !important;
    font-size: 21px;
    font-weight: 800;
    margin: 12px 0;
}

.info-card {
    background: #FFFFFF;
    padding: 24px;
    border-radius: 17px;
    border: 1px solid #DCE6F1;
    min-height: 155px;
    box-shadow: 0 4px 15px rgba(20,55,90,0.06);
}

.info-card h3 {
    color: #123B5D !important;
}

.info-card p {
    color: #334155 !important;
    line-height: 1.6;
}

.ai-banner {
    background: linear-gradient(115deg, #E1F2F1, #EAF0FF);
    border: 1px solid #C8DEEA;
    padding: 30px;
    border-radius: 20px;
    margin-top: 25px;
    margin-bottom: 25px;
}

.ai-banner h2 {
    color: #123B5D !important;
}

.ai-banner p {
    color: #334155 !important;
    font-size: 16px;
}

div.stButton > button {
    background: #176B87;
    color: #FFFFFF !important;
    border: none;
    border-radius: 12px;
    padding: 12px 16px;
    font-weight: 700;
    min-height: 45px;
    transition: 0.2s;
}

div.stButton > button:hover {
    background: #102F4F;
    color: #FFFFFF !important;
    border: none;
}

div.stButton > button p {
    color: #FFFFFF !important;
}

div[data-testid="stChatInput"] {
    border: 2px solid #B6D5E3;
    border-radius: 16px;
    background: #FFFFFF;
}

div[data-testid="stChatMessage"] {
    border-radius: 15px;
    border: 1px solid #E0E8F0;
}

h1, h2, h3, h4 {
    color: #123B5D;
}

p, li, label, .stMarkdown {
    color: #263B53;
}

.footer {
    text-align: center;
    padding: 25px;
    color: #526579;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# PROJECT PATHS AND MODELS
# ==========================================

BASE_DIR = Path(__file__).parent

# Your PDF is currently in the project root.
PDF_PATH = BASE_DIR / "Scheme Detail.pdf"

VECTORSTORE_PATH = BASE_DIR / "Vectorstore"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

LLM_MODEL = "openai/gpt-oss-20b"


# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "page" not in st.session_state:
    st.session_state.page = "Home"

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# ==========================================
# GROQ API KEY
# ==========================================

def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY", "")


# ==========================================
# LOAD FAISS VECTOR DATABASE
# ==========================================

@st.cache_resource(show_spinner="Loading scheme knowledge base...")

def load_vectorstore():

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    faiss_file = VECTORSTORE_PATH / "index.faiss"
    pickle_file = VECTORSTORE_PATH / "index.pkl"

    if faiss_file.exists() and pickle_file.exists():

        vectorstore = FAISS.load_local(
            str(VECTORSTORE_PATH),
            embeddings,
            allow_dangerous_deserialization=True
        )

    else:

        if not PDF_PATH.exists():
            raise FileNotFoundError(
                "Scheme Detail.pdf is missing from the project folder."
            )

        loader = PyMuPDFLoader(str(PDF_PATH))
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(documents)

        vectorstore = FAISS.from_documents(
            chunks,
            embeddings
        )

        VECTORSTORE_PATH.mkdir(
            parents=True,
            exist_ok=True
        )

        vectorstore.save_local(str(VECTORSTORE_PATH))

    return vectorstore


# ==========================================
# RAG QUESTION ANSWERING
# ==========================================

def get_answer(question, vectorstore, api_key):

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 5}
    )

    retrieved_docs = retriever.invoke(question)

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    prompt = ChatPromptTemplate.from_template("""
    You are a helpful Goa Government Women Schemes Assistant.

    Answer using ONLY the supplied context.

    Instructions:
    1. Use simple and understandable language.
    2. Use headings and bullet points.
    3. Explain eligibility clearly.
    4. Mention financial benefits where available.
    5. Explain application procedures and documents.
    6. Never invent information.
    7. If information is unavailable, say so.
    8. Remind users to verify current scheme details
       with the official government department.

    CONTEXT:
    {context}

    QUESTION:
    {question}

    ANSWER:
    """)

    llm = ChatGroq(
        model=LLM_MODEL,
        temperature=0,
        api_key=api_key
    )

    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    return answer, retrieved_docs


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("# 🏛️ Goa Scheme Connect")

    st.caption("Your AI-powered Government Scheme Companion")

    st.divider()

    st.markdown("### 🧭 Explore")

    selected_page = st.radio(
        "Navigation",
        ["Home", "AI Scheme Assistant", "About Project"],
        index=[
            "Home",
            "AI Scheme Assistant",
            "About Project"
        ].index(st.session_state.page),
        label_visibility="collapsed",
        key="navigation"
    )

    st.session_state.page = selected_page

    st.divider()

    st.markdown("### 🌸 Women's Welfare")

    st.write(
        "Discover financial support, benefits "
        "and welfare schemes for women in Goa."
    )

    st.divider()

    st.info(
        "Information is based on the scheme PDF "
        "provided for this project."
    )

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ==========================================
# WEBSITE HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h4>GOA GOVERNMENT SCHEME INFORMATION</h4>
    <h1>Discover Govt Schemes ✨</h1>
    <p>
    Your intelligent assistant to explore government schemes,
    understand eligibility and discover available benefits.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# HOME PAGE
# ==========================================

if st.session_state.page == "Home":

    st.markdown(
        '<div class="section-heading">Welcome to Goa Scheme Connect 👋</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    Find useful information about government schemes
    through a simple and interactive AI-powered platform.
    """)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>🔍 Easy Discovery</h3>
            <p>Explore women-focused government schemes and their benefits.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>📚 Smart Information</h3>
            <p>Find relevant scheme information using Retrieval-Augmented Generation.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <h3>🤝 AI Assistance</h3>
            <p>Ask questions and understand scheme requirements in simple language.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">🌸 Explore Featured Women Schemes</div>',
        unsafe_allow_html=True
    )

    schemes = [
        {
            "icon": "👧",
            "name": "Laadli Laxmi Scheme",
            "benefit": "₹1,00,000",
            "description": "Financial assistance for eligible girls under the scheme.",
            "details": "The scheme provides a one-time financial benefit, subject to the prescribed eligibility conditions."
        },
        {
            "icon": "🏠",
            "name": "Griha Aadhar Scheme",
            "benefit": "₹1,500 / month",
            "description": "Monthly financial assistance for eligible married women.",
            "details": "The scheme supports eligible homemakers, subject to residency and income criteria."
        },
        {
            "icon": "👶",
            "name": "MAMTA Scheme",
            "benefit": "₹10,000",
            "description": "One-time maternity incentive for eligible mothers.",
            "details": "The document describes an incentive for eligible mothers delivering a live girl child."
        },
        {
            "icon": "💼",
            "name": "Swawlamban Scheme",
            "benefit": "Grant Support",
            "description": "Financial support for eligible Mahila Mandals and Women's SHGs.",
            "details": "The scheme provides grant support to eligible registered women's groups."
        }
    ]

    cols = st.columns(2)

    for i, scheme in enumerate(schemes):

        with cols[i % 2]:

            st.markdown(f"""
            <div class="scheme-card">
                <h3>{scheme['icon']} {scheme['name']}</h3>
                <div class="scheme-benefit">{scheme['benefit']}</div>
                <p><b>{scheme['description']}</b></p>
                <p>{scheme['details']}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <div class="ai-banner">
        <h2>💬 Have a Question About a Scheme?</h2>
        <p>
        Not sure whether you are eligible? Want to know the benefits
        or required documents? Ask our AI assistant and get answers
        from the scheme knowledge base.
        </p>
    </div>
    """, unsafe_allow_html=True)

    if st.button(
        "✨ Ask Your Question  →",
        use_container_width=True,
        type="primary"
    ):
        st.session_state.page = "AI Scheme Assistant"
        st.rerun()


# ==========================================
# AI ASSISTANT PAGE
# ==========================================

elif st.session_state.page == "AI Scheme Assistant":

    st.markdown(
        '<div class="section-heading">💬 Your AI Scheme Assistant</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    Ask anything about eligibility, financial benefits,
    application procedures and required documents.
    """)

    st.markdown("### ✨ Popular Questions")

    examples = [
        "Explain the Laadli Laxmi Scheme.",
        "Who is eligible for Griha Aadhar?",
        "What are the benefits of MAMTA Scheme?",
        "Explain the Swawlamban Scheme."
    ]

    cols = st.columns(2)

    for i, example in enumerate(examples):

        with cols[i % 2]:

            if st.button(
                "💡 " + example,
                key=f"example_{i}",
                use_container_width=True
            ):
                st.session_state.pending_question = example
                st.rerun()

    st.divider()

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                with st.expander("📄 Document References"):
                    for source in message["sources"]:
                        st.caption(source)

    pending = st.session_state.pending_question

    question = st.chat_input(
        "✨ Ask about eligibility, benefits or documents..."
    )

    if pending:
        question = pending
        st.session_state.pending_question = None

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        api_key = get_api_key()

        if not api_key:

            st.error(
                "Groq API key is missing. "
                "Please configure GROQ_API_KEY."
            )

        else:

            try:

                with st.spinner("🔎 Finding relevant scheme information..."):

                    vectorstore = load_vectorstore()

                    answer, documents = get_answer(
                        question,
                        vectorstore,
                        api_key
                    )

                sources = []

                for doc in documents:

                    page_number = doc.metadata.get("page")

                    if isinstance(page_number, int):
                        source = f"PDF Page {page_number + 1}"
                    else:
                        source = "Scheme PDF"

                    if source not in sources:
                        sources.append(source)

                with st.chat_message("assistant"):

                    st.markdown(answer)

                    with st.expander("📄 View Document References"):
                        for source in sources:
                            st.caption(source)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                st.error(f"Error: {e}")

                st.warning(
                    "Please check your API key, PDF, "
                    "dependencies and Groq model availability."
                )


# ==========================================
# ABOUT PROJECT PAGE
# ==========================================

elif st.session_state.page == "About Project":

    st.markdown("## 📖 About Goa Scheme Connect")

    st.markdown("""
    Goa Scheme Connect is an AI-powered Retrieval-Augmented
    Generation (RAG) application designed to simplify access
    to government scheme information.

    Users can ask questions in natural language and receive
    answers based on information retrieved from the scheme
    knowledge base.
    """)

    st.markdown("### ⚙️ Technologies Used")

    technologies = [
        "Python",
        "Streamlit",
        "LangChain",
        "Hugging Face Embeddings",
        "FAISS Vector Database",
        "Groq LLM",
        "Retrieval-Augmented Generation (RAG)"
    ]

    for technology in technologies:
        st.markdown(f"- ✅ {technology}")

    st.markdown("### 🎯 Project Objective")

    st.write(
        "To make government scheme information easier "
        "to understand and access through an interactive AI assistant."
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    <b>🏛️ Goa Scheme Connect</b><br>
    Made with ❤️ using Python, Streamlit and Generative AI.<br><br>
    This is an independent informational project,
    not an official Government of Goa website.<br>
    Please verify current scheme details with the relevant department.
</div>
""", unsafe_allow_html=True)
