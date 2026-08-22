import os
import io
import streamlit as st
from dotenv import load_dotenv
from audio_recorder_streamlit import audio_recorder
import speech_recognition as sr
from gtts import gTTS
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load secrets
load_dotenv(".env")
load_dotenv("test.env")
load_dotenv("data/test.env")
load_dotenv("/Users/mohingoyal45gmail.com/Downloads/data/test.env")

api_key = os.getenv("GOOGLE_API_KEY") or (st.secrets.get("GOOGLE_API_KEY") if hasattr(st, "secrets") else None)
if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key

st.set_page_config(page_title="SulabhaSetu | AI Welfare Guide", page_icon="🏛️", layout="wide")
st.title("🏛️ SulabhaSetu (सुलभ सेतु)")
st.caption("AI Guide to Every Government Scheme You Deserve — Team 404 Not Found (Bharat Buildathon 2026)")

# Pre-initialize heavy resources
@st.cache_resource(show_spinner="Initializing SulabhaSetu Knowledge Base & AI Engine...")
def init_resources():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma(persist_directory="./chroma_db_local", embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.6-flash", 
        google_api_key=api_key,
        max_retries=3
    )
    web_search = DuckDuckGoSearchRun()
    return retriever, llm, web_search

retriever, llm, web_search = init_resources()

# Language Codes for Speech-to-Text
LANG_CODE_MAP = {
    "pa": "pa-IN",
    "hi": "hi-IN",
    "en": "en-IN",
    "bn": "bn-IN",
    "ta": "ta-IN",
    "te": "te-IN",
    "mr": "mr-IN"
}

def convert_audio_to_text(audio_bytes, preferred_lang="hi"):
    recognizer = sr.Recognizer()
    target_lang = LANG_CODE_MAP.get(preferred_lang, "hi-IN")
    try:
        audio_file = io.BytesIO(audio_bytes)
        with sr.AudioFile(audio_file) as source:
            audio_data = recognizer.record(source)
            return recognizer.recognize_google(audio_data, language=target_lang)
    except Exception:
        try:
            audio_file = io.BytesIO(audio_bytes)
            with sr.AudioFile(audio_file) as source:
                audio_data = recognizer.record(source)
                return recognizer.recognize_google(audio_data, language="en-IN")
        except Exception:
            return None

def generate_speech(text_content, lang_code="hi"):
    try:
        clean_text = text_content.replace("#", "").replace("*", "").replace("-", "").replace("`", "")[:350]
        tts = gTTS(text=clean_text, lang=lang_code, slow=False)
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        return fp
    except Exception:
        return None

# Sidebar Controls
with st.sidebar:
    st.header("👤 Beneficiary Profile")
    user_state = st.selectbox(
        "Target State",
        ["Punjab", "Bihar", "Uttar Pradesh", "Maharashtra", "West Bengal", "Rajasthan", "Madhya Pradesh", "Tamil Nadu", "All India", "Other"]
    )
    user_occupation = st.selectbox(
        "Occupation",
        ["Farmer / Smallholder", "Daily Wage / Informal Worker", "Student / Youth", "Women Entrepreneur / SHG", "Senior Citizen", "Unemployed", "Other"]
    )
    col1, col2 = st.columns(2)
    with col1:
        user_age = st.number_input("Age", min_value=0, max_value=110, value=28)
    with col2:
        user_gender = st.selectbox("Gender", ["Female", "Male", "Transgender", "All"])

    user_area = st.radio("Area", ["Rural", "Urban"], horizontal=True)
    user_income = st.number_input("Annual Income (₹)", min_value=0, value=80000, step=10000)
    user_category = st.selectbox("Category", ["General", "OBC", "SC", "ST", "EWS", "Minority"])

    st.divider()
    st.header("🎙️ Voice Assistant Settings")
    stt_lang_key = st.selectbox(
        "I am Speaking In (Voice Input):",
        ["pa", "hi", "en", "bn", "ta", "te", "mr"],
        format_func=lambda x: {
            "pa": "Punjabi (ਪੰਜਾਬੀ)",
            "hi": "Hindi (हिंदी)",
            "en": "English (India)",
            "bn": "Bengali (বাংলা)",
            "ta": "Tamil (தமிழ்)",
            "te": "Telugu (తెలుగు)",
            "mr": "Marathi (मराठी)"
        }[x]
    )
    enable_tts = st.toggle("Enable Voice Readout (TTS)", value=True)

    st.divider()
    if st.button("🗑️ Clear Session"):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

demographic_profile = (
    f"- State: {user_state}\n"
    f"- Occupation: {user_occupation}\n"
    f"- Area: {user_area}\n"
    f"- Age: {user_age} years\n"
    f"- Gender: {user_gender}\n"
    f"- Annual Family Income: ₹{user_income:,}\n"
    f"- Category: {user_category}"
)

def retrieve_hybrid_context(inputs):
    query = inputs["input"]
    search_query = f"{query} {user_occupation} {user_state}"
    docs = retriever.invoke(search_query)
    local_context = "\n\n".join(doc.page_content for doc in docs)

    temporal_keywords = ["latest", "new", "2026", "2025", "recent", "today", "update", "apply", "portal", "yojana"]
    needs_live_data = any(kw in query.lower() for kw in temporal_keywords) or len(local_context.strip()) < 120

    if needs_live_data:
        try:
            # Filtered search to avoid auth pages or docs
            live_results = web_search.run(f"top government welfare schemes {query} {user_state} {user_occupation} site:myscheme.gov.in OR site:india.gov.in")
            return f"--- KNOWLEDGE BASE ---\n{local_context}\n\n--- OFFICIAL PORTAL LIVE SEARCH ---\n{live_results}"
        except Exception:
            return local_context
    return local_context

sulabha_system_prompt = (
    "You are SulabhaSetu, an authentic conversational AI Guide built for Bharat Buildathon to help Indian citizens access government welfare entitlements.\n\n"
    "BENEFICIARY DEMOGRAPHIC PROFILE:\n{profile_info}\n\n"
    "INPUT TRANSLITERATION & INTENT INSTRUCTION:\n"
    "- User queries transcribed from speech may be written in Gurmukhi, Devanagari, or Latin script.\n"
    "- Accurately parse the user's intent, state, and requirements regardless of phonetic variations.\n\n"
    "MANDATORY 4-PART FORMAT FOR MATCHING SCHEMES:\n"
    "1. ### **1. [Scheme Name] ([Launch Year / Ministry])**\n"
    "2. **💡 In Plain Words (सरल भाषा में / ਸੌਖੀ ਭਾਸ਼ਾ ਵਿੱਚ):** 1-2 concise lines explaining tangible benefits without jargon.\n"
    "3. **✅ Eligibility Match:** Explain why the user qualifies based on their profile.\n"
    "4. **📋 Document Checklist:** Bulleted list of exact documents needed (e.g., Identity Proof, Land Records, Income Certificate).\n"
    "5. **🚀 How to Apply & Official Link:** Direct step-by-step guidance referencing official portals (e.g., [MyScheme Portal](https://myscheme.gov.in)).\n\n"
    "RULES:\n"
    "- Sort in Reverse Chronological Order (newest year first).\n"
    "- Answer in the user's selected/spoken language.\n\n"
    "Context:\n{context}"
)

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", sulabha_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

rag_chain = (
    RunnablePassthrough.assign(
        context=retrieve_hybrid_context,
        profile_info=lambda x: demographic_profile
    )
    | qa_prompt
    | llm
    | StrOutputParser()
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

st.write("🎙️ **Voice Assistant:**")
recorded_audio_bytes = audio_recorder(
    text="Click to record query",
    recording_color="#e74c3c",
    neutral_color="#2c3e50",
    icon_size="2x"
)

prompt = None
if recorded_audio_bytes:
    with st.spinner("Transcribing speech..."):
        transcribed_text = convert_audio_to_text(recorded_audio_bytes, preferred_lang=stt_lang_key)
        if transcribed_text:
            st.info(f"🗣️ **Voice Recognized:** *'{transcribed_text}'*")
            prompt = transcribed_text
        else:
            st.warning("Could not recognize audio clearly. Please speak again or type below.")

text_prompt = st.chat_input("Ask about any government scheme...")
if text_prompt:
    prompt = text_prompt

if prompt:
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.spinner("Analyzing eligibility and finding schemes..."):
        try:
            answer = rag_chain.invoke({
                "input": prompt,
                "chat_history": st.session_state.chat_history
            })

            with st.chat_message("assistant"):
                st.markdown(answer)
                if enable_tts:
                    audio_fp = generate_speech(answer, lang_code=stt_lang_key)
                    if audio_fp:
                        st.audio(audio_fp, format="audio/mp3")

            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.session_state.chat_history.append(HumanMessage(content=prompt))
            st.session_state.chat_history.append(AIMessage(content=answer))

        except Exception as e:
            st.error(f"Error: {e}")
