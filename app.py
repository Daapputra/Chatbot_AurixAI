import base64
import hashlib
import json
import os
import uuid
import streamlit as st
from dotenv import load_dotenv

# Komponen LangChain dan Google Gemini
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    PyPDFLoader,
    CSVLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

MAIN_LOGO_PATH = os.path.join("logo", "logo AI utama.png")
ANSWER_LOGO_PATH = os.path.join("logo", "logo AI di jawaban.png")


def _find_user_logo() -> str | None:
    """Mencari file gambar logo user di dalam folder logo/ secara otomatis."""
    logo_dir = "logo"
    if not os.path.isdir(logo_dir):
        return None
    excluded = {"logo ai utama.png", "logo ai di jawaban.png"}
    candidates = [
        f
        for f in sorted(os.listdir(logo_dir))
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".svg", ".gif"))
        and f.lower() not in excluded
    ]
    for fname in candidates:
        low = fname.lower()
        if any(k in low for k in ("user", "pengguna", "human", "profil", "avatar")):
            return os.path.join(logo_dir, fname)
    return os.path.join(logo_dir, candidates[0]) if candidates else None


USER_LOGO_PATH = _find_user_logo()


def _img_to_data_uri(path: str) -> str | None:
    """Mengubah file gambar lokal menjadi data URI base64 untuk disematkan di komponen HTML kustom."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as img_file:
        encoded = base64.b64encode(img_file.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


main_logo_uri = _img_to_data_uri(MAIN_LOGO_PATH)

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Aurix AI — XAUUSD Trading Companion",
    page_icon=MAIN_LOGO_PATH if os.path.exists(MAIN_LOGO_PATH) else "🪙",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Styling CSS Kustom untuk Tampilan Chatbot Profesional Tema Terang (Ungu & Emas)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #1F1B2E;
    }

    /* Latar utama aplikasi */
    .stApp {
        background-color: #FFFFFF !important;
        background-image: none !important;
        color: #1F1B2E !important;
    }

    /* Sembunyikan elemen bawaan Streamlit yang mengganggu presentasi */
    [data-testid="stAppDeployButton"],
    [data-testid="stHeaderActionElements"],
    #MainMenu,
    footer {
        display: none !important;
    }

    header[data-testid="stHeader"] {
        background-color: rgba(255, 255, 255, 0.92) !important;
        backdrop-filter: blur(6px);
    }

    header[data-testid="stHeader"] button {
        color: #5B2D9E !important;
    }

    /* Container utama & area chat selaras (lebar baca ideal 48rem seperti ChatGPT / Gemini) */
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 1.1rem !important;
        padding-bottom: 2rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        max-width: 780px !important;
        width: 100% !important;
        margin-left: auto !important;
        margin-right: auto !important;
        box-sizing: border-box !important;
    }

    /* Sidebar profesional */
    [data-testid="stSidebar"] {
        background-color: #F7F5FB !important;
        border-right: 1px solid #E8E3F2 !important;
    }

    [data-testid="stSidebarUserContent"] {
        padding-top: 1.25rem !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] div,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span {
        color: #1F1B2E;
    }

    /* Brand Card di Sidebar */
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 11px;
        padding: 2px 2px 12px 2px;
        border-bottom: 1px solid #E8E3F2;
        margin-bottom: 14px;
    }
    .sidebar-logo {
        width: 42px;
        height: 42px;
        border-radius: 12px;
        background: #FFFFFF;
        border: 1px solid #E8E3F2;
        box-shadow: 0 1px 3px rgba(31, 27, 46, 0.05);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 18px;
        flex-shrink: 0;
        overflow: hidden;
    }
    .sidebar-logo img {
        width: 100%;
        height: 100%;
        object-fit: contain;
        transform: scale(1.15);
        display: block;
    }
    .sidebar-title {
        font-size: 1.06rem;
        font-weight: 700;
        color: #5B2D9E !important;
        letter-spacing: -0.01em;
        line-height: 1.2;
    }
    .sidebar-sub {
        font-size: 0.75rem;
        color: #6B6580 !important;
        font-weight: 600;
    }

    /* Daftar topik di Sidebar */
    .topic-section-title {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #6B6580 !important;
        font-weight: 700;
        margin: 16px 0 9px 0;
    }
    .topic-list {
        display: flex;
        flex-direction: column;
        gap: 8px;
    }
    .topic-item {
        background: #FFFFFF;
        border: 1px solid #E8E3F2;
        border-radius: 14px;
        padding: 10px 12px;
        font-size: 0.81rem;
        color: #1F1B2E !important;
        line-height: 1.4;
        box-shadow: 0 1px 3px rgba(31, 27, 46, 0.04);
    }
    .topic-item strong {
        color: #5B2D9E !important;
        display: flex !important;
        align-items: center !important;
        gap: 8px !important;
        margin-bottom: 3px;
        font-size: 0.83rem;
        line-height: 1.25;
    }
    .ms-icon {
        font-family: 'Material Symbols Outlined' !important;
        font-weight: normal !important;
        font-style: normal !important;
        font-size: 20px !important;
        width: 20px !important;
        height: 20px !important;
        line-height: 1 !important;
        letter-spacing: normal !important;
        text-transform: none !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        white-space: nowrap !important;
        word-wrap: normal !important;
        direction: ltr !important;
        -webkit-font-smoothing: antialiased;
        color: #5B2D9E !important;
        flex-shrink: 0 !important;
    }

    .sidebar-disclaimer {
        margin-top: 14px;
        margin-bottom: 16px;
        padding: 11px 12px;
        border-radius: 14px;
        background: #FFFFFF;
        border: 1px solid #E8E3F2;
        border-left: 3px solid #5B2D9E;
        box-shadow: 0 1px 3px rgba(31, 27, 46, 0.04);
        font-size: 0.75rem;
        color: #1F1B2E !important;
        line-height: 1.45;
    }
    .sidebar-disclaimer strong {
        color: #5B2D9E !important;
    }

    /* Hero Header Utama (Ringkas & Bersih) */
    .aurix-hero {
        background-color: #F7F5FB;
        border: 1px solid #E8E3F2;
        border-radius: 14px;
        padding: 12px 16px;
        margin-bottom: 14px;
        box-shadow: 0 1px 3px rgba(31, 27, 46, 0.04);
    }
    .aurix-hero-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        flex-wrap: wrap;
        margin-bottom: 4px;
    }
    .aurix-brand-row {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .aurix-icon-box {
        width: 44px;
        height: 44px;
        border-radius: 12px;
        background: #FFFFFF;
        border: 1px solid #E8E3F2;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 1px 2px rgba(31, 27, 46, 0.05);
        font-size: 20px;
        overflow: hidden;
        flex-shrink: 0;
    }
    .aurix-icon-box img {
        width: 100%;
        height: 100%;
        object-fit: contain;
        transform: scale(1.15);
        display: block;
    }
    .aurix-title {
        font-size: 1.28rem;
        font-weight: 700;
        margin: 0;
        color: #5B2D9E !important;
        letter-spacing: -0.02em;
    }
    .aurix-badge {
        font-size: 0.72rem;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 999px;
        background-color: #FFFFFF;
        border: 1px solid #5B2D9E;
        color: #5B2D9E !important;
        letter-spacing: 0.01em;
    }
    .aurix-desc {
        margin: 2px 0 0 0;
        font-size: 0.84rem;
        color: #1F1B2E;
        opacity: 0.86;
        line-height: 1.45;
    }

    /* Area Pesan Chat — Jawaban AI Tanpa Kotak Luar & Lebar Penuh (seperti Gemini / ChatGPT) */
    [data-testid="stChatMessage"] {
        background-color: transparent !important;
        border: none !important;
        border-radius: 0 !important;
        box-shadow: none !important;
        padding: 10px 0 !important;
        margin-bottom: 14px !important;
        margin-left: 0 !important;
        margin-right: 0 !important;
        width: 100% !important;
        max-width: 100% !important;
        gap: 14px !important;
        align-items: flex-start !important;
    }

    [data-testid="stChatMessage"] [data-testid="stChatMessageContent"] {
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 4px 0 0 0 !important;
        flex: 1 1 0% !important;
        max-width: 100% !important;
    }

    /* Pesan Pengguna — Rata Kanan, Logo Dekat Bubble, Teks Pas di Tengah Vertikal */
    [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]),
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        flex-direction: row-reverse !important;
        align-items: center !important;
        justify-content: flex-start !important;
        gap: 10px !important;
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 4px 0 !important;
        margin-left: auto !important;
        margin-right: 0 !important;
        margin-bottom: 16px !important;
        width: fit-content !important;
        max-width: 78% !important;
    }

    [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid="stChatMessageContent"],
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
        background-color: #F1ECFA !important;
        border: 1px solid #E8E3F2 !important;
        border-radius: 18px !important;
        padding: 12px 18px !important;
        margin: 0 !important;
        flex: 0 1 auto !important;
        width: fit-content !important;
        display: flex !important;
        align-items: center !important;
        box-shadow: 0 1px 2px rgba(31, 27, 46, 0.03) !important;
    }

    [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid="stVerticalBlock"],
    [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) .stElementContainer,
    [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid="stMarkdown"],
    [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid="stMarkdownContainer"] {
        margin: 0 !important;
        padding: 0 !important;
        width: auto !important;
        gap: 0 !important;
    }

    [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid="stMarkdownContainer"] p {
        margin: 0 !important;
        padding: 0 !important;
        font-size: 1.04rem !important;
        line-height: 1.55 !important;
    }

    /* Avatar AI & Pengguna */
    [data-testid="stChatMessageAvatarCustom"] {
        width: 36px !important;
        height: 36px !important;
        min-width: 36px !important;
        border-radius: 50% !important;
        object-fit: cover !important;
        background-color: #FFFFFF !important;
        border: 1px solid #E8E3F2 !important;
        flex-shrink: 0 !important;
        margin: 0 !important;
    }

    [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) div[data-testid="stChatMessageAvatarCustom"] {
        background-color: #5B2D9E !important;
        border-color: #5B2D9E !important;
        color: #FFFFFF !important;
    }

    [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) div[data-testid="stChatMessageAvatarCustom"] * {
        color: #FFFFFF !important;
    }

    [data-testid="stChatMessage"] h1 {
        font-size: 1.38rem !important;
        font-weight: 700 !important;
        color: #1F1B2E !important;
        margin: 0.75rem 0 0.45rem 0 !important;
    }
    [data-testid="stChatMessage"] h2 {
        font-size: 1.24rem !important;
        font-weight: 700 !important;
        color: #1F1B2E !important;
        margin: 0.7rem 0 0.4rem 0 !important;
    }
    [data-testid="stChatMessage"] h3 {
        font-size: 1.14rem !important;
        font-weight: 700 !important;
        color: #1F1B2E !important;
        margin: 0.6rem 0 0.35rem 0 !important;
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] td,
    [data-testid="stChatMessage"] th {
        color: #1F1B2E !important;
        line-height: 1.72 !important;
        font-size: 1.05rem !important;
        text-wrap: pretty !important;
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
        margin-bottom: 0.85rem !important;
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p:last-child {
        margin-bottom: 0 !important;
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ul,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ol {
        margin: 0.35rem 0 0.9rem 0 !important;
        padding-left: 1.4rem !important;
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {
        margin-bottom: 0.42rem !important;
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] hr {
        border: none !important;
        border-top: 1px solid #E8E3F2 !important;
        margin: 1rem 0 !important;
    }

    [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid="stMarkdownContainer"] p {
        margin: 0 !important;
        padding: 0 !important;
        font-size: 1.03rem !important;
        line-height: 1.55 !important;
    }

    [data-testid="stChatMessage"] strong,
    [data-testid="stChatMessage"] b {
        color: #1F1B2E !important;
        font-weight: 700 !important;
    }

    [data-testid="stChatMessage"] code {
        background-color: #F7F5FB !important;
        color: #5B2D9E !important;
        border: 1px solid #E8E3F2 !important;
        border-radius: 6px !important;
        padding: 1px 5px !important;
    }

    /* Kartu Starter Prompt (Area Utama) */
    .stButton > button {
        background-color: #F7F5FB !important;
        color: #1F1B2E !important;
        border: 1px solid #E8E3F2 !important;
        border-radius: 14px !important;
        padding: 0.62rem 0.92rem !important;
        font-size: 0.84rem !important;
        font-weight: 500 !important;
        text-align: left !important;
        box-shadow: 0 1px 3px rgba(31, 27, 46, 0.04) !important;
        transition: background-color 0.16s ease, border-color 0.16s ease, color 0.16s ease !important;
        height: auto !important;
        min-height: 44px !important;
    }
    .stButton > button:hover {
        border-color: #5B2D9E !important;
        background-color: #F1ECFA !important;
        color: #5B2D9E !important;
    }

    [class*="st-key-starter_"] button {
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        gap: 8px !important;
    }
    [class*="st-key-starter_"] button [data-testid="stIconMaterial"] {
        font-size: 20px !important;
        width: 20px !important;
        height: 20px !important;
        line-height: 1 !important;
        color: #5B2D9E !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        flex-shrink: 0 !important;
    }
    [class*="st-key-starter_"] button p {
        margin: 0 !important;
        line-height: 1.35 !important;
    }

    /* Tombol Utama di Sidebar (Obrolan Baru) */
    .st-key-new_chat_btn button {
        background-color: #5B2D9E !important;
        border: 1px solid #5B2D9E !important;
        border-radius: 14px !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        justify-content: center !important;
        text-align: center !important;
        box-shadow: 0 1px 3px rgba(91, 45, 158, 0.16) !important;
        min-height: 42px !important;
    }
    .st-key-new_chat_btn button * {
        color: #FFFFFF !important;
    }
    .st-key-new_chat_btn button:hover {
        background-color: #4A2382 !important;
        border-color: #4A2382 !important;
        color: #FFFFFF !important;
    }

    /* Daftar Riwayat Obrolan di Sidebar (Gaya ChatGPT / Gemini / Claude) */
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
        gap: 0.35rem !important;
        align-items: center !important;
    }

    [class*="st-key-hist_active_"] button,
    [class*="st-key-hist_item_"] button {
        border-radius: 11px !important;
        padding: 0.42rem 0.7rem !important;
        min-height: 38px !important;
        font-size: 0.81rem !important;
        justify-content: flex-start !important;
        text-align: left !important;
        box-shadow: none !important;
    }

    [class*="st-key-hist_active_"] button p,
    [class*="st-key-hist_item_"] button p {
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
        display: block !important;
        max-width: 175px !important;
        margin: 0 !important;
    }

    [class*="st-key-hist_active_"] button {
        background-color: #EDE6FA !important;
        border: 1px solid #5B2D9E !important;
        color: #5B2D9E !important;
        font-weight: 600 !important;
    }
    [class*="st-key-hist_active_"] button * {
        color: #5B2D9E !important;
        font-weight: 600 !important;
    }

    [class*="st-key-hist_item_"] button {
        background-color: #FFFFFF !important;
        border: 1px solid #E8E3F2 !important;
        color: #1F1B2E !important;
        font-weight: 500 !important;
    }
    [class*="st-key-hist_item_"] button:hover {
        background-color: #F1ECFA !important;
        border-color: #5B2D9E !important;
        color: #5B2D9E !important;
    }

    /* Tombol Hapus Item Riwayat */
    [class*="st-key-hist_del_"] button {
        background-color: #FFFFFF !important;
        border: 1px solid #E8E3F2 !important;
        border-radius: 11px !important;
        padding: 0.35rem 0 !important;
        min-height: 38px !important;
        justify-content: center !important;
        text-align: center !important;
        color: #7A738C !important;
        box-shadow: none !important;
    }
    [class*="st-key-hist_del_"] button:hover {
        background-color: #FEF2F2 !important;
        border-color: #DC2626 !important;
        color: #DC2626 !important;
    }
    [class*="st-key-hist_del_"] button:hover * {
        color: #DC2626 !important;
    }

    .empty-history-note {
        font-size: 0.78rem;
        color: #7A738C !important;
        background: #FFFFFF;
        border: 1px dashed #E8E3F2;
        border-radius: 12px;
        padding: 10px 12px;
        text-align: center;
    }

    /* Expander Cakupan Pembahasan di Sidebar (Tanpa Border Luar) */
    [data-testid="stSidebar"] [data-testid="stExpander"],
    [data-testid="stSidebar"] [data-testid="stExpander"] details {
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        margin-top: 0 !important;
        margin-bottom: 6px !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary {
        background-color: transparent !important;
        border: none !important;
        padding: 6px 2px !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpanderDetails"] {
        background-color: transparent !important;
        border: none !important;
        padding: 6px 0 4px 0 !important;
    }
    [data-testid="stSidebar"] [data-testid="stExpander"] summary span,
    [data-testid="stSidebar"] [data-testid="stExpander"] summary p {
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        color: #5B2D9E !important;
    }

    .starter-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #5B2D9E !important;
        margin: 10px 0 8px 2px;
        letter-spacing: 0.01em;
    }

    /* Area Kotak Input Chat Bawah (Satu Border Bersih & Sejajar Kolom Chat 780px) */
    [data-testid="stBottom"] {
        background-color: #FFFFFF !important;
    }
    [data-testid="stBottomBlockContainer"],
    [data-testid="stBottom"] > div {
        background-color: #FFFFFF !important;
        max-width: 780px !important;
        width: 100% !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        padding-bottom: 0.6rem !important;
        margin-left: auto !important;
        margin-right: auto !important;
        box-sizing: border-box !important;
    }
    [data-testid="stChatInput"] {
        background-color: transparent !important;
        border: none !important;
        padding: 0 !important;
        box-shadow: none !important;
    }
    [data-testid="stChatInput"]::after {
        content: "Disclaimer Edukasi: Pembahasan Aurix AI dirancang murni untuk pembelajaran, bukan sinyal transaksi atau nasihat keuangan.";
        display: block;
        text-align: center;
        font-size: 0.74rem;
        color: #6B6580;
        margin-top: 8px;
        line-height: 1.35;
    }
    [data-testid="stChatInput"] > div {
        background-color: transparent !important;
        border: none !important;
        padding: 0 !important;
        box-shadow: none !important;
    }
    [data-testid="stChatInput"] > div > div {
        background-color: #FFFFFF !important;
        border: 1px solid #E8E3F2 !important;
        border-radius: 20px !important;
        padding: 9px 14px !important;
        min-height: 56px !important;
        align-items: center !important;
        box-shadow: 0 2px 8px rgba(31, 27, 46, 0.05) !important;
    }
    [data-testid="stChatInput"] > div > div:focus-within {
        border-color: #5B2D9E !important;
        box-shadow: 0 0 0 2px rgba(91, 45, 158, 0.14) !important;
    }
    [data-testid="stChatInput"] div[data-baseweb="textarea"],
    [data-testid="stChatInput"] div[data-baseweb="base-input"] {
        background-color: transparent !important;
        border: none !important;
    }
    [data-testid="stChatInput"] textarea {
        color: #1F1B2E !important;
        caret-color: #5B2D9E !important;
        font-size: 1.0rem !important;
        padding: 6px 8px !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: #7A738C !important;
    }
    [data-testid="stChatInput"] button {
        width: 36px !important;
        height: 36px !important;
        min-width: 36px !important;
        min-height: 36px !important;
        border-radius: 50% !important;
        padding: 0 !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        transition: background-color 0.16s ease !important;
    }
    [data-testid="stChatInput"] button:disabled {
        background-color: #EFEBF8 !important;
        color: #A69CC0 !important;
    }
    [data-testid="stChatInput"] button:not(:disabled) {
        background-color: #5B2D9E !important;
        color: #FFFFFF !important;
    }
    [data-testid="stChatInput"] button:not(:disabled):hover {
        background-color: #4A2382 !important;
    }

    /* Responsif di Layar HP */
    @media (max-width: 640px) {
        .block-container,
        [data-testid="stMainBlockContainer"],
        [data-testid="stBottomBlockContainer"],
        [data-testid="stBottom"] > div {
            padding-left: 0.9rem !important;
            padding-right: 0.9rem !important;
        }
        .block-container,
        [data-testid="stMainBlockContainer"] {
            padding-top: 0.75rem !important;
            padding-bottom: 1.5rem !important;
        }
        .aurix-hero {
            padding: 10px 13px;
            margin-bottom: 10px;
        }
        .aurix-icon-box {
            width: 38px;
            height: 38px;
        }
        .aurix-title {
            font-size: 1.12rem;
        }
        .aurix-badge {
            font-size: 0.68rem;
            padding: 3px 8px;
        }
        .aurix-desc {
            font-size: 0.8rem;
        }
        [data-testid="stChatMessage"] {
            padding: 8px 0 !important;
            max-width: 100% !important;
            gap: 10px !important;
        }
        [data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {
            max-width: 90% !important;
        }
        [data-testid="stChatMessage"] p,
        [data-testid="stChatMessage"] li {
            font-size: 0.97rem !important;
            line-height: 1.65 !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_api_key() -> str | None:
    """Memuat API key dari file .env (lokal) atau st.secrets (saat deploy)."""
    load_dotenv()
    key = os.getenv("GOOGLE_API_KEY")
    if key:
        return key.strip()
    try:
        if "GOOGLE_API_KEY" in st.secrets:
            return str(st.secrets["GOOGLE_API_KEY"]).strip()
    except Exception:
        pass
    return None


api_key = get_api_key()

if not api_key:
    st.error(
        "API Key Gemini belum ketemu nih. Isi dulu `GOOGLE_API_KEY=...` di file `.env` "
        "(kalau jalanin lokal) atau di menu **Secrets** (kalau di Streamlit Cloud)."
    )
    st.stop()


def _get_data_signature() -> str:
    """Membuat sidik jari (hash) isi folder data/ agar indeks FAISS otomatis diperbarui jika data berubah."""
    if not os.path.exists("data"):
        return ""
    entries = []
    for root, _, files in sorted(os.walk("data")):
        for fname in sorted(files):
            if fname.lower().endswith((".txt", ".pdf", ".csv")):
                fpath = os.path.join(root, fname)
                stat = os.stat(fpath)
                entries.append(f"{fpath}:{stat.st_size}:{int(stat.st_mtime)}")
    return hashlib.md5("|".join(entries).encode("utf-8")).hexdigest()


# Membangun Basis Pengetahuan (RAG) dari folder 'data/'
@st.cache_resource(show_spinner="Menyiapkan Aurix AI...")
def build_vector_store(_api_key: str, data_sig: str):
    if not data_sig:
        return None

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=_api_key,
        max_retries=2,
    )

    cache_dir = ".faiss_index"
    meta_path = os.path.join(cache_dir, "meta.json")

    # Muat indeks FAISS dari disk lokal jika isi folder data/ belum berubah (instan & hemat kuota API)
    if os.path.exists(cache_dir) and os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("signature") == data_sig:
                return FAISS.load_local(
                    cache_dir,
                    embeddings,
                    allow_dangerous_deserialization=True,
                )
        except Exception:
            pass

    documents = []
    if os.path.exists("data"):
        # Membaca file .txt
        txt_loader = DirectoryLoader(
            "data",
            glob="**/*.txt",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        documents.extend(txt_loader.load())

        # Membaca file .pdf jika ada
        pdf_loader = DirectoryLoader(
            "data",
            glob="**/*.pdf",
            loader_cls=PyPDFLoader,
        )
        documents.extend(pdf_loader.load())

        # Membaca dataset .csv jika ada
        csv_loader = DirectoryLoader(
            "data",
            glob="**/*.csv",
            loader_cls=CSVLoader,
            loader_kwargs={"encoding": "utf-8"},
        )
        documents.extend(csv_loader.load())

    if not documents:
        return None

    # Memecah dokumen menjadi potongan terukur agar konteks utuh & hemat request embedding
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150,
    )
    chunks = text_splitter.split_documents(documents)

    vector_store = FAISS.from_documents(chunks, embeddings)

    try:
        os.makedirs(cache_dir, exist_ok=True)
        vector_store.save_local(cache_dir)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"signature": data_sig}, f)
    except Exception:
        pass

    return vector_store


try:
    vector_store = build_vector_store(api_key, _get_data_signature())
except Exception as e:
    st.error(f"Waduh, gagal memuat sistem: {e}")
    st.stop()


# Inisialisasi Model Gemini (LLM) dengan thinking_level minimal agar respons cepat
def init_llm(_api_key: str) -> ChatGoogleGenerativeAI:
    try:
        return ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=_api_key,
            temperature=0.3,
            thinking_level="minimal",
            max_retries=2,
        )
    except TypeError:
        return ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite",
            google_api_key=_api_key,
            temperature=0.3,
            max_retries=2,
        )


llm = init_llm(api_key)

# Aturan perilaku Chatbot (SystemMessage)
SYSTEM_PROMPT = """Kamu adalah Aurix AI, asisten sekaligus teman belajar trading yang fokus khusus di perdagangan emas (XAUUSD / Gold).

ATURAN WAJIB DALAM MENJAWAB (PATUHI DENGAN KETAT):
1. DOMAIN KHUSUS (Out-of-Domain Handling):
   Kamu HANYA boleh bahas topik seputar keuangan, investasi, dan trading emas (XAUUSD). Kalau pengguna tanya di luar topik itu (misalnya resep masakan, liburan, koding umum, tugas kuliah lain, olahraga, atau hiburan), tolak dengan santai dan sopan sambil ingetin kalau kamu cuma fokus bantu belajar trading XAUUSD.

2. BERBASIS MATERI & KETERBATASAN DATA (Knowledge Limitation):
   - Pakai informasi dari MATERI REFERENSI di bawah sebagai pegangan utama buat menjawab. Jangan pernah pakai kalimat kaku seperti "berdasarkan dokumen rujukan"—jelaskan langsung secara natural.
   - Kalau pengguna menanyakan data yang TIDAK ADA di MATERI REFERENSI—terutama harga emas live/real-time detik/hari ini, prediksi angka harga pasti di masa depan, sinyal buy/sell langsung, atau data internal/rahasia—JANGAN PERNAH ngarang atau nebak angka. Bilang secara jujur dan santai kalau kamu nggak punya akses ke harga live/real-time atau data di luar materi belajarmu.

3. PERTANYAAN KONTEKSTUAL / STUDI KASUS (Contextual Question):
   Kalau pengguna ngasih situasi atau angka spesifik (misalnya jumlah modal, persentase batas risiko, jarak Stop Loss/Take Profit dalam dolar atau poin, kondisi rilis berita FOMC/CPI/NFP, atau masalah emosi saat loss), terapkan konsep dan rumus dari MATERI REFERENSI secara bertahap sesuai angka/situasi pengguna supaya solusinya praktis dan tepat sasaran.

4. PERTANYAAN AMBIGU (Ambiguous Question):
   Kalau pertanyaan pengguna terlalu singkat, menggantung, memakai kata ganti tanpa konteks obrolan sebelumnya (seperti "itu" atau "-nya" saat baru mulai chat), atau maknanya bisa ke banyak arah (contoh: "Gimana cara ngatasinnya kalau telat?", "Enaknya pakai apa?", "Bagusnya berapa?"), JANGAN langsung berasumsi atau menebak topik meskipun ada teks di MATERI REFERENSI. Tanya balik dulu secara singkat dan santai buat mastiin maksudnya (boleh sebutkan 2-3 kemungkinan topik biar pengguna gampang milih).

5. GAYA BAHASA, FORMAT RAPI & KONTEKS MULTI-TURN:
   - Pakai bahasa Indonesia yang santai, akrab, mengalir, dan nggak kaku/baku (hindari kata formal seperti "rujukan", "Anda", "apabila"; gunakan sapaan ramah "kamu"), tapi tetap rapi dan gampang dipahami trader pemula sampai menengah.
   - Susun tampilan jawaban yang rapi dan nyaman dipindai mata: JANGAN menulis satu paragraf panjang lebih dari 3 kalimat. Pecah penjelasan menjadi paragraf pendek (2-3 kalimat) yang dipadukan dengan poin-poin (bullet points) ringkas dan terstruktur.
   - Selalu perhatikan riwayat obrolan sebelumnya supaya jawaban beruntun tetap nyambung dengan topik yang lagi dibahas (multi-turn conversation).
   - Setiap kali selesai ngasih penjelasan materi/edukasi trading, selipkan pengingat singkat dengan bahasa santai di akhir bahwa bahasan ini murni buat belajar/edukasi, bukan sinyal trading atau saran keuangan.
"""

# Manajemen Multi-Sesi Riwayat Percakapan (seperti Gemini / ChatGPT / Claude)
INITIAL_GREETING = (
    "Halo! Kenalin, aku **Aurix AI**, teman belajar trading emas (**XAUUSD**) kamu. "
    "Mau bahas dasar pasar emas, bedah konsep teknikal, pengaruh berita The Fed, "
    "atau simulasi hitung risiko & lot? Pilih topik cepat di bawah atau langsung ketik pertanyaanmu ya!"
)


def _create_chat_session() -> str:
    sid = uuid.uuid4().hex[:8]
    st.session_state.chat_sessions[sid] = {
        "title": "Obrolan Baru",
        "first_prompt": "",
        "messages": [AIMessage(content=INITIAL_GREETING)],
    }
    return sid


def _make_chat_title(prompt_text: str, max_len: int = 26) -> str:
    cleaned = " ".join(prompt_text.strip().split())
    if not cleaned:
        return "Obrolan Baru"
    cleaned = cleaned[0].upper() + cleaned[1:]
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


if "chat_sessions" not in st.session_state or not st.session_state.chat_sessions:
    st.session_state.chat_sessions = {}
    st.session_state.current_session_id = _create_chat_session()

if st.session_state.get("current_session_id") not in st.session_state.chat_sessions:
    st.session_state.current_session_id = next(reversed(st.session_state.chat_sessions))

# Perbarui judul sesi otomatis begitu pesan pertama dikirim agar langsung tampil di Sidebar
_incoming_preview = st.session_state.get("pending_prompt") or st.session_state.get("main_chat_input")
_active_sess_obj = st.session_state.chat_sessions[st.session_state.current_session_id]
if _incoming_preview and not any(isinstance(m, HumanMessage) for m in _active_sess_obj["messages"]):
    _active_sess_obj["title"] = _make_chat_title(_incoming_preview)
    _active_sess_obj["first_prompt"] = _incoming_preview.strip()

sidebar_logo_html = (
    f'<img src="{main_logo_uri}" alt="Aurix AI Logo">'
    if main_logo_uri
    else "🪙"
)
hero_logo_html = (
    f'<img src="{main_logo_uri}" alt="Aurix AI Logo">'
    if main_logo_uri
    else "🪙"
)

# Sidebar Profesional Gaya Gemini / ChatGPT (Dropdown Cakupan -> +Obrolan Baru -> Riwayat)
with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-brand">
            <div class="sidebar-logo">{sidebar_logo_html}</div>
            <div>
                <div class="sidebar-title">Aurix AI</div>
                <div class="sidebar-sub">XAUUSD Learning Companion</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Cakupan Pembahasan", expanded=False):
        st.markdown(
            """
            <div class="topic-list">
                <div class="topic-item">
                    <strong><span class="ms-icon">public</span><span>Pasar Emas Global</span></strong>
                    Mekanisme XAUUSD, sesi pasar, standar LBMA & COMEX.
                </div>
                <div class="topic-item">
                    <strong><span class="ms-icon">candlestick_chart</span><span>Teknikal & Smart Money</span></strong>
                    Struktur pasar, indikator (EMA, RSI, Fibo, ATR) & konsep ICT.
                </div>
                <div class="topic-item">
                    <strong><span class="ms-icon">account_balance</span><span>Makroekonomi AS</span></strong>
                    Kebijakan FOMC, data CPI, PCE, NFP, DXY & US10Y Yield.
                </div>
                <div class="topic-item">
                    <strong><span class="ms-icon">shield</span><span>Risiko & Psikologi</span></strong>
                    Position sizing, RRR, jurnal evaluasi & kontrol emosi.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if st.button("＋ Obrolan Baru", key="new_chat_btn", use_container_width=True):
        # Cek apakah sudah ada sesi kosong agar tidak menumpuk sesi "Obrolan Baru" kosong
        empty_sid = next(
            (
                sid
                for sid, sess in reversed(list(st.session_state.chat_sessions.items()))
                if not any(isinstance(m, HumanMessage) for m in sess["messages"])
            ),
            None,
        )
        st.session_state.current_session_id = empty_sid or _create_chat_session()
        st.session_state.pop("pending_prompt", None)
        st.rerun()

    st.markdown('<div class="topic-section-title">Riwayat Obrolan</div>', unsafe_allow_html=True)

    visible_sessions = [
        (sid, sess)
        for sid, sess in reversed(list(st.session_state.chat_sessions.items()))
        if any(isinstance(m, HumanMessage) for m in sess["messages"])
        or sess["first_prompt"]
        or len(st.session_state.chat_sessions) > 1
    ]

    if not visible_sessions:
        st.markdown(
            '<div class="empty-history-note">Belum ada riwayat obrolan.<br>Mulai chat untuk menyimpan sesi di sini.</div>',
            unsafe_allow_html=True,
        )
    else:
        history_box = (
            st.container(height=340, border=False)
            if len(visible_sessions) > 6
            else st.container()
        )
        with history_box:
            for sid, sess in visible_sessions:
                is_active = sid == st.session_state.current_session_id
                col_chat, col_del = st.columns([0.82, 0.18])
                with col_chat:
                    btn_key = f"hist_active_{sid}" if is_active else f"hist_item_{sid}"
                    tooltip = sess["first_prompt"] or sess["title"]
                    if st.button(
                        f"💬 {sess['title']}",
                        key=btn_key,
                        help=tooltip,
                        use_container_width=True,
                    ):
                        if not is_active:
                            st.session_state.current_session_id = sid
                            st.session_state.pop("pending_prompt", None)
                            st.rerun()
                with col_del:
                    if st.button("✕", key=f"hist_del_{sid}", help="Hapus obrolan ini", use_container_width=True):
                        st.session_state.chat_sessions.pop(sid, None)
                        if not st.session_state.chat_sessions:
                            st.session_state.current_session_id = _create_chat_session()
                        elif st.session_state.current_session_id == sid:
                            st.session_state.current_session_id = next(
                                reversed(st.session_state.chat_sessions)
                            )
                        st.session_state.pop("pending_prompt", None)
                        st.rerun()

# Hero Header Utama di Area Chat
st.markdown(
    f"""
    <div class="aurix-hero">
        <div class="aurix-hero-top">
            <div class="aurix-brand-row">
                <div class="aurix-icon-box">{hero_logo_html}</div>
                <h1 class="aurix-title">Aurix AI</h1>
            </div>
            <span class="aurix-badge">Gold (XAUUSD) Education</span>
        </div>
        <p class="aurix-desc">
            Teman diskusi interaktif seputar pasar emas global, analisis teknikal,
            dinamika makroekonomi AS, hingga manajemen risiko dan psikologi trading.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

current_session = st.session_state.chat_sessions[st.session_state.current_session_id]
current_messages = current_session["messages"]

ASSISTANT_AVATAR = (
    ANSWER_LOGO_PATH if os.path.exists(ANSWER_LOGO_PATH) else ":material/auto_awesome:"
)
USER_AVATAR = USER_LOGO_PATH if USER_LOGO_PATH else ":material/person:"

# Menampilkan seluruh riwayat pesan sesi aktif ke layar
for msg in current_messages:
    is_user = isinstance(msg, HumanMessage)
    role = "user" if is_user else "assistant"
    avatar = USER_AVATAR if is_user else ASSISTANT_AVATAR
    with st.chat_message(role, avatar=avatar):
        st.markdown(msg.content)

# Input chat bawah (selalu dirender agar tetap menempel di bawah layar)
typed_input = st.chat_input("Tanya apa aja soal trading XAUUSD di sini...", key="main_chat_input")
active_input = st.session_state.pop("pending_prompt", None) or typed_input

# Tampilkan kartu inspirasi pertanyaan (Quick-Start Prompts) hanya saat obrolan sesi ini masih baru
has_user_messages = any(isinstance(m, HumanMessage) for m in current_messages)
if not has_user_messages and not active_input:
    st.markdown('<div class="starter-label">Mulai cepat dengan contoh topik:</div>', unsafe_allow_html=True)
    starter_prompts = [
        (
            "Konsep Smart Money (ICT)",
            ":material/candlestick_chart:",
            "Jelasin dong cara kerja Liquidity Sweep, Fair Value Gap (FVG), dan Order Block di XAUUSD!",
        ),
        (
            "Pengaruh FOMC & Yield AS",
            ":material/account_balance:",
            "Kenapa keputusan suku bunga FOMC dan yield obligasi US10Y bisa bikin XAUUSD bergerak kencang?",
        ),
        (
            "Simulasi Hitung Lot & Risiko",
            ":material/calculate:",
            "Modal aku $1.000, mau risiko 1% per trade dengan jarak Stop Loss $5 (500 poin). Berapa lot yang aman dan target TP RRR 1:3?",
        ),
        (
            "Cara Atasi Revenge Trading",
            ":material/psychology:",
            "Gimana cara ngatasin emosi pengen balas dendam (revenge trading) setelah kena Stop Loss beruntun?",
        ),
    ]
    col1, col2 = st.columns(2)
    for i, (label, icon_name, prompt_text) in enumerate(starter_prompts):
        target_col = col1 if i % 2 == 0 else col2
        with target_col:
            if st.button(label, key=f"starter_{i}", icon=icon_name, use_container_width=True):
                st.session_state.pending_prompt = prompt_text
                st.rerun()

# Proses Input Pengguna -> RAG Retrieval -> LLM Stream
if active_input:
    if current_session["title"] == "Obrolan Baru":
        current_session["title"] = _make_chat_title(active_input)
        current_session["first_prompt"] = active_input.strip()

    # Ambil pesan pengguna sebelumnya di sesi ini (jika ada) untuk konteks pencarian RAG multi-turn
    prev_user_messages = [
        m.content for m in current_messages if isinstance(m, HumanMessage)
    ]

    # Simpan dan tampilkan pesan pengguna
    current_messages.append(HumanMessage(content=active_input))
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(active_input)

    # Mencari potongan materi yang paling relevan dari folder data/ (RAG)
    retrieved_context = "Belum ada catatan materi yang cocok."
    if vector_store is not None:
        search_query = (
            f"{prev_user_messages[-1]}\n{active_input}"
            if prev_user_messages
            else active_input
        )
        relevant_docs = vector_store.similarity_search(search_query, k=4)
        if relevant_docs:
            formatted_chunks = []
            for idx, doc in enumerate(relevant_docs, start=1):
                source = doc.metadata.get("source", "data")
                formatted_chunks.append(f"[Materi {idx}: {source}]\n{doc.page_content}")
            retrieved_context = "\n\n---\n\n".join(formatted_chunks)

    # Menggabungkan SystemMessage + Konteks RAG + Riwayat Percakapan Sesi Aktif
    augmented_system_prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"=== MATERI REFERENSI ===\n{retrieved_context}\n========================"
    )
    messages_for_llm = [SystemMessage(content=augmented_system_prompt)] + current_messages

    # Memanggil Gemini API dengan indikator tunggu sampai kata pertama muncul
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        wait_indicator = st.empty()
        wait_indicator.caption("⏳ Bentar ya, Aurix AI lagi nyiapin jawaban...")
        try:
            def stream_generator():
                first_token = True
                for chunk in llm.stream(messages_for_llm):
                    content = chunk.content
                    if isinstance(content, str):
                        if content:
                            if first_token:
                                wait_indicator.empty()
                                first_token = False
                            yield content
                    elif isinstance(content, list):
                        for block in content:
                            if isinstance(block, str) and block:
                                if first_token:
                                    wait_indicator.empty()
                                    first_token = False
                                yield block
                            elif isinstance(block, dict) and block.get("type") == "text":
                                text = block.get("text", "")
                                if text:
                                    if first_token:
                                        wait_indicator.empty()
                                        first_token = False
                                    yield text
                if first_token:
                    wait_indicator.empty()

            ai_reply = st.write_stream(stream_generator())
            if isinstance(ai_reply, str) and ai_reply:
                current_messages.append(AIMessage(content=ai_reply))
        except Exception as e:
            wait_indicator.empty()
            current_messages.pop()
            error_msg = f"ada kendala sebentar, sabar yaa: `{e}`"
            st.error(error_msg)
