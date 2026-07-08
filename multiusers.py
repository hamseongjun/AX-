"""멀티유저 RAG 챗봇 — Supabase 사용자·세션·벡터 DB·스트리밍 답변."""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import re
import secrets
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

# ---------------------------------------------------------------------------
# Paths & environment
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"
LOGO_PATH = REPO_ROOT / "logo.png"

load_dotenv(dotenv_path=ENV_PATH)

MODEL_NAME = "gpt-4o-mini"
EMBED_MODEL = "text-embedding-ada-002"
EMBED_BATCH_SIZE = 10
VECTOR_INSERT_BATCH = 10
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
PBKDF2_ITERATIONS = 260_000

STYLE_CSS = """
<style>
h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
div.stButton > button:first-child {
  background-color: #ff69b4;
  color: #ffffff;
}
</style>
"""

# ---------------------------------------------------------------------------
# Logging (Streamlit Cloud 대응)
# ---------------------------------------------------------------------------
def _setup_logging() -> logging.Logger:
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.WARNING)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    log_name = f"multiusers_{datetime.now().strftime('%Y%m%d')}.log"
    candidates = [
        REPO_ROOT / "logs",
        Path(tempfile.gettempdir()) / "multiusers_logs",
    ]
    for log_dir in candidates:
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            probe = log_dir / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            fh = logging.FileHandler(log_dir / log_name, encoding="utf-8")
            fh.setLevel(logging.WARNING)
            fh.setFormatter(fmt)
            root.addHandler(fh)
            break
        except (PermissionError, OSError):
            continue

    for name in ("httpx", "httpcore", "urllib3", "openai", "langchain", "langchain_openai"):
        logging.getLogger(name).setLevel(logging.WARNING)

    return logging.getLogger("multiusers")


logger = _setup_logging()

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
ANSWER_STYLE_SYSTEM = """당신은 친절하고 공손한 AI 어시스턴트입니다.

답변 규칙:
- 반드시 마크다운 헤딩(# ## ###)으로 구조화하세요. 주요 주제는 #, 세부는 ##, 구체 설명은 ###.
- 서술형으로 완전한 문장을 사용하고 존댓말로 작성하세요.
- 구분선(---, ===, ___)은 사용하지 마세요.
- 취소선(~~텍스트~~)은 사용하지 마세요.
- 참조 표시, 각주, 출처 문구, URL 인용 문장은 넣지 마세요.
"""


def remove_separators(text: str) -> str:
    out = re.sub(r"~~([^~]*)~~", r"\1", text)
    out = re.sub(r"(?m)^\s*-{3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*={3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*_{3,}\s*$", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


# ---------------------------------------------------------------------------
# Config & Supabase
# ---------------------------------------------------------------------------
def get_config_value(key: str) -> str:
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip()
    except Exception:  # noqa: BLE001
        pass
    return os.getenv(key, "").strip()


def _missing_keys() -> list[str]:
    missing: list[str] = []
    for key in ("OPENAI_API_KEY", "SUPABASE_URL", "SUPABASE_ANON_KEY"):
        if not get_config_value(key):
            missing.append(key)
    return missing


@st.cache_resource
def get_supabase_client() -> Client:
    url = get_config_value("SUPABASE_URL")
    key = get_config_value("SUPABASE_ANON_KEY")
    return create_client(url, key)


@st.cache_resource
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=EMBED_MODEL,
        api_key=get_config_value("OPENAI_API_KEY"),
    )


def get_llm(temperature: float = 0.7) -> ChatOpenAI:
    key = get_config_value("OPENAI_API_KEY")
    if not key:
        raise ValueError("OPENAI_API_KEY가 설정되어 있지 않습니다.")
    return ChatOpenAI(model=MODEL_NAME, temperature=temperature, api_key=key)


# ---------------------------------------------------------------------------
# Auth (PBKDF2-SHA256)
# ---------------------------------------------------------------------------
def hash_password(password: str) -> str:
    salt = os.urandom(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return base64.b64encode(salt + dk).decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        raw = base64.b64decode(password_hash.encode("ascii"))
    except (ValueError, UnicodeEncodeError):
        return False
    if len(raw) < 17:
        return False
    salt, stored = raw[:16], raw[16:]
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    return secrets.compare_digest(dk, stored)


def register_user(supabase: Client, login_id: str, password: str) -> dict[str, str] | None:
    login_id = login_id.strip()
    if not login_id or not password:
        return None
    existing = (
        supabase.table("user")
        .select("id")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    if existing.data:
        return None
    resp = (
        supabase.table("user")
        .insert({"login_id": login_id, "password_hash": hash_password(password)})
        .execute()
    )
    row = resp.data[0]
    return {"id": str(row["id"]), "login_id": row["login_id"]}


def login_user(supabase: Client, login_id: str, password: str) -> dict[str, str] | None:
    login_id = login_id.strip()
    if not login_id or not password:
        return None
    resp = (
        supabase.table("user")
        .select("id, login_id, password_hash")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    if not resp.data:
        return None
    row = resp.data[0]
    if not verify_password(password, row["password_hash"]):
        return None
    return {"id": str(row["id"]), "login_id": row["login_id"]}


def get_current_user_id() -> str:
    user = st.session_state.get("logged_in_user")
    if not user:
        raise ValueError("로그인이 필요합니다.")
    return str(user["id"])


def logout_user() -> None:
    st.session_state.logged_in_user = None
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.processed_names = []
    st.session_state.current_session_id = None
    st.session_state.pending_vector_session_id = None
    st.session_state.sessions_list = []
    st.session_state.sidebar_selected_session = None
    st.session_state.last_loaded_session = None
    st.session_state.show_vectordb_files = False


# ---------------------------------------------------------------------------
# Session DB helpers (user_id 필터)
# ---------------------------------------------------------------------------
def fetch_sessions(supabase: Client, user_id: str) -> list[dict[str, Any]]:
    resp = (
        supabase.table("chat_sessions")
        .select("id, title, created_at, updated_at")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return resp.data or []


def fetch_messages(supabase: Client, user_id: str, session_id: str) -> list[dict[str, str]]:
    resp = (
        supabase.table("chat_messages")
        .select("role, content, sequence_num")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .order("sequence_num")
        .execute()
    )
    rows = resp.data or []
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def fetch_vector_file_names(supabase: Client, user_id: str, session_id: str) -> list[str]:
    resp = (
        supabase.table("vector_documents")
        .select("file_name")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .execute()
    )
    names = {row["file_name"] for row in (resp.data or []) if row.get("file_name")}
    return sorted(names)


def upsert_messages(
    supabase: Client,
    user_id: str,
    session_id: str,
    messages: list[dict[str, str]],
) -> None:
    supabase.table("chat_messages").delete().eq("user_id", user_id).eq("session_id", session_id).execute()
    if not messages:
        return
    rows = [
        {
            "user_id": user_id,
            "session_id": session_id,
            "role": m["role"],
            "content": m["content"],
            "sequence_num": idx,
        }
        for idx, m in enumerate(messages)
    ]
    supabase.table("chat_messages").insert(rows).execute()


def touch_session(
    supabase: Client,
    user_id: str,
    session_id: str,
    title: str | None = None,
) -> None:
    payload: dict[str, Any] = {"updated_at": datetime.utcnow().isoformat()}
    if title:
        payload["title"] = title
    supabase.table("chat_sessions").update(payload).eq("user_id", user_id).eq("id", session_id).execute()


def create_session(supabase: Client, user_id: str, title: str) -> str:
    resp = (
        supabase.table("chat_sessions")
        .insert({"user_id": user_id, "title": title})
        .execute()
    )
    return str(resp.data[0]["id"])


def delete_session_db(supabase: Client, user_id: str, session_id: str) -> None:
    supabase.table("chat_sessions").delete().eq("user_id", user_id).eq("id", session_id).execute()


def generate_session_title(llm: ChatOpenAI, first_q: str, first_a: str) -> str:
    prompt = (
        "다음 첫 번째 질문과 답변을 15자 이내 한국어 제목 한 줄로 요약하세요.\n"
        "따옴표, 설명, 부가 문장 없이 제목만 출력하세요.\n\n"
        f"[질문]\n{first_q[:500]}\n\n[답변]\n{first_a[:800]}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        title = str(getattr(out, "content", "") or "").strip()
        title = title.strip("\"'").replace("\n", " ")
        if title:
            return title[:50]
    except Exception as exc:  # noqa: BLE001
        logger.warning("세션 제목 생성 실패: %s", exc)
    return f"세션 {datetime.now().strftime('%Y-%m-%d %H:%M')}"


def copy_vectors_to_session(
    supabase: Client,
    user_id: str,
    source_session_id: str,
    target_session_id: str,
) -> None:
    if source_session_id == target_session_id:
        return
    resp = (
        supabase.table("vector_documents")
        .select("file_name, content, metadata, embedding")
        .eq("user_id", user_id)
        .eq("session_id", source_session_id)
        .execute()
    )
    rows = resp.data or []
    if not rows:
        return
    payload = [
        {
            "user_id": user_id,
            "session_id": target_session_id,
            "file_name": row["file_name"],
            "content": row["content"],
            "metadata": row.get("metadata") or {},
            "embedding": row["embedding"],
        }
        for row in rows
    ]
    for i in range(0, len(payload), VECTOR_INSERT_BATCH):
        supabase.table("vector_documents").insert(payload[i : i + VECTOR_INSERT_BATCH]).execute()


# ---------------------------------------------------------------------------
# Vector store (direct Supabase insert + RPC retrieval)
# ---------------------------------------------------------------------------
def store_pdf_documents(
    supabase: Client,
    user_id: str,
    session_id: str,
    uploaded_files: list[Any],
    embeddings: OpenAIEmbeddings,
) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    processed_names: list[str] = []

    for uf in uploaded_files:
        file_name = uf.name
        suffix = Path(file_name).suffix.lower() or ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uf.getvalue())
            tmp_path = tmp.name
        try:
            docs = PyPDFLoader(tmp_path).load()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        if not docs:
            continue

        splits = splitter.split_documents(docs)
        for chunk in splits:
            chunk.metadata = dict(chunk.metadata or {})
            chunk.metadata["file_name"] = file_name

        texts = [c.page_content for c in splits]
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch_texts = texts[i : i + EMBED_BATCH_SIZE]
            batch_splits = splits[i : i + EMBED_BATCH_SIZE]
            vectors = embeddings.embed_documents(batch_texts)
            rows = [
                {
                    "user_id": user_id,
                    "session_id": session_id,
                    "file_name": file_name,
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "embedding": vec,
                }
                for doc, vec in zip(batch_splits, vectors, strict=True)
            ]
            for j in range(0, len(rows), VECTOR_INSERT_BATCH):
                supabase.table("vector_documents").insert(
                    rows[j : j + VECTOR_INSERT_BATCH]
                ).execute()

        processed_names.append(file_name)

    return processed_names


def retrieve_documents_rpc(
    supabase: Client,
    embeddings: OpenAIEmbeddings,
    user_id: str,
    session_id: str,
    query: str,
    k: int = 10,
) -> list[Document]:
    query_vec = embeddings.embed_query(query)
    try:
        resp = supabase.rpc(
            "match_vector_documents",
            {
                "query_embedding": query_vec,
                "match_count": k,
                "filter_session_id": session_id,
                "filter_user_id": user_id,
            },
        ).execute()
        docs: list[Document] = []
        for row in resp.data or []:
            meta = dict(row.get("metadata") or {})
            meta["file_name"] = row.get("file_name", "")
            meta["similarity"] = row.get("similarity")
            docs.append(Document(page_content=row.get("content", ""), metadata=meta))
        return docs
    except Exception as exc:  # noqa: BLE001
        logger.warning("RPC 검색 실패, 대체 검색 시도: %s", exc)
        return _retrieve_documents_fallback(supabase, user_id, session_id, query, k)


def _retrieve_documents_fallback(
    supabase: Client,
    user_id: str,
    session_id: str,
    query: str,
    k: int,
) -> list[Document]:
    resp = (
        supabase.table("vector_documents")
        .select("content, file_name, metadata")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .limit(200)
        .execute()
    )
    rows = resp.data or []
    query_lower = query.lower()
    scored: list[tuple[int, dict[str, Any]]] = []
    for row in rows:
        content = row.get("content", "")
        score = sum(content.lower().count(w) for w in query_lower.split() if len(w) > 1)
        scored.append((score, row))
    scored.sort(key=lambda x: x[0], reverse=True)
    docs: list[Document] = []
    for _, row in scored[:k]:
        meta = dict(row.get("metadata") or {})
        meta["file_name"] = row.get("file_name", "")
        docs.append(Document(page_content=row.get("content", ""), metadata=meta))
    return docs


# ---------------------------------------------------------------------------
# RAG & follow-up
# ---------------------------------------------------------------------------
def _format_memory_block(messages: list[dict[str, str]], max_items: int = 50) -> str:
    tail = messages[-max_items:] if len(messages) > max_items else messages
    lines: list[str] = []
    for m in tail:
        content = (m.get("content") or "").strip()
        if not content:
            continue
        prefix = "사용자" if m.get("role") == "user" else "어시스턴트"
        lines.append(f"{prefix}: {content}")
    return "\n".join(lines)


def _build_rag_messages(
    question: str,
    context: str,
    memory_text: str,
) -> list[SystemMessage | HumanMessage]:
    sys = f"""{ANSWER_STYLE_SYSTEM}

아래 [대화 맥락]과 [참고 문서]를 활용해 답하세요. 참고 문서에 없는 내용은 추측하지 말고 한계를 밝히세요.
[대화 맥락]
{memory_text or "(없음)"}

[참고 문서]
{context}
"""
    return [SystemMessage(content=sys), HumanMessage(content=question)]


def _generate_followup_section(llm: ChatOpenAI, user_q: str, answer: str) -> str:
    trimmed = answer[:8000]
    prompt = (
        "다음 사용자 질문과 답변을 바탕으로, 이어서 물어볼 만한 후속 질문을 한국어로 정확히 3개만 작성하세요.\n"
        "형식:\n1. ...\n2. ...\n3. ...\n"
        "설명 문장이나 다른 텍스트는 출력하지 마세요.\n\n"
        f"[사용자 질문]\n{user_q}\n\n[답변]\n{trimmed}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        raw = remove_separators(str(getattr(out, "content", "") or ""))
        if raw.strip():
            return f"\n\n### 💡 다음에 물어볼 수 있는 질문들\n\n{raw.strip()}\n"
    except Exception as exc:  # noqa: BLE001
        logger.warning("후속 질문 생성 실패: %s", exc)
    return ""


def auto_save_session(supabase: Client, user_id: str, llm: ChatOpenAI | None = None) -> None:
    messages = st.session_state.chat_history
    if not messages:
        return

    session_id = st.session_state.current_session_id
    if not session_id:
        title = _default_auto_title(messages, llm)
        session_id = create_session(supabase, user_id, title)
        st.session_state.current_session_id = session_id

    upsert_messages(supabase, user_id, session_id, messages)
    touch_session(supabase, user_id, session_id)
    st.session_state.sessions_list = fetch_sessions(supabase, user_id)


def _default_auto_title(messages: list[dict[str, str]], llm: ChatOpenAI | None) -> str:
    first_q = next((m["content"] for m in messages if m["role"] == "user"), "")
    first_a = next((m["content"] for m in messages if m["role"] == "assistant"), "")
    if first_q and first_a and llm is not None:
        return generate_session_title(llm, first_q, first_a)
    if first_q:
        return first_q[:30] + ("..." if len(first_q) > 30 else "")
    return f"자동 저장 {datetime.now().strftime('%Y-%m-%d %H:%M')}"


def manual_save_session(supabase: Client, user_id: str, llm: ChatOpenAI) -> str | None:
    messages = st.session_state.chat_history
    if not messages:
        st.warning("저장할 대화가 없습니다.")
        return None

    first_q = next((m["content"] for m in messages if m["role"] == "user"), "")
    first_a = next((m["content"] for m in messages if m["role"] == "assistant"), "답변 없음")
    title = generate_session_title(llm, first_q, first_a) if first_q else f"세션 {datetime.now().strftime('%H:%M')}"

    new_id = create_session(supabase, user_id, title)
    upsert_messages(supabase, user_id, new_id, messages)

    old_id = st.session_state.current_session_id
    if old_id:
        copy_vectors_to_session(supabase, user_id, old_id, new_id)
    elif st.session_state.pending_vector_session_id:
        copy_vectors_to_session(
            supabase, user_id, st.session_state.pending_vector_session_id, new_id
        )

    st.session_state.current_session_id = new_id
    st.session_state.sessions_list = fetch_sessions(supabase, user_id)
    st.session_state.sidebar_selected_session = new_id
    return new_id


def load_session_into_ui(supabase: Client, user_id: str, session_id: str) -> None:
    messages = fetch_messages(supabase, user_id, session_id)
    file_names = fetch_vector_file_names(supabase, user_id, session_id)
    st.session_state.current_session_id = session_id
    st.session_state.chat_history = messages
    st.session_state.conversation_memory = messages[-50:]
    st.session_state.processed_names = file_names
    st.session_state.sidebar_selected_session = session_id


def ensure_session_for_vectors(supabase: Client, user_id: str) -> str:
    session_id = st.session_state.current_session_id
    if session_id:
        return session_id
    title = f"작업 세션 {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    session_id = create_session(supabase, user_id, title)
    st.session_state.current_session_id = session_id
    st.session_state.pending_vector_session_id = session_id
    st.session_state.sessions_list = fetch_sessions(supabase, user_id)
    return session_id


# ---------------------------------------------------------------------------
# Streamlit session state & UI
# ---------------------------------------------------------------------------
def _init_session() -> None:
    defaults = {
        "logged_in_user": None,
        "chat_history": [],
        "conversation_memory": [],
        "processed_names": [],
        "current_session_id": None,
        "pending_vector_session_id": None,
        "sessions_list": [],
        "sidebar_selected_session": None,
        "last_loaded_session": None,
        "show_vectordb_files": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _render_header() -> None:
    st.markdown(STYLE_CSS, unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1, 4, 1])
    with c1:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("### 📚")
    with c2:
        st.markdown(
            """
<h1 style="text-align:center; margin:0;">
  <span style="color:#1f77b4;">숭실대학교</span>
  <span style="color:#ff8c00;">RAG 챗봇</span>
</h1>
""",
            unsafe_allow_html=True,
        )
    with c3:
        st.empty()


def _render_auth_screen(supabase: Client) -> None:
    st.markdown(STYLE_CSS, unsafe_allow_html=True)

    _, center, _ = st.columns([1, 2, 1])
    with center:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=160)
        else:
            st.markdown("### 📚")

        st.markdown(
            """
<h1 style="text-align:center; margin-top:0.5rem;">
  <span style="color:#1f77b4;">숭실대학교</span>
  <span style="color:#ff8c00;">RAG 챗봇</span>
</h1>
""",
            unsafe_allow_html=True,
        )

        tab_login, tab_signup = st.tabs(["로그인", "회원가입"])

        with tab_login:
            login_id = st.text_input("아이디", key="auth_login_id")
            password = st.text_input("비밀번호", type="password", key="auth_login_password")
            if st.button("로그인", use_container_width=True, key="auth_login_btn"):
                try:
                    user = login_user(supabase, login_id, password)
                    if user:
                        st.session_state.logged_in_user = user
                        st.session_state.sessions_list = fetch_sessions(supabase, user["id"])
                        st.success(f"{user['login_id']}님, 환영합니다!")
                        st.rerun()
                    else:
                        st.error("아이디 또는 비밀번호가 올바르지 않습니다.")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("로그인 실패: %s", exc)
                    st.error(f"로그인 중 오류가 발생했습니다: {exc}")

        with tab_signup:
            new_id = st.text_input("아이디", key="auth_signup_id")
            new_pw = st.text_input("비밀번호", type="password", key="auth_signup_password")
            new_pw2 = st.text_input("비밀번호 확인", type="password", key="auth_signup_password2")
            if st.button("회원가입", use_container_width=True, key="auth_signup_btn"):
                if not new_id.strip():
                    st.warning("아이디를 입력해 주세요.")
                elif not new_pw:
                    st.warning("비밀번호를 입력해 주세요.")
                elif new_pw != new_pw2:
                    st.warning("비밀번호가 일치하지 않습니다.")
                else:
                    try:
                        user = register_user(supabase, new_id, new_pw)
                        if user:
                            st.session_state.logged_in_user = user
                            st.session_state.sessions_list = fetch_sessions(supabase, user["id"])
                            st.success(f"{user['login_id']}님, 회원가입이 완료되었습니다.")
                            st.rerun()
                        else:
                            st.error("이미 사용 중인 아이디입니다.")
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("회원가입 실패: %s", exc)
                        st.error(f"회원가입 중 오류가 발생했습니다: {exc}")


def _render_sidebar(
    supabase: Client,
    user_id: str,
    login_id: str,
    llm: ChatOpenAI,
    embeddings: OpenAIEmbeddings,
) -> None:
    st.markdown(f"**{login_id}** 님")

    if st.button("로그아웃", use_container_width=True):
        logout_user()
        st.rerun()

    st.markdown("---")
    st.markdown("### 세션 관리")

    sessions = st.session_state.sessions_list
    options: dict[str, str] = {s["title"]: s["id"] for s in sessions}
    title_list = ["(세션 선택)"] + list(options.keys())

    prev = st.session_state.get("sidebar_selected_session")
    default_idx = 0
    if prev and prev in options.values():
        for i, title in enumerate(title_list):
            if title != "(세션 선택)" and options[title] == prev:
                default_idx = i
                break

    selected_title = st.selectbox("세션 선택", title_list, index=default_idx)
    if selected_title != "(세션 선택)":
        selected_id = options[selected_title]
        if selected_id != st.session_state.last_loaded_session:
            load_session_into_ui(supabase, user_id, selected_id)
            st.session_state.last_loaded_session = selected_id
            st.rerun()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("세션저장", use_container_width=True):
            new_id = manual_save_session(supabase, user_id, llm)
            if new_id:
                st.success("새 세션이 저장되었습니다.")
                st.rerun()
    with col2:
        if st.button("세션로드", use_container_width=True):
            if selected_title == "(세션 선택)":
                st.warning("로드할 세션을 선택해 주세요.")
            else:
                load_session_into_ui(supabase, user_id, options[selected_title])
                st.session_state.last_loaded_session = options[selected_title]
                st.success("세션이 로드되었습니다.")
                st.rerun()

    col3, col4 = st.columns(2)
    with col3:
        if st.button("세션삭제", use_container_width=True):
            if selected_title == "(세션 선택)":
                st.warning("삭제할 세션을 선택해 주세요.")
            else:
                sid = options[selected_title]
                delete_session_db(supabase, user_id, sid)
                if st.session_state.current_session_id == sid:
                    st.session_state.current_session_id = None
                    st.session_state.chat_history = []
                    st.session_state.conversation_memory = []
                    st.session_state.processed_names = []
                st.session_state.sessions_list = fetch_sessions(supabase, user_id)
                st.session_state.sidebar_selected_session = None
                st.session_state.last_loaded_session = None
                st.success("세션이 삭제되었습니다.")
                st.rerun()
    with col4:
        if st.button("화면초기화", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.conversation_memory = []
            st.session_state.processed_names = []
            st.session_state.current_session_id = None
            st.session_state.pending_vector_session_id = None
            st.session_state.sidebar_selected_session = None
            st.session_state.last_loaded_session = None
            st.session_state.show_vectordb_files = False
            st.rerun()

    if st.button("vectordb", use_container_width=True):
        st.session_state.show_vectordb_files = True

    if st.session_state.get("show_vectordb_files"):
        sid = st.session_state.current_session_id
        if not sid:
            st.info("현재 활성 세션이 없습니다.")
        else:
            names = fetch_vector_file_names(supabase, user_id, sid)
            if names:
                st.markdown("**Vector DB 파일 목록**")
                for name in names:
                    st.text(f"- {name}")
            else:
                st.info("Vector DB에 저장된 파일이 없습니다.")

    st.markdown("---")
    uploads = st.file_uploader(
        "PDF 파일 업로드",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("파일 처리하기"):
        if not uploads:
            st.warning("업로드된 PDF가 없습니다.")
        else:
            try:
                session_id = ensure_session_for_vectors(supabase, user_id)
                names = store_pdf_documents(
                    supabase, user_id, session_id, list(uploads), embeddings
                )
                existing = set(st.session_state.processed_names)
                st.session_state.processed_names = sorted(existing | set(names))
                auto_save_session(supabase, user_id, llm)
                st.success("PDF 처리 및 자동 저장이 완료되었습니다.")
            except Exception as exc:  # noqa: BLE001
                logger.warning("PDF 처리 실패: %s", exc)
                st.error(f"PDF 처리 중 오류: {exc}")

    if st.session_state.processed_names:
        st.markdown("**처리된 파일**")
        for name in st.session_state.processed_names:
            st.text(f"- {name}")

    st.markdown("---")
    st.text(
        f"모델: {MODEL_NAME}\n"
        f"사용자: {login_id}\n"
        f"현재 세션 ID: {st.session_state.current_session_id or '없음'}\n"
        f"대화 메시지 수: {len(st.session_state.chat_history)}\n"
        f"저장된 세션 수: {len(st.session_state.sessions_list)}"
    )


def _render_dashboard(supabase: Client, user_id: str, login_id: str) -> None:
    llm = get_llm()
    embeddings = get_embeddings()

    _render_header()

    if not st.session_state.sessions_list:
        try:
            st.session_state.sessions_list = fetch_sessions(supabase, user_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("세션 목록 조회 실패: %s", exc)
            st.error(
                "Supabase 세션 목록을 불러오지 못했습니다. "
                "`multiusers-ref.sql`을 Supabase SQL Editor에서 실행했는지 확인해 주세요."
            )
            st.code(str(exc))
            return

    with st.sidebar:
        _render_sidebar(supabase, user_id, login_id, llm, embeddings)

    if not st.session_state.chat_history:
        st.markdown(
            f"### 안녕하세요, **{login_id}**님!\n\n"
            "PDF를 업로드하고 질문하시면 문서 기반으로 답변해 드립니다. "
            "사이드바에서 세션을 관리하거나 이전 대화를 불러올 수 있습니다."
        )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(remove_separators(msg["content"]))

    user_input = st.chat_input("질문을 입력하세요")
    if not user_input:
        return

    st.session_state.chat_history.append({"role": "user", "content": user_input})
    st.session_state.conversation_memory.append({"role": "user", "content": user_input})
    if len(st.session_state.conversation_memory) > 50:
        st.session_state.conversation_memory = st.session_state.conversation_memory[-50:]

    with st.chat_message("user"):
        st.markdown(remove_separators(user_input))

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""

        try:
            session_id = st.session_state.current_session_id
            mem_txt = _format_memory_block(st.session_state.conversation_memory[:-1])

            if session_id and fetch_vector_file_names(supabase, user_id, session_id):
                docs = retrieve_documents_rpc(
                    supabase, embeddings, user_id, session_id, user_input, k=10
                )
                context = "\n\n".join(d.page_content for d in docs)
                messages = _build_rag_messages(user_input, context, mem_txt)
                acc = ""
                for chunk in llm.stream(messages):
                    piece = getattr(chunk, "content", "") or ""
                    if piece:
                        acc += piece
                        placeholder.markdown(remove_separators(acc) + "▌")
                full_answer = remove_separators(acc)
                placeholder.markdown(full_answer)

                follow = _generate_followup_section(llm, user_input, full_answer)
                if follow:
                    full_answer += follow
                    placeholder.markdown(remove_separators(full_answer))
            else:
                sys = f"{ANSWER_STYLE_SYSTEM}\n\n[대화 맥락]\n{mem_txt or '(없음)'}"
                msgs = [SystemMessage(content=sys), HumanMessage(content=user_input)]
                acc = ""
                for chunk in llm.stream(msgs):
                    piece = getattr(chunk, "content", "") or ""
                    if piece:
                        acc += piece
                        placeholder.markdown(remove_separators(acc) + "▌")
                full_answer = remove_separators(acc)
                placeholder.markdown(full_answer)

        except Exception as exc:  # noqa: BLE001
            logger.warning("답변 생성 실패: %s", exc)
            full_answer = f"# 오류\n\n요청 처리 중 문제가 발생했습니다.\n\n`{exc}`"
            placeholder.markdown(remove_separators(full_answer))

        st.session_state.chat_history.append({"role": "assistant", "content": full_answer})
        st.session_state.conversation_memory.append({"role": "assistant", "content": full_answer})
        if len(st.session_state.conversation_memory) > 50:
            st.session_state.conversation_memory = st.session_state.conversation_memory[-50:]

        try:
            auto_save_session(supabase, user_id, llm)
        except Exception as exc:  # noqa: BLE001
            logger.warning("자동 저장 실패: %s", exc)


def main() -> None:
    st.set_page_config(
        page_title="숭실대학교 RAG 챗봇",
        page_icon="📚",
        layout="wide",
    )
    _init_session()

    missing = _missing_keys()
    if missing:
        st.error(
            "다음 환경변수가 설정되어 있지 않습니다: "
            + ", ".join(missing)
        )
        st.info(
            f"로컬: `.env` 경로 `{ENV_PATH}`\n\n"
            "Streamlit Cloud: Settings → Secrets에 키를 설정하세요."
        )
        return

    supabase = get_supabase_client()

    if not st.session_state.logged_in_user:
        _render_auth_screen(supabase)
        return

    user = st.session_state.logged_in_user
    _render_dashboard(supabase, user["id"], user["login_id"])


if __name__ == "__main__":
    main()
