"""멀티유저/멀티세션 RAG 챗봇 — user 테이블 로그인 + Supabase 세션/벡터 저장."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import bcrypt
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from supabase import Client, create_client

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"
LOGO_PATH = REPO_ROOT / "logo.png"
MODEL_NAME = "gpt-4o-mini"
VECTOR_BATCH = 10
CHATBOT_TITLE = "기획예산처 RAG 챗봇"

load_dotenv(dotenv_path=ENV_PATH)


def _resolve_log_dir() -> Path | None:
    """쓰기 가능한 로그 디렉터리. Streamlit Cloud 등 읽기 전용 배포 환경 대응."""
    app_dir = Path(__file__).resolve().parent
    candidates = [
        app_dir / "logs",
        REPO_ROOT / "logs",
        Path(tempfile.gettempdir()) / "multiusers_logs",
    ]
    seen: set[Path] = set()
    for d in candidates:
        try:
            resolved = d.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        try:
            resolved.mkdir(parents=True, exist_ok=True)
            probe = resolved / ".write_probe"
            probe.write_text("", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return resolved
        except OSError:
            continue
    return None


def _setup_logging() -> logging.Logger:
    log_dir = _resolve_log_dir()
    log_name = f"multiusers_{datetime.now().strftime('%Y%m%d')}.log"

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.WARNING)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    if log_dir is not None:
        fh = logging.FileHandler(log_dir / log_name, encoding="utf-8")
        fh.setLevel(logging.WARNING)
        fh.setFormatter(fmt)
        root.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setLevel(logging.WARNING)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    for name in ("httpx", "httpcore", "urllib3", "openai", "langchain", "langchain_openai"):
        logging.getLogger(name).setLevel(logging.WARNING)

    return logging.getLogger("multiusers")


logger = _setup_logging()

ANSWER_STYLE_SYSTEM = """당신은 친절하고 공손한 AI 어시스턴트입니다.

답변 규칙:
- 반드시 마크다운 헤딩(# ## ###)으로 구조화하세요. 주요 주제는 #, 세부는 ##, 구체 설명은 ###.
- 서술형으로 완전한 문장을 사용하고 존댓말로 작성하세요.
- 구분선(---, ===, ___)은 사용하지 마세요.
- 취소선(~~텍스트~~)은 사용하지 마세요.
- 참조 표시, 각주, 출처 문구, URL 인용 문장은 넣지 마세요.
"""


# ---------------------------------------------------------------------------
# Config: st.secrets → .env
# ---------------------------------------------------------------------------
def _config_value(key: str) -> str:
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            val = st.secrets[key]
            if val is not None and str(val).strip():
                return str(val).strip()
    except Exception:
        pass
    return os.getenv(key, "").strip()


def _apply_config_to_environ() -> None:
    for key in ("OPENAI_API_KEY", "SUPABASE_URL", "SUPABASE_ANON_KEY"):
        val = _config_value(key)
        if val:
            os.environ[key] = val


def _env_status() -> dict[str, bool]:
    return {
        "openai": bool(_config_value("OPENAI_API_KEY")),
        "supabase_url": bool(_config_value("SUPABASE_URL")),
        "supabase_key": bool(_config_value("SUPABASE_ANON_KEY")),
    }


def _missing_keys_message() -> str | None:
    env = _env_status()
    if all(env.values()):
        return None
    missing: list[str] = []
    if not env["openai"]:
        missing.append("OPENAI_API_KEY")
    if not env["supabase_url"]:
        missing.append("SUPABASE_URL")
    if not env["supabase_key"]:
        missing.append("SUPABASE_ANON_KEY")
    hint = (
        "Streamlit Cloud에서는 **Settings → Secrets**에, "
        "로컬에서는 `.env`에 설정해 주세요."
    )
    return f"다음 키가 필요합니다: **{', '.join(missing)}**. {hint}"


def _get_supabase() -> Client | None:
    url = _config_value("SUPABASE_URL")
    key = _config_value("SUPABASE_ANON_KEY")
    if not url or not key:
        return None
    return create_client(url, key)


def _get_llm() -> ChatOpenAI | None:
    key = _config_value("OPENAI_API_KEY")
    if not key:
        return None
    return ChatOpenAI(model=MODEL_NAME, temperature=0.7, api_key=key)


def _get_embeddings() -> OpenAIEmbeddings | None:
    key = _config_value("OPENAI_API_KEY")
    if not key:
        return None
    return OpenAIEmbeddings(api_key=key)


# ---------------------------------------------------------------------------
# Auth (user table; bcrypt)
# ---------------------------------------------------------------------------
def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(
            password.encode("utf-8"),
            password_hash.encode("utf-8"),
        )
    except ValueError:
        return False


def register_user(sb: Client, login_id: str, password: str) -> tuple[bool, str]:
    login_id = login_id.strip()
    if not login_id or not password:
        return False, "아이디와 비밀번호를 입력해 주세요."
    if len(login_id) < 3:
        return False, "아이디는 3자 이상이어야 합니다."
    if len(password) < 4:
        return False, "비밀번호는 4자 이상이어야 합니다."

    existing = (
        sb.table("user")
        .select("id")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    if existing.data:
        return False, "이미 사용 중인 아이디입니다."

    sb.table("user").insert(
        {
            "login_id": login_id,
            "password_hash": hash_password(password),
        }
    ).execute()
    return True, "회원가입이 완료되었습니다. 로그인해 주세요."


def login_user(sb: Client, login_id: str, password: str) -> tuple[bool, str, str | None]:
    login_id = login_id.strip()
    if not login_id or not password:
        return False, "아이디와 비밀번호를 입력해 주세요.", None

    res = (
        sb.table("user")
        .select("id, password_hash")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    if not res.data:
        return False, "아이디 또는 비밀번호가 올바르지 않습니다.", None

    row = res.data[0]
    if not verify_password(password, row["password_hash"]):
        return False, "아이디 또는 비밀번호가 올바르지 않습니다.", None

    return True, "로그인되었습니다.", row["id"]


def logout_user() -> None:
    for key in (
        "logged_in",
        "user_id",
        "login_id",
        "chat_history",
        "conversation_memory",
        "processed_names",
        "current_session_id",
        "session_title",
        "sessions_cache",
        "selected_session_id",
        "_title_generated",
        "session_pick",
        "_sb_client",
    ):
        if key in st.session_state:
            del st.session_state[key]
    _init_session()


def current_user_id() -> str | None:
    if not st.session_state.get("logged_in"):
        return None
    return st.session_state.get("user_id")


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def remove_separators(text: str) -> str:
    out = re.sub(r"~~([^~]*)~~", r"\1", text)
    out = re.sub(r"(?m)^\s*-{3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*={3,}\s*$", "", out)
    out = re.sub(r"(?m)^\s*_{3,}\s*$", "", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _format_memory_block(messages: list[dict[str, str]], max_items: int = 50) -> str:
    tail = messages[-max_items:] if len(messages) > max_items else messages
    lines: list[str] = []
    for m in tail:
        role = m.get("role", "")
        content = (m.get("content") or "").strip()
        if not content:
            continue
        prefix = "사용자" if role == "user" else "어시스턴트"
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
        raw = getattr(out, "content", str(out)) or ""
    except Exception as exc:  # noqa: BLE001
        logger.warning("Follow-up generation failed: %s", exc)
        return ""

    raw = remove_separators(str(raw))
    if not raw.strip():
        return ""
    return f"\n\n### 💡 다음에 물어볼 수 있는 질문들\n\n{raw.strip()}\n"


def _generate_session_title(llm: ChatOpenAI, user_q: str, assistant_a: str) -> str:
    prompt = (
        "다음 첫 질문과 답변을 한 줄로 요약하는 세션 제목을 한국어 15자 이내로 작성하세요.\n"
        "제목만 출력하고 따옴표나 설명은 넣지 마세요.\n\n"
        f"질문: {user_q[:500]}\n답변: {assistant_a[:800]}"
    )
    try:
        out = llm.invoke([HumanMessage(content=prompt)])
        title = (getattr(out, "content", str(out)) or "").strip()
        title = title.strip("\"'")
        return title[:80] if title else "새 세션"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Title generation failed: %s", exc)
        return "새 세션"


# ---------------------------------------------------------------------------
# Supabase (always filtered by user_id)
# ---------------------------------------------------------------------------
def fetch_sessions(sb: Client, user_id: str) -> list[dict[str, Any]]:
    res = (
        sb.table("chat_sessions")
        .select("id, title, created_at, updated_at, processed_files")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return res.data or []


def fetch_messages(sb: Client, user_id: str, session_id: str) -> list[dict[str, str]]:
    res = (
        sb.table("chat_messages")
        .select("role, content, seq")
        .eq("user_id", user_id)
        .eq("session_id", session_id)
        .order("seq")
        .execute()
    )
    rows = res.data or []
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def _session_owned(sb: Client, user_id: str, session_id: str) -> bool:
    res = (
        sb.table("chat_sessions")
        .select("id")
        .eq("user_id", user_id)
        .eq("id", session_id)
        .limit(1)
        .execute()
    )
    return bool(res.data)


def ensure_session_row(
    sb: Client,
    user_id: str,
    session_id: str,
    *,
    title: str = "새 세션",
    processed_files: list[str] | None = None,
) -> None:
    existing = (
        sb.table("chat_sessions")
        .select("id")
        .eq("user_id", user_id)
        .eq("id", session_id)
        .limit(1)
        .execute()
    )
    files_json = processed_files or []
    if existing.data:
        sb.table("chat_sessions").update(
            {
                "title": title,
                "processed_files": files_json,
                "updated_at": datetime.utcnow().isoformat(),
            }
        ).eq("user_id", user_id).eq("id", session_id).execute()
    else:
        sb.table("chat_sessions").insert(
            {
                "id": session_id,
                "user_id": user_id,
                "title": title,
                "processed_files": files_json,
            }
        ).execute()


def save_messages(
    sb: Client,
    user_id: str,
    session_id: str,
    messages: list[dict[str, str]],
) -> None:
    sb.table("chat_messages").delete().eq("user_id", user_id).eq(
        "session_id", session_id
    ).execute()
    if not messages:
        return
    rows = [
        {
            "user_id": user_id,
            "session_id": session_id,
            "role": m["role"],
            "content": m["content"],
            "seq": i,
        }
        for i, m in enumerate(messages)
    ]
    sb.table("chat_messages").insert(rows).execute()


def auto_save_session(
    sb: Client,
    user_id: str,
    session_id: str,
    *,
    title: str | None = None,
    processed_files: list[str] | None = None,
) -> None:
    files = processed_files if processed_files is not None else st.session_state.processed_names
    t = title or st.session_state.get("session_title") or "새 세션"
    ensure_session_row(sb, user_id, session_id, title=t, processed_files=files)
    save_messages(sb, user_id, session_id, st.session_state.chat_history)
    st.session_state.session_title = t


def insert_new_session_from_current(
    sb: Client,
    user_id: str,
    llm: ChatOpenAI,
) -> str | None:
    history = st.session_state.chat_history
    if not history:
        st.sidebar.warning("저장할 대화가 없습니다.")
        return None

    first_user = next((m["content"] for m in history if m["role"] == "user"), "")
    first_asst = next((m["content"] for m in history if m["role"] == "assistant"), "")
    title = (
        _generate_session_title(llm, first_user, first_asst)
        if first_user and first_asst
        else "새 세션"
    )

    new_id = str(uuid.uuid4())
    old_id = st.session_state.current_session_id

    sb.table("chat_sessions").insert(
        {
            "id": new_id,
            "user_id": user_id,
            "title": title,
            "processed_files": st.session_state.processed_names,
        }
    ).execute()
    save_messages(sb, user_id, new_id, history)

    if old_id and st.session_state.processed_names and _session_owned(sb, user_id, old_id):
        vec_res = (
            sb.table("vector_documents")
            .select("file_name, content, metadata, embedding")
            .eq("session_id", old_id)
            .execute()
        )
        copy_rows = [
            {
                "session_id": new_id,
                "file_name": r["file_name"],
                "content": r["content"],
                "metadata": r.get("metadata") or {},
                "embedding": r["embedding"],
            }
            for r in (vec_res.data or [])
        ]
        for i in range(0, len(copy_rows), VECTOR_BATCH):
            sb.table("vector_documents").insert(copy_rows[i : i + VECTOR_BATCH]).execute()

    st.session_state.current_session_id = new_id
    st.session_state.session_title = title
    st.session_state.sessions_cache = fetch_sessions(sb, user_id)
    return new_id


def load_session_into_state(sb: Client, user_id: str, session_id: str) -> None:
    if not _session_owned(sb, user_id, session_id):
        st.sidebar.error("세션을 찾을 수 없거나 접근 권한이 없습니다.")
        return

    sess_rows = (
        sb.table("chat_sessions")
        .select("title, processed_files")
        .eq("user_id", user_id)
        .eq("id", session_id)
        .limit(1)
        .execute()
    )
    if not sess_rows.data:
        st.sidebar.error("세션을 찾을 수 없습니다.")
        return

    row = sess_rows.data[0]
    st.session_state.current_session_id = session_id
    st.session_state.session_title = row.get("title") or "새 세션"
    pf = row.get("processed_files") or []
    if isinstance(pf, str):
        try:
            pf = json.loads(pf)
        except json.JSONDecodeError:
            pf = []
    st.session_state.processed_names = list(pf) if isinstance(pf, list) else []
    st.session_state.chat_history = fetch_messages(sb, user_id, session_id)
    st.session_state.conversation_memory = list(st.session_state.chat_history[-50:])
    st.session_state._title_generated = True


def delete_session(sb: Client, user_id: str, session_id: str) -> None:
    if not _session_owned(sb, user_id, session_id):
        return
    sb.table("chat_sessions").delete().eq("user_id", user_id).eq("id", session_id).execute()


def fetch_vector_file_names(sb: Client, user_id: str, session_id: str) -> list[str]:
    if not _session_owned(sb, user_id, session_id):
        return []
    res = (
        sb.table("vector_documents")
        .select("file_name")
        .eq("session_id", session_id)
        .execute()
    )
    names: list[str] = []
    seen: set[str] = set()
    for row in res.data or []:
        fn = (row.get("file_name") or "").strip()
        if fn and fn not in seen:
            seen.add(fn)
            names.append(fn)
    return sorted(names)


def store_vectors_for_session(
    sb: Client,
    embeddings: OpenAIEmbeddings,
    user_id: str,
    session_id: str,
    uploaded_files: list[Any],
) -> list[str]:
    if not uploaded_files:
        return []
    if not _session_owned(sb, user_id, session_id):
        ensure_session_row(sb, user_id, session_id, title=st.session_state.session_title)

    api_key = _config_value("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("PDF 임베딩에 OPENAI_API_KEY가 필요합니다.")

    sb.table("vector_documents").delete().eq("session_id", session_id).execute()

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    processed_names: list[str] = []
    all_rows: list[dict[str, Any]] = []

    for uf in uploaded_files:
        file_name = Path(uf.name).name
        processed_names.append(file_name)
        suffix = Path(uf.name).suffix.lower() or ".pdf"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uf.getvalue())
            tmp_path = tmp.name
        try:
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        if not docs:
            continue

        for d in docs:
            d.metadata["file_name"] = file_name
            d.metadata["session_id"] = session_id

        splits = splitter.split_documents(docs)
        texts = [s.page_content for s in splits]
        if not texts:
            continue

        for i in range(0, len(texts), VECTOR_BATCH):
            batch_docs = splits[i : i + VECTOR_BATCH]
            batch_texts = [d.page_content for d in batch_docs]
            batch_embeddings = embeddings.embed_documents(batch_texts)
            for doc, emb in zip(batch_docs, batch_embeddings, strict=True):
                all_rows.append(
                    {
                        "session_id": session_id,
                        "file_name": file_name,
                        "content": doc.page_content,
                        "metadata": doc.metadata,
                        "embedding": emb,
                    }
                )

    for i in range(0, len(all_rows), VECTOR_BATCH):
        sb.table("vector_documents").insert(all_rows[i : i + VECTOR_BATCH]).execute()

    return processed_names


def match_documents_rpc(
    sb: Client,
    embeddings: OpenAIEmbeddings,
    query: str,
    session_id: str,
    k: int = 10,
) -> list[Document]:
    query_emb = embeddings.embed_query(query)
    try:
        res = sb.rpc(
            "match_vector_documents",
            {
                "query_embedding": query_emb,
                "match_count": k,
                "filter_session_id": session_id,
            },
        ).execute()
        docs: list[Document] = []
        for row in res.data or []:
            docs.append(
                Document(
                    page_content=row.get("content") or "",
                    metadata={
                        "file_name": row.get("file_name"),
                        "session_id": row.get("session_id"),
                        **(row.get("metadata") or {}),
                    },
                )
            )
        return docs
    except Exception as exc:  # noqa: BLE001
        logger.warning("RPC match_vector_documents failed: %s", exc)
        return _fallback_vector_search(sb, query_emb, session_id, k)


def _fallback_vector_search(
    sb: Client,
    query_emb: list[float],
    session_id: str,
    k: int,
) -> list[Document]:
    res = (
        sb.table("vector_documents")
        .select("file_name, content, metadata, embedding")
        .eq("session_id", session_id)
        .execute()
    )
    scored: list[tuple[float, Document]] = []

    def cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b, strict=False))
        na = sum(x * x for x in a) ** 0.5
        nb = sum(x * x for x in b) ** 0.5
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    for row in res.data or []:
        emb = row.get("embedding")
        if isinstance(emb, str):
            try:
                emb = json.loads(emb)
            except json.JSONDecodeError:
                continue
        if not emb:
            continue
        sim = cosine(query_emb, emb)
        scored.append(
            (
                sim,
                Document(
                    page_content=row.get("content") or "",
                    metadata=row.get("metadata") or {"file_name": row.get("file_name")},
                ),
            )
        )
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scored[:k]]


def has_vectors(sb: Client, user_id: str, session_id: str) -> bool:
    if not _session_owned(sb, user_id, session_id):
        return False
    res = (
        sb.table("vector_documents")
        .select("id")
        .eq("session_id", session_id)
        .limit(1)
        .execute()
    )
    return bool(res.data)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def _inject_styles() -> None:
    st.markdown(
        """
<style>
h1 { color: #ff69b4 !important; font-size: 1.4rem !important; }
h2 { color: #ffd700 !important; font-size: 1.2rem !important; }
h3 { color: #1f77b4 !important; font-size: 1.1rem !important; }
div.stButton > button:first-child {
  background-color: #ff69b4;
  color: #ffffff;
}
</style>
""",
        unsafe_allow_html=True,
    )


def _render_header() -> None:
    _inject_styles()
    c1, c2, c3 = st.columns([1, 4, 1])
    with c1:
        if LOGO_PATH.is_file():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("### 📚")
    with c2:
        st.markdown(
            f"""
<h1 style="text-align:center; margin:0;">
  <span style="color:#1f77b4;">기획예산처</span>
  <span style="color:#ff8c00;">RAG 챗봇</span>
</h1>
""",
            unsafe_allow_html=True,
        )
    with c3:
        st.empty()


def _init_session() -> None:
    defaults: dict[str, Any] = {
        "logged_in": False,
        "user_id": None,
        "login_id": None,
        "chat_history": [],
        "conversation_memory": [],
        "processed_names": [],
        "current_session_id": str(uuid.uuid4()),
        "session_title": "새 세션",
        "sessions_cache": [],
        "selected_session_id": None,
        "_sb_client": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_screen() -> None:
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.processed_names = []
    st.session_state.current_session_id = str(uuid.uuid4())
    st.session_state.session_title = "새 세션"
    st.session_state._title_generated = False


def _render_auth_screen(sb: Client) -> None:
    _inject_styles()
    st.markdown(
        f"""
<h1 style="text-align:center;">
  <span style="color:#1f77b4;">{CHATBOT_TITLE}</span>
</h1>
""",
        unsafe_allow_html=True,
    )

    tab_login, tab_signup = st.tabs(["로그인", "회원가입"])

    with tab_login:
        with st.form("login_form"):
            lid = st.text_input("아이디", key="login_id_input")
            pwd = st.text_input("비밀번호", type="password", key="login_pwd_input")
            submitted = st.form_submit_button("로그인")
            if submitted:
                ok, msg, uid = login_user(sb, lid, pwd)
                if ok and uid:
                    st.session_state.logged_in = True
                    st.session_state.user_id = uid
                    st.session_state.login_id = lid.strip()
                    _reset_screen()
                    st.session_state.sessions_cache = []
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    with tab_signup:
        with st.form("signup_form"):
            lid = st.text_input("아이디 (3자 이상)", key="signup_id_input")
            pwd = st.text_input("비밀번호 (4자 이상)", type="password", key="signup_pwd_input")
            pwd2 = st.text_input("비밀번호 확인", type="password", key="signup_pwd2_input")
            submitted = st.form_submit_button("회원가입")
            if submitted:
                if pwd != pwd2:
                    st.error("비밀번호가 일치하지 않습니다.")
                else:
                    ok, msg = register_user(sb, lid, pwd)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)


def _maybe_update_title_from_first_turn(
    sb: Client,
    user_id: str,
    llm: ChatOpenAI,
) -> None:
    history = st.session_state.chat_history
    if len(history) < 2:
        return
    if st.session_state.get("_title_generated"):
        return
    users = [m for m in history if m["role"] == "user"]
    assts = [m for m in history if m["role"] == "assistant"]
    if not users or not assts:
        return
    title = _generate_session_title(llm, users[0]["content"], assts[0]["content"])
    st.session_state.session_title = title
    st.session_state._title_generated = True
    auto_save_session(sb, user_id, st.session_state.current_session_id, title=title)


def main() -> None:
    st.set_page_config(
        page_title=CHATBOT_TITLE,
        page_icon="📚",
        layout="wide",
    )
    _init_session()
    _apply_config_to_environ()

    missing = _missing_keys_message()
    if missing:
        st.error(missing)
        return

    sb = _get_supabase()
    if sb is None:
        st.error("Supabase 클라이언트를 초기화할 수 없습니다.")
        return

    st.session_state._sb_client = sb

    if not st.session_state.get("logged_in"):
        _render_auth_screen(sb)
        return

    user_id = current_user_id()
    if not user_id:
        st.session_state.logged_in = False
        st.rerun()

    llm = _get_llm()
    embeddings = _get_embeddings()
    if llm is None or embeddings is None:
        st.error("OPENAI_API_KEY가 설정되어 있지 않습니다.")
        return

    _render_header()

    if not st.session_state.sessions_cache:
        st.session_state.sessions_cache = fetch_sessions(sb, user_id)

    def _on_session_pick_change() -> None:
        pick = st.session_state.get("session_pick")
        client = st.session_state.get("_sb_client")
        uid = current_user_id()
        if pick and client and uid:
            load_session_into_state(client, uid, pick)
            st.session_state.selected_session_id = pick

    with st.sidebar:
        st.markdown(f"**로그인:** `{st.session_state.get('login_id', '')}`")
        if st.button("로그아웃"):
            logout_user()
            st.rerun()

        st.divider()
        st.markdown("**세션 관리**")
        sessions = st.session_state.sessions_cache
        options: dict[str, str] = {s["id"]: s.get("title") or "제목 없음" for s in sessions}
        id_list = list(options.keys())

        if id_list:
            cur = st.session_state.current_session_id
            default_idx = id_list.index(cur) if cur in id_list else 0
            st.selectbox(
                "저장된 세션",
                id_list,
                index=default_idx,
                format_func=lambda sid: options.get(sid, "제목 없음"),
                key="session_pick",
                on_change=_on_session_pick_change,
            )
            st.session_state.selected_session_id = st.session_state.get(
                "session_pick", id_list[default_idx]
            )
        else:
            st.caption("저장된 세션이 없습니다. 대화 후 자동 저장되거나 '세션저장'을 사용하세요.")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("세션저장"):
                new_id = insert_new_session_from_current(sb, user_id, llm)
                if new_id:
                    st.success(f"세션이 저장되었습니다: {st.session_state.session_title}")
                    st.rerun()

            if st.button("세션로드"):
                sid = st.session_state.get("selected_session_id")
                if not sid:
                    st.warning("로드할 세션을 선택하세요.")
                else:
                    load_session_into_state(sb, user_id, sid)
                    st.session_state.session_pick = sid
                    st.success("세션을 불러왔습니다.")
                    st.rerun()

        with col2:
            if st.button("세션삭제"):
                sid = (
                    st.session_state.get("selected_session_id")
                    or st.session_state.current_session_id
                )
                if sid:
                    delete_session(sb, user_id, sid)
                    st.session_state.sessions_cache = fetch_sessions(sb, user_id)
                    if sid == st.session_state.current_session_id:
                        _reset_screen()
                    st.success("세션이 삭제되었습니다.")
                    st.rerun()
                else:
                    st.warning("삭제할 세션이 없습니다.")

            if st.button("화면초기화"):
                _reset_screen()
                st.session_state._title_generated = False
                if "session_pick" in st.session_state:
                    del st.session_state["session_pick"]
                st.rerun()

        if st.button("vectordb"):
            sid = st.session_state.current_session_id
            names = fetch_vector_file_names(sb, user_id, sid)
            if names:
                st.markdown("**Vector DB 파일 목록**")
                for n in names:
                    st.text(f"- {n}")
            else:
                st.info("현재 세션에 저장된 벡터 문서가 없습니다.")

        st.divider()
        st.markdown(f"**현재 세션 ID** (일부)\n`{st.session_state.current_session_id[:8]}...`")
        st.markdown(f"**제목:** {st.session_state.session_title}")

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
                    sid = st.session_state.current_session_id
                    ensure_session_row(
                        sb, user_id, sid, title=st.session_state.session_title
                    )
                    names = store_vectors_for_session(
                        sb, embeddings, user_id, sid, list(uploads)
                    )
                    st.session_state.processed_names = names
                    auto_save_session(sb, user_id, sid)
                    st.success("PDF 처리 및 Supabase 벡터 저장이 완료되었습니다.")
                except Exception as exc:  # noqa: BLE001
                    logger.warning("PDF 처리 실패: %s", exc)
                    st.error(f"PDF 처리 중 오류: {exc}")

        if st.session_state.processed_names:
            st.markdown("**처리된 파일**")
            for name in st.session_state.processed_names:
                st.text(f"- {name}")

        vs_ok = has_vectors(sb, user_id, st.session_state.current_session_id)
        mem_count = len(st.session_state.conversation_memory)
        settings_text = (
            f"모델: {MODEL_NAME}\n"
            f"처리된 PDF 파일 수: {len(st.session_state.processed_names)}\n"
            f"벡터 DB: {'있음' if vs_ok else '없음'}\n"
            f"대화 기록(메시지) 수: {mem_count}"
        )
        st.text(settings_text)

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

    sid = st.session_state.current_session_id
    ensure_session_row(sb, user_id, sid, title=st.session_state.session_title)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""

        try:
            if not has_vectors(sb, user_id, sid):
                full_answer = (
                    "# 안내\n\n"
                    "RAG를 사용하려면 PDF를 업로드한 뒤 **파일 처리하기**를 눌러 주세요."
                )
                placeholder.markdown(remove_separators(full_answer))
            else:
                mem_txt = _format_memory_block(st.session_state.conversation_memory[:-1])
                docs = match_documents_rpc(sb, embeddings, user_input, sid, k=10)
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

                if full_answer and not full_answer.lstrip().startswith("# 오류"):
                    follow = _generate_followup_section(llm, user_input, full_answer)
                    if follow:
                        full_answer += follow
                        placeholder.markdown(remove_separators(full_answer))

        except Exception as exc:  # noqa: BLE001
            logger.warning("답변 생성 실패: %s", exc)
            full_answer = f"# 오류\n\n요청 처리 중 문제가 발생했습니다.\n\n`{exc}`"
            placeholder.markdown(remove_separators(full_answer))

    st.session_state.chat_history.append({"role": "assistant", "content": full_answer})
    st.session_state.conversation_memory.append({"role": "assistant", "content": full_answer})
    if len(st.session_state.conversation_memory) > 50:
        st.session_state.conversation_memory = st.session_state.conversation_memory[-50:]

    _maybe_update_title_from_first_turn(sb, user_id, llm)
    auto_save_session(sb, user_id, sid)
    st.session_state.sessions_cache = fetch_sessions(sb, user_id)


if __name__ == "__main__":
    main()
