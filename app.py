"""
================================================================================
🎓 Adaptive Learning Engine (ALE)
================================================================================
5가지 정보 유형 분류 기반 AI 학습 플랫폼
- 텍스트/PDF/이미지 입력 → 문장별 분류 → 맞춤형 학습 모듈 제공
- API 비용 최적화: 캐싱, 최소 JSON 응답, 불용어 제거
================================================================================
"""

import streamlit as st
import json
import re
import hashlib
import time
import os
import io
import random
from typing import List, Dict, Optional, Tuple

# ─── PDF 처리 ───
try:
    import fitz  # PyMuPDF
    HAS_PYMUPDF = True
except ImportError:
    HAS_PYMUPDF = False

# ─── 이미지 OCR 처리 ───
try:
    from PIL import Image
    import pytesseract
    HAS_OCR = True
except ImportError:
    HAS_OCR = False

# ─── Google Gemini API ───
try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

# ─── Notion API ───
try:
    import requests as req_lib
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False


# ══════════════════════════════════════════════════════════════════════════════
# 페이지 설정 & 전역 상수
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Adaptive Learning Engine",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 정보 유형 정의: 아이콘, 라벨, 색상(파스텔 배경 / 텍스트)
TYPE_CONFIG = {
    "concept": {
        "icon": "🔵", "label": "개념형 (Concept)",
        "bg": "#DBEAFE", "text": "#1E40AF", "border": "#93C5FD",
        "desc": "정의, 본질, 특징"
    },
    "procedure": {
        "icon": "🟢", "label": "절차형 (Procedure)",
        "bg": "#D1FAE5", "text": "#065F46", "border": "#6EE7B7",
        "desc": "단계, 프로세스, 매뉴얼"
    },
    "analogy": {
        "icon": "🟠", "label": "유사형 (Analogy)",
        "bg": "#FED7AA", "text": "#9A3412", "border": "#FDBA74",
        "desc": "비교/대조, 변수, 예외 규칙"
    },
    "rationale": {
        "icon": "🔴", "label": "근거형 (Rationale)",
        "bg": "#FECACA", "text": "#991B1B", "border": "#FCA5A5",
        "desc": "원인, 증거, 논리적 배경"
    },
    "reference": {
        "icon": "🟣", "label": "참고형 (Reference)",
        "bg": "#E9D5FF", "text": "#6B21A8", "border": "#C4B5FD",
        "desc": "수치, 출처, 단순 데이터"
    },
}

# 한국어 불용어 목록 (API 전송 전 전처리에서 참조용)
KOREAN_STOPWORDS = {
    "그리고", "그러나", "하지만", "또한", "즉", "따라서", "그래서",
    "한편", "또는", "혹은", "및", "등", "이", "그", "저", "것",
    "수", "중", "때", "곳", "뿐", "더", "덜", "매우", "아주",
}

# ── Notion 색상 매핑 ──
# Notion API가 지원하는 배경색 중 5가지 유형에 가장 어울리는 색상 매핑
NOTION_COLOR_MAP = {
    "concept":   "blue_background",    # 🔵 개념형
    "procedure": "green_background",   # 🟢 절차형
    "analogy":   "orange_background",  # 🟠 유사형
    "rationale": "red_background",     # 🔴 근거형
    "reference": "purple_background",  # 🟣 참고형
}

# Notion API 공통 헤더 생성
def _notion_headers(token: str) -> Dict:
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "Notion-Version": "2022-06-28",
    }


# ══════════════════════════════════════════════════════════════════════════════
# Notion API 함수들
# ══════════════════════════════════════════════════════════════════════════════

def notion_search_pages(token: str, query: str = "") -> List[Dict]:
    """Notion 워크스페이스에서 페이지를 검색합니다."""
    url = "https://api.notion.com/v1/search"
    payload = {
        "filter": {"property": "object", "value": "page"},
        "page_size": 20,
    }
    if query:
        payload["query"] = query
    try:
        resp = req_lib.post(url, headers=_notion_headers(token), json=payload)
        resp.raise_for_status()
        results = resp.json().get("results", [])
        pages = []
        for page in results:
            # 페이지 제목 추출
            title = ""
            props = page.get("properties", {})
            for prop in props.values():
                if prop.get("type") == "title":
                    title_arr = prop.get("title", [])
                    if title_arr:
                        title = title_arr[0].get("plain_text", "")
                    break
            if not title:
                # title 속성이 없는 경우 다른 방식 시도
                title = page.get("url", "제목 없음").split("/")[-1].replace("-", " ")
            pages.append({
                "id": page["id"],
                "title": title,
                "url": page.get("url", ""),
            })
        return pages
    except Exception as e:
        st.error(f"Notion 검색 오류: {e}")
        return []


def notion_get_child_pages(token: str, page_id: str) -> List[Dict]:
    """페이지의 직접 하위 페이지 목록을 가져옵니다.
    하위 페이지가 있으면 폴더처럼 탐색할 수 있게 해줍니다."""
    url = f"https://api.notion.com/v1/blocks/{page_id}/children"
    child_pages = []
    has_more = True
    start_cursor = None

    while has_more:
        params = {"page_size": 100}
        if start_cursor:
            params["start_cursor"] = start_cursor
        try:
            resp = req_lib.get(url, headers=_notion_headers(token), params=params)
            resp.raise_for_status()
            data = resp.json()
            for block in data.get("results", []):
                block_type = block.get("type", "")
                if block_type == "child_page":
                    child_pages.append({
                        "id": block["id"],
                        "title": block.get("child_page", {}).get("title", "제목 없음"),
                    })
                elif block_type == "child_database":
                    # 데이터베이스 내 페이지들도 추가
                    db_id = block["id"]
                    db_title = block.get("child_database", {}).get("title", "DB")
                    try:
                        db_url = f"https://api.notion.com/v1/databases/{db_id}/query"
                        db_resp = req_lib.post(db_url, headers=_notion_headers(token), json={"page_size": 50})
                        db_resp.raise_for_status()
                        for db_page in db_resp.json().get("results", []):
                            # DB 페이지 제목 추출
                            db_page_title = ""
                            for prop in db_page.get("properties", {}).values():
                                if prop.get("type") == "title":
                                    arr = prop.get("title", [])
                                    if arr:
                                        db_page_title = arr[0].get("plain_text", "")
                                    break
                            child_pages.append({
                                "id": db_page["id"],
                                "title": f"[{db_title}] {db_page_title}" if db_page_title else f"[{db_title}] 항목",
                            })
                    except Exception:
                        pass
            has_more = data.get("has_more", False)
            start_cursor = data.get("next_cursor")
        except Exception as e:
            st.error(f"하위 페이지 조회 오류: {e}")
            break

    return child_pages


def notion_get_blocks(token: str, page_id: str, recursive: bool = True, depth: int = 0, max_depth: int = 5) -> List[Dict]:
    """페이지의 모든 블록(내용)을 가져옵니다.
    recursive=True이면 하위 페이지/child_page 블록도 재귀적으로 탐색합니다.
    max_depth로 무한 재귀를 방지합니다."""
    if depth > max_depth:
        return []

    url = f"https://api.notion.com/v1/blocks/{page_id}/children"
    all_blocks = []
    has_more = True
    start_cursor = None

    while has_more:
        params = {"page_size": 100}
        if start_cursor:
            params["start_cursor"] = start_cursor
        try:
            resp = req_lib.get(url, headers=_notion_headers(token), params=params)
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", [])

            for block in results:
                block_type = block.get("type", "")

                # 하위 페이지 발견 → 재귀적으로 해당 페이지 내용 가져오기
                if block_type == "child_page" and recursive:
                    child_id = block.get("id", "")
                    child_title = block.get("child_page", {}).get("title", "하위 페이지")
                    if depth < max_depth:
                        # 하위 페이지 제목을 heading으로 추가
                        all_blocks.append({
                            "type": "heading_2",
                            "heading_2": {
                                "rich_text": [{"type": "text", "text": {"content": f"📄 {child_title}"}, "plain_text": f"📄 {child_title}"}]
                            }
                        })
                        # 하위 페이지 블록 재귀 탐색
                        child_blocks = notion_get_blocks(token, child_id, recursive=True, depth=depth+1, max_depth=max_depth)
                        all_blocks.extend(child_blocks)

                # 하위 데이터베이스 발견 → 각 항목을 재귀 탐색
                elif block_type == "child_database" and recursive:
                    db_id = block.get("id", "")
                    db_title = block.get("child_database", {}).get("title", "데이터베이스")
                    all_blocks.append({
                        "type": "heading_2",
                        "heading_2": {
                            "rich_text": [{"type": "text", "text": {"content": f"📊 {db_title}"}, "plain_text": f"📊 {db_title}"}]
                        }
                    })
                    # 데이터베이스 내 페이지들 조회
                    try:
                        db_url = f"https://api.notion.com/v1/databases/{db_id}/query"
                        db_resp = req_lib.post(db_url, headers=_notion_headers(token), json={"page_size": 50})
                        db_resp.raise_for_status()
                        db_pages = db_resp.json().get("results", [])
                        for db_page in db_pages:
                            db_page_id = db_page.get("id", "")
                            child_blocks = notion_get_blocks(token, db_page_id, recursive=True, depth=depth+1, max_depth=max_depth)
                            all_blocks.extend(child_blocks)
                    except Exception:
                        pass

                else:
                    all_blocks.append(block)
                    # 블록 자체에 children이 있으면 (토글, 리스트 등)
                    if block.get("has_children", False) and block_type not in ["child_page", "child_database"]:
                        child_blocks = notion_get_blocks(token, block["id"], recursive=True, depth=depth+1, max_depth=max_depth)
                        all_blocks.extend(child_blocks)

            has_more = data.get("has_more", False)
            start_cursor = data.get("next_cursor")
        except Exception as e:
            st.error(f"블록 조회 오류: {e}")
            break

    return all_blocks


def _extract_plain_text_from_rich_text(rich_text_arr: List[Dict]) -> str:
    """Notion rich_text 배열에서 순수 텍스트를 추출합니다."""
    return "".join(item.get("plain_text", "") for item in rich_text_arr)


def _classify_and_color_rich_text(
    rich_text_arr: List[Dict],
    classified_map: Dict[str, str]
) -> List[Dict]:
    """rich_text 배열의 각 텍스트 조각에 분류 결과에 따른 Notion 색상을 적용합니다.
    
    전략: 각 rich_text 항목의 텍스트를 문장 단위로 매칭하여 색상 부여.
    원본의 bold, italic 등 서식은 그대로 유지합니다.
    """
    new_rich_text = []
    for item in rich_text_arr:
        text_content = item.get("plain_text", "")
        if not text_content.strip():
            new_rich_text.append(item)
            continue

        # 이 텍스트 조각이 어떤 유형에 해당하는지 찾기
        matched_type = None
        for sentence, stype in classified_map.items():
            if sentence in text_content or text_content.strip() in sentence:
                matched_type = stype
                break

        # 매칭 안 되면 텍스트 전체를 하나의 유형으로 근사 매칭
        if not matched_type:
            # 가장 많이 겹치는 문장 찾기
            best_overlap = 0
            for sentence, stype in classified_map.items():
                overlap = len(set(text_content.split()) & set(sentence.split()))
                if overlap > best_overlap:
                    best_overlap = overlap
                    matched_type = stype

        # Notion 색상 적용 (원본 annotations 유지)
        original_annotations = item.get("annotations", {})
        new_annotations = dict(original_annotations)
        if matched_type and matched_type in NOTION_COLOR_MAP:
            new_annotations["color"] = NOTION_COLOR_MAP[matched_type]
        else:
            new_annotations["color"] = "default"

        new_item = {
            "type": "text",
            "text": {"content": text_content},
            "annotations": new_annotations,
        }
        # 링크 유지
        if item.get("text", {}).get("link"):
            new_item["text"]["link"] = item["text"]["link"]

        new_rich_text.append(new_item)

    return new_rich_text


def _rebuild_block_with_color(
    block: Dict,
    classified_map: Dict[str, str]
) -> Optional[Dict]:
    """원본 블록을 읽어서 유형별 색상이 적용된 새 블록을 생성합니다.
    문서 구조(heading, paragraph, list 등)는 그대로 유지합니다."""

    block_type = block.get("type", "")

    # 텍스트가 있는 블록 유형들
    text_block_types = [
        "paragraph", "heading_1", "heading_2", "heading_3",
        "bulleted_list_item", "numbered_list_item",
        "to_do", "toggle", "quote", "callout",
    ]

    if block_type not in text_block_types:
        # 이미지, 파일, 구분선 등 → 텍스트 없으므로 그대로 복사
        # (divider, image 등은 그대로 재생성)
        if block_type == "divider":
            return {"object": "block", "type": "divider", "divider": {}}
        if block_type == "image":
            image_data = block.get("image", {})
            if image_data.get("type") == "external":
                return {
                    "object": "block", "type": "image",
                    "image": {"type": "external", "external": {"url": image_data.get("external", {}).get("url", "")}}
                }
            return None  # 파일 타입 이미지는 복사 불가
        return None  # 지원하지 않는 블록은 스킵

    block_data = block.get(block_type, {})
    rich_text = block_data.get("rich_text", [])

    if not rich_text:
        # 빈 블록 → 빈 상태로 유지
        new_block = {
            "object": "block",
            "type": block_type,
            block_type: {"rich_text": []},
        }
    else:
        # 색상 적용
        colored_text = _classify_and_color_rich_text(rich_text, classified_map)
        new_block = {
            "object": "block",
            "type": block_type,
            block_type: {"rich_text": colored_text},
        }

    # to_do의 checked 상태 유지
    if block_type == "to_do":
        new_block[block_type]["checked"] = block_data.get("checked", False)

    return new_block


def notion_get_page_title(token: str, page_id: str) -> str:
    """페이지 제목을 가져옵니다."""
    url = f"https://api.notion.com/v1/pages/{page_id}"
    try:
        resp = req_lib.get(url, headers=_notion_headers(token))
        resp.raise_for_status()
        page = resp.json()
        props = page.get("properties", {})
        for prop in props.values():
            if prop.get("type") == "title":
                title_arr = prop.get("title", [])
                if title_arr:
                    return title_arr[0].get("plain_text", "제목 없음")
        return "제목 없음"
    except:
        return "제목 없음"


def notion_create_colored_page(
    token: str,
    parent_page_id: str,
    original_title: str,
    colored_blocks: List[Dict]
) -> Optional[str]:
    """색상이 적용된 새 페이지를 생성합니다.
    원본 페이지와 같은 부모 아래에 생성됩니다."""

    # 먼저 원본 페이지의 부모 정보를 가져옴
    url = f"https://api.notion.com/v1/pages/{parent_page_id}"
    try:
        resp = req_lib.get(url, headers=_notion_headers(token))
        resp.raise_for_status()
        page_data = resp.json()
        parent = page_data.get("parent", {})
    except Exception as e:
        st.error(f"부모 페이지 조회 오류: {e}")
        return None

    # 새 페이지 생성
    create_url = "https://api.notion.com/v1/pages"
    new_title = f"📊 [분류] {original_title}"

    payload = {
        "parent": parent,
        "properties": {
            "title": {
                "title": [{"text": {"content": new_title}}]
            }
        },
    }

    # Notion API는 한 번에 최대 100개 블록만 추가 가능
    # 먼저 페이지를 생성하고, 이후 블록을 나눠서 추가
    try:
        resp = req_lib.post(create_url, headers=_notion_headers(token), json=payload)
        resp.raise_for_status()
        new_page = resp.json()
        new_page_id = new_page["id"]
        new_page_url = new_page.get("url", "")
    except Exception as e:
        st.error(f"페이지 생성 오류: {e}")
        return None

    # 범례 블록 추가 (어떤 색이 어떤 유형인지 안내)
    legend_block = {
        "object": "block",
        "type": "callout",
        "callout": {
            "icon": {"type": "emoji", "emoji": "🎨"},
            "rich_text": [{
                "type": "text",
                "text": {"content": "색상 범례: "},
                "annotations": {"bold": True, "color": "default"},
            }, {
                "type": "text",
                "text": {"content": "🔵개념 "},
                "annotations": {"color": "blue_background"},
            }, {
                "type": "text",
                "text": {"content": "🟢절차 "},
                "annotations": {"color": "green_background"},
            }, {
                "type": "text",
                "text": {"content": "🟠유사 "},
                "annotations": {"color": "orange_background"},
            }, {
                "type": "text",
                "text": {"content": "🔴근거 "},
                "annotations": {"color": "red_background"},
            }, {
                "type": "text",
                "text": {"content": "🟣참고"},
                "annotations": {"color": "purple_background"},
            }],
        }
    }

    divider_block = {"object": "block", "type": "divider", "divider": {}}

    all_blocks = [legend_block, divider_block] + colored_blocks

    # 100개씩 나눠서 추가
    append_url = f"https://api.notion.com/v1/blocks/{new_page_id}/children"
    for i in range(0, len(all_blocks), 100):
        chunk = all_blocks[i:i+100]
        try:
            resp = req_lib.patch(
                append_url,
                headers=_notion_headers(token),
                json={"children": chunk}
            )
            resp.raise_for_status()
        except Exception as e:
            st.error(f"블록 추가 오류 (batch {i//100+1}): {e}")

    return new_page_url


def process_notion_page(
    notion_token: str,
    gemini_key: str,
    page_id: str,
    gemini_model: str = "gemini-2.5-flash"
) -> Optional[str]:
    """Notion 페이지를 읽고 → Gemini로 분류 → 색상 적용 → 새 페이지 생성
    전체 파이프라인을 실행합니다."""

    # 1단계: 원본 페이지 블록 가져오기 (선택한 페이지만, 하위 페이지 제외)
    with st.spinner("📖 Notion 페이지 읽는 중..."):
        blocks = notion_get_blocks(notion_token, page_id, recursive=False)
        title = notion_get_page_title(notion_token, page_id)
        if not blocks:
            st.error("페이지에서 블록을 가져올 수 없습니다.")
            return None

    # 2단계: 블록에서 텍스트 추출
    all_sentences = []
    text_block_types = [
        "paragraph", "heading_1", "heading_2", "heading_3",
        "bulleted_list_item", "numbered_list_item",
        "to_do", "toggle", "quote", "callout",
    ]
    for block in blocks:
        btype = block.get("type", "")
        if btype in text_block_types:
            rich_text = block.get(btype, {}).get("rich_text", [])
            text = _extract_plain_text_from_rich_text(rich_text)
            if text.strip():
                # 문장 분리
                sents = split_sentences(text)
                all_sentences.extend(sents)

    if not all_sentences:
        st.error("분류할 텍스트가 없습니다.")
        return None

    st.info(f"📝 총 {len(all_sentences)}개 문장 추출 완료")

    # 3단계: Gemini로 분류
    with st.spinner("🤖 Gemini로 문장 분류 중..."):
        processed = preprocess_text(" ".join(all_sentences))
        text_hash = compute_text_hash(processed)
        sentences_json = json.dumps(all_sentences, ensure_ascii=False)

        if gemini_key:
            classified = cached_classify(text_hash, sentences_json, gemini_key, gemini_model)
        else:
            classified = cached_classify_demo(text_hash, sentences_json)

    if not classified:
        st.error("분류에 실패했습니다.")
        return None

    # 분류 결과를 {문장: 유형} 맵으로 변환
    classified_map = {item["sentence"]: item["type"] for item in classified}

    st.info(f"✅ 분류 완료: " + ", ".join(
        f'{TYPE_CONFIG[t]["icon"]}{sum(1 for c in classified if c["type"]==t)}'
        for t in TYPE_CONFIG
    ))

    # 4단계: 블록별 색상 적용
    with st.spinner("🎨 색상 적용 중..."):
        colored_blocks = []
        for block in blocks:
            new_block = _rebuild_block_with_color(block, classified_map)
            if new_block:
                colored_blocks.append(new_block)

    # 5단계: 새 Notion 페이지 생성
    with st.spinner("📄 새 Notion 페이지 생성 중..."):
        new_url = notion_create_colored_page(
            notion_token, page_id, title, colored_blocks
        )

    return new_url


# ══════════════════════════════════════════════════════════════════════════════
# CSS 스타일 주입
# ══════════════════════════════════════════════════════════════════════════════
def inject_custom_css():
    """전체 앱에 적용되는 커스텀 CSS를 주입합니다."""
    st.markdown("""
    <style>
    /* ─── 전역 폰트 ─── */
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Noto Sans KR', sans-serif;
    }
    code, pre, .stCode {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* ─── 사이드바 ─── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #F8FAFC !important;
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown li {
        color: #CBD5E1 !important;
    }
    section[data-testid="stSidebar"] label {
        color: #E2E8F0 !important;
    }

    /* ─── 메인 헤더 ─── */
    .main-header {
        background: linear-gradient(135deg, #1E293B 0%, #334155 100%);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
        border: 1px solid #475569;
    }
    .main-header h1 {
        color: #F8FAFC;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .main-header p {
        color: #94A3B8;
        font-size: 1rem;
        margin: 0.5rem 0 0 0;
    }

    /* ─── 하이라이트 문장 카드 ─── */
    .sentence-card {
        padding: 0.85rem 1.1rem;
        border-radius: 10px;
        margin-bottom: 0.5rem;
        border-left: 4px solid;
        font-size: 0.95rem;
        line-height: 1.65;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .sentence-card:hover {
        transform: translateX(4px);
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
    }
    .type-badge {
        display: inline-block;
        font-size: 0.7rem;
        font-weight: 600;
        padding: 2px 8px;
        border-radius: 6px;
        margin-right: 8px;
        letter-spacing: 0.02em;
    }

    /* ─── 통계 카드 ─── */
    .stat-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 0.75rem;
        text-align: center;
    }
    .stat-card .stat-num {
        font-size: 1.8rem;
        font-weight: 700;
        line-height: 1;
    }
    .stat-card .stat-label {
        font-size: 0.75rem;
        color: #94A3B8;
        margin-top: 4px;
    }

    /* ─── 퀴즈 / 학습 모듈 박스 ─── */
    .module-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .module-box h3 {
        margin-top: 0;
        color: #1E293B;
    }

    /* ─── 비교 테이블 ─── */
    .comparison-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid #E2E8F0;
    }
    .comparison-table th {
        background: #1E293B;
        color: #F8FAFC;
        padding: 0.75rem 1rem;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .comparison-table td {
        padding: 0.65rem 1rem;
        border-bottom: 1px solid #F1F5F9;
        font-size: 0.9rem;
        color: #334155;
    }
    .comparison-table tr:last-child td { border-bottom: none; }
    .comparison-table tr:nth-child(even) td { background: #F8FAFC; }

    /* ─── 채팅 버블 ─── */
    .chat-user {
        background: #1E293B;
        color: #F8FAFC;
        padding: 0.8rem 1.2rem;
        border-radius: 14px 14px 4px 14px;
        margin: 0.5rem 0;
        max-width: 85%;
        margin-left: auto;
        font-size: 0.9rem;
    }
    .chat-ai {
        background: #F1F5F9;
        color: #1E293B;
        padding: 0.8rem 1.2rem;
        border-radius: 14px 14px 14px 4px;
        margin: 0.5rem 0;
        max-width: 85%;
        font-size: 0.9rem;
    }

    /* ─── 빈칸 퀴즈 ─── */
    .blank-word {
        display: inline-block;
        border-bottom: 2px dashed #6366F1;
        min-width: 80px;
        text-align: center;
        padding: 2px 4px;
        margin: 0 2px;
        color: #6366F1;
        font-weight: 600;
    }

    /* ─── 버튼 스타일 통일 ─── */
    .stButton > button {
        border-radius: 10px;
        font-weight: 500;
        transition: all 0.2s ease;
    }

    /* ─── 탭 스타일 ─── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        font-weight: 500;
    }
    </style>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# 유틸리티 함수
# ══════════════════════════════════════════════════════════════════════════════

def compute_text_hash(text: str) -> str:
    """텍스트의 SHA-256 해시를 계산하여 캐시 키로 사용합니다.
    동일 텍스트 재분석 시 API 호출을 방지하는 핵심 비용 절감 로직."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_sentences(text: str) -> List[str]:
    """텍스트를 문장 단위로 분리합니다.
    한국어와 영어 모두 지원하며, 빈 문장은 필터링합니다."""
    # 한국어: 마침표/물음표/느낌표 + 공백 또는 줄바꿈 기준 분리
    # 영어: 동일 패턴
    sentences = re.split(r'(?<=[.!?。])\s+|\n+', text)
    # 빈 문장, 공백만 있는 문장 제거 (불필요한 토큰 절약)
    return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 5]


def preprocess_text(text: str) -> str:
    """API 전송 전 텍스트 전처리 - 비용 절감 핵심 로직.
    1) 연속 공백/줄바꿈 제거 → 토큰 절약
    2) 매우 짧은 불완전 문장 필터링
    """
    # 연속 공백 → 단일 공백
    text = re.sub(r'\s+', ' ', text)
    # 앞뒤 공백 제거
    text = text.strip()
    return text


def extract_text_from_pdf(uploaded_file) -> str:
    """PyMuPDF로 PDF 파일에서 텍스트를 추출합니다."""
    if not HAS_PYMUPDF:
        return "[오류] PyMuPDF가 설치되지 않았습니다. `pip install PyMuPDF`를 실행하세요."
    pdf_bytes = uploaded_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    full_text = []
    for page in doc:
        full_text.append(page.get_text())
    doc.close()
    return "\n".join(full_text)


def extract_text_from_image(uploaded_file) -> str:
    """Pillow + pytesseract로 이미지에서 OCR 텍스트를 추출합니다."""
    if not HAS_OCR:
        return "[오류] Pillow/pytesseract가 설치되지 않았습니다."
    image = Image.open(uploaded_file)
    # 한국어+영어 OCR
    text = pytesseract.image_to_string(image, lang="kor+eng")
    return text


# ══════════════════════════════════════════════════════════════════════════════
# AI 분류 엔진 (Anthropic Claude API)
# ══════════════════════════════════════════════════════════════════════════════

# ──────────────────────────────────────────────────────────────────────────────
# 비용 최적화 전략 #1: 최소 JSON 응답 형식 강제
# 시스템 프롬프트에서 응답을 `[{"s":"문장","t":"유형"}]` 형태로 제한하여
# 불필요한 설명/마크다운 등을 제거, 출력 토큰을 최소화합니다.
# ──────────────────────────────────────────────────────────────────────────────
CLASSIFICATION_SYSTEM_PROMPT = """You are a text classifier. Classify each sentence into exactly one type.
Types: concept, procedure, analogy, rationale, reference

Rules:
- concept: definitions, essence, characteristics, "what is X"
- procedure: steps, processes, instructions, sequential actions
- analogy: comparisons, contrasts, similarities, exceptions, "like X"
- rationale: causes, evidence, reasoning, "because", "therefore"
- reference: numbers, statistics, citations, dates, raw data

RESPOND ONLY with a JSON array. No markdown, no explanation.
Format: [{"s":"sentence text","t":"type"}]
Use the SHORTEST type keyword only."""


def classify_with_api(sentences: List[str], api_key: str, model: str = "gemini-2.5-flash") -> List[Dict]:
    """Google Gemini API를 호출하여 문장을 분류합니다.

    비용 최적화 포인트:
    1. 시스템 프롬프트로 JSON-only 응답 강제 → 출력 토큰 최소화
    2. 입력 텍스트 전처리로 불필요한 토큰 제거
    3. 결과를 해시 기반으로 캐싱 (호출 측에서 처리)
    """
    if not HAS_GEMINI:
        st.error("google-generativeai 패키지가 설치되지 않았습니다. `pip install google-generativeai`를 실행하세요.")
        return []

    genai.configure(api_key=api_key)
    gemini_model = genai.GenerativeModel(
        model_name=model,
        system_instruction=CLASSIFICATION_SYSTEM_PROMPT,
    )

    # ── 비용 절감: 문장을 번호로 전송하여 원문 반복 방지 ──
    numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(sentences))
    user_prompt = f"""Classify these sentences. Use the index number for "s" field to save tokens.
Format: [{{"s":0,"t":"concept"}}, ...]

Sentences:
{numbered}"""

    try:
        response = gemini_model.generate_content(user_prompt)
        raw = response.text.strip()
        # JSON 파싱 (마크다운 코드블록 제거)
        raw = re.sub(r'```json\s*', '', raw)
        raw = re.sub(r'```\s*', '', raw)
        results = json.loads(raw)

        # 인덱스 기반 → 원문 복원
        classified = []
        for item in results:
            idx = item.get("s", 0)
            if isinstance(idx, int) and 0 <= idx < len(sentences):
                sentence_text = sentences[idx]
            else:
                sentence_text = str(idx)
            type_key = item.get("t", "reference").lower().strip()
            # 유형 검증
            if type_key not in TYPE_CONFIG:
                type_key = "reference"
            classified.append({"sentence": sentence_text, "type": type_key})
        return classified

    except json.JSONDecodeError as e:
        st.error(f"API 응답 파싱 실패: {e}\n원문: {raw[:300]}")
        return []
    except Exception as e:
        st.error(f"API 호출 오류: {e}")
        return []


def classify_with_demo(sentences: List[str]) -> List[Dict]:
    """데모 모드: API 없이 규칙 기반으로 간이 분류합니다.
    키워드 매칭으로 대략적인 분류를 수행합니다."""
    keyword_map = {
        "concept": ["정의", "의미", "개념", "특징", "본질", "~이란", "~는", "is defined", "means", "refers to", "characteristic"],
        "procedure": ["단계", "먼저", "다음", "절차", "순서", "과정", "방법", "step", "first", "then", "next", "process", "how to"],
        "analogy": ["비교", "반면", "달리", "유사", "차이", "비슷", "같이", "반대로", "unlike", "similar", "whereas", "compared", "contrast"],
        "rationale": ["때문", "원인", "이유", "따라서", "그러므로", "근거", "증거", "왜냐", "because", "therefore", "reason", "cause", "evidence"],
        "reference": ["년", "월", "일", "%", "통계", "수치", "출처", "조사", "기준", "data", "source", "statistics", "according"],
    }
    results = []
    for s in sentences:
        matched_type = "reference"  # 기본값
        max_score = 0
        for type_key, keywords in keyword_map.items():
            score = sum(1 for kw in keywords if kw in s.lower())
            if score > max_score:
                max_score = score
                matched_type = type_key
        results.append({"sentence": s, "type": matched_type})
    return results


# ──────────────────────────────────────────────────────────────────────────────
# 비용 최적화 전략 #2: 해시 기반 캐싱
# @st.cache_data를 사용하여 동일한 텍스트 재분석 시 API 미호출
# 해시값을 키로 사용하므로 긴 텍스트도 효율적으로 비교 가능
# ──────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False, ttl=3600)
def cached_classify(text_hash: str, sentences_json: str, api_key: str, model: str) -> List[Dict]:
    """캐시된 분류 결과를 반환합니다.
    text_hash가 같으면 API를 재호출하지 않습니다."""
    sentences = json.loads(sentences_json)
    return classify_with_api(sentences, api_key, model)


@st.cache_data(show_spinner=False)
def cached_classify_demo(text_hash: str, sentences_json: str) -> List[Dict]:
    """데모 모드 캐시."""
    sentences = json.loads(sentences_json)
    return classify_with_demo(sentences)


# ══════════════════════════════════════════════════════════════════════════════
# 학습 모듈 생성 엔진
# ══════════════════════════════════════════════════════════════════════════════

def generate_feynman_prompt(concept_sentences: List[str]) -> str:
    """페이만 학습법 챗봇용 시스템 프롬프트를 생성합니다.
    AI가 '학생' 역할을 하며, 사용자가 '선생님'이 되어 설명합니다."""
    concepts = "\n".join(f"- {s}" for s in concept_sentences[:10])
    return f"""You are a curious student using the Feynman Technique to learn.
The user is the teacher. They must explain these concepts to you simply.

Key concepts to discuss:
{concepts}

Your role:
1. Ask the teacher to explain a concept in simple terms
2. If their explanation is unclear, ask follow-up questions
3. Point out gaps in their explanation gently
4. Praise good explanations and ask about the next concept
5. Respond in the SAME language as the user (Korean if Korean, English if English)
Keep responses under 100 words to save tokens."""


def generate_procedure_quiz(procedure_sentences: List[str]) -> Dict:
    """절차형 문장을 무작위로 섞어 순서 맞추기 퀴즈를 생성합니다."""
    if len(procedure_sentences) < 2:
        return {"steps": procedure_sentences, "shuffled": procedure_sentences, "answer": [0]}
    # 원래 순서 기억
    original_order = list(range(len(procedure_sentences)))
    # 무작위 셔플
    shuffled_indices = list(range(len(procedure_sentences)))
    random.shuffle(shuffled_indices)
    shuffled = [procedure_sentences[i] for i in shuffled_indices]
    # 정답: shuffled[i]가 원래 몇 번째인지
    answer = shuffled_indices
    return {
        "steps": procedure_sentences,
        "shuffled": shuffled,
        "shuffled_indices": shuffled_indices,
        "answer": answer
    }


def generate_comparison_table(analogy_sentences: List[str]) -> str:
    """유사형 문장에서 비교 테이블 HTML을 생성합니다."""
    if not analogy_sentences:
        return "<p>비교할 유사형 정보가 없습니다.</p>"

    rows = ""
    for i, s in enumerate(analogy_sentences):
        # 간단한 비교 구조 추출 시도
        parts = re.split(r'반면|달리|비해|반대로|한편|whereas|unlike|while|but|however', s, maxsplit=1)
        if len(parts) == 2:
            a_text = parts[0].strip().rstrip(",").rstrip("은").rstrip("는")
            b_text = parts[1].strip()
        else:
            a_text = s
            b_text = "—"
        rows += f"""<tr>
            <td style="font-weight:500;">{i+1}</td>
            <td>{a_text}</td>
            <td>{b_text}</td>
        </tr>"""

    return f"""<table class="comparison-table">
        <thead><tr>
            <th style="width:40px;">#</th>
            <th>항목 A</th>
            <th>항목 B / 대조</th>
        </tr></thead>
        <tbody>{rows}</tbody>
    </table>"""


def generate_fill_blank_quiz(sentences: List[str], num_questions: int = 5) -> List[Dict]:
    """핵심 키워드 빈칸 채우기 퀴즈를 생성합니다.
    명사/핵심어를 추출하여 빈칸으로 변환합니다."""
    quizzes = []
    selected = random.sample(sentences, min(num_questions, len(sentences)))

    for s in selected:
        # 핵심 키워드 추출: 2글자 이상의 단어 중 불용어가 아닌 것
        words = re.findall(r'[가-힣a-zA-Z]{2,}', s)
        content_words = [w for w in words if w.lower() not in KOREAN_STOPWORDS and len(w) >= 2]

        if not content_words:
            continue

        # 랜덤으로 1~2개 단어를 빈칸 처리
        num_blanks = min(random.randint(1, 2), len(content_words))
        blank_words = random.sample(content_words, num_blanks)

        blanked_sentence = s
        for bw in blank_words:
            blanked_sentence = blanked_sentence.replace(
                bw, f'<span class="blank-word">{"_" * len(bw)}</span>', 1
            )

        quizzes.append({
            "original": s,
            "blanked": blanked_sentence,
            "answers": blank_words,
        })

    return quizzes


# ══════════════════════════════════════════════════════════════════════════════
# AI 챗봇 (페이만 학습법)
# ══════════════════════════════════════════════════════════════════════════════

def feynman_chat(user_message: str, chat_history: List[Dict], system_prompt: str, api_key: str) -> str:
    """페이만 학습법 챗봇 응답을 생성합니다.
    비용 최적화: 최근 10턴만 전송하여 토큰 절약."""
    if not HAS_GEMINI or not api_key:
        # 데모 모드 응답
        demo_responses = [
            "흥미로운 설명이네요! 그런데 좀 더 쉽게 설명해줄 수 있나요? 5살 아이도 이해할 수 있게요.",
            "아하, 조금 이해가 되기 시작했어요! 그러면 이것의 실제 예시는 뭐가 있을까요?",
            "잠깐, 그 부분이 좀 헷갈려요. 왜 그런 건가요? 다시 설명해 주세요.",
            "와, 정말 잘 설명해주셨어요! 다음 개념도 설명해 주실 수 있나요?",
            "그렇군요! 그러면 이것과 관련된 다른 개념은 뭐가 있나요?",
        ]
        return random.choice(demo_responses)

    genai.configure(api_key=api_key)
    gemini_model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        system_instruction=system_prompt,
    )

    # Gemini 대화 형식으로 변환 (최근 10턴만 - 비용 절감)
    gemini_history = []
    for msg in chat_history[-10:]:
        role = "user" if msg["role"] == "user" else "model"
        gemini_history.append({"role": role, "parts": [msg["content"]]})

    try:
        chat = gemini_model.start_chat(history=gemini_history)
        response = chat.send_message(user_message)
        return response.text
    except Exception as e:
        return f"[오류] {e}"


# ══════════════════════════════════════════════════════════════════════════════
# 사이드바 UI
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar():
    """사이드바: 파일 업로드, API 설정, 통계 대시보드를 렌더링합니다."""
    with st.sidebar:
        st.markdown("## 🎓 ALE")
        st.markdown("**Adaptive Learning Engine**")
        st.markdown("---")

        # ─── API 설정 ───
        st.markdown("### ⚙️ 설정")
        use_api = st.toggle("Gemini API 사용", value=False, help="OFF: 데모 모드 (규칙 기반 분류)")
        api_key = ""
        model = "gemini-2.5-flash"
        if use_api:
            api_key = st.text_input("API Key", type="password", placeholder="AIza...")
            model = st.selectbox("모델", [
                "gemini-2.5-flash",
                "gemini-2.5-pro",
                "gemini-3-flash-preview",
            ], help="Flash = 빠르고 저렴, Pro = 더 정확")

        st.markdown("---")

        # ─── Notion 연동 설정 ───
        st.markdown("### 📓 Notion 연동")
        use_notion = st.toggle("Notion 연동 사용", value=False)
        notion_token = ""
        if use_notion:
            notion_token = st.text_input(
                "Notion Integration Token",
                type="password",
                placeholder="ntn_...",
                help="Notion에서 Integration을 만들고 토큰을 복사하세요"
            )
            if notion_token:
                st.success("✅ 토큰 입력 완료")

        st.markdown("---")

        # ─── 입력 방법 ───
        st.markdown("### 📥 텍스트 입력")
        input_options = ["직접 입력", "파일 업로드 (PDF)", "파일 업로드 (이미지)"]
        if use_notion and notion_token:
            input_options.append("📓 Notion 페이지")
        input_method = st.radio(
            "입력 방법 선택",
            input_options,
            label_visibility="collapsed"
        )

        text_input = ""
        notion_page_id = ""

        if input_method == "직접 입력":
            text_input = st.text_area(
                "분석할 텍스트",
                height=200,
                placeholder="여기에 학습할 텍스트를 붙여넣으세요...",
            )
        elif input_method == "파일 업로드 (PDF)":
            uploaded = st.file_uploader("PDF 파일", type=["pdf"])
            if uploaded:
                with st.spinner("PDF 텍스트 추출 중..."):
                    text_input = extract_text_from_pdf(uploaded)
                st.success(f"✅ {len(text_input)}자 추출 완료")
        elif input_method == "파일 업로드 (이미지)":
            uploaded = st.file_uploader("이미지 파일", type=["png", "jpg", "jpeg", "bmp", "tiff"])
            if uploaded:
                with st.spinner("OCR 텍스트 추출 중..."):
                    text_input = extract_text_from_image(uploaded)
                st.success(f"✅ {len(text_input)}자 추출 완료")
        elif input_method == "📓 Notion 페이지":
            # Notion 페이지 검색
            search_query = st.text_input("페이지 검색", placeholder="페이지 제목으로 검색...")
            if st.button("🔍 검색", key="notion_search"):
                pages = notion_search_pages(notion_token, search_query)
                st.session_state.notion_pages = pages
                # 탐색 경로 초기화
                st.session_state.notion_nav_path = []
                st.session_state.notion_children = None

            if "notion_pages" in st.session_state and st.session_state.notion_pages:
                page_options = {
                    f"{p['title']}": p["id"]
                    for p in st.session_state.notion_pages
                }
                selected_title = st.selectbox("페이지 선택", list(page_options.keys()))
                if selected_title:
                    selected_id = page_options[selected_title]

                    # 하위 페이지 탐색 버튼
                    if st.button("📂 하위 페이지 보기", key="notion_browse"):
                        children = notion_get_child_pages(notion_token, selected_id)
                        st.session_state.notion_children = children
                        st.session_state.notion_nav_path = [{"title": selected_title, "id": selected_id}]

            # ─── 하위 페이지 탐색 UI ───
            if "notion_nav_path" in st.session_state and st.session_state.notion_nav_path:
                # 현재 경로 표시
                path_str = " → ".join(p["title"] for p in st.session_state.notion_nav_path)
                st.markdown(f"**📁 {path_str}**")

            if "notion_children" in st.session_state and st.session_state.notion_children:
                children = st.session_state.notion_children

                if children:
                    child_options = {f"{c['title']}": c["id"] for c in children}
                    selected_child = st.selectbox(
                        "하위 페이지 선택",
                        list(child_options.keys()),
                        key="notion_child_select"
                    )

                    col_a, col_b = st.columns(2)
                    with col_a:
                        # 더 깊이 탐색
                        if st.button("📂 더 들어가기", key="notion_deeper"):
                            child_id = child_options[selected_child]
                            deeper_children = notion_get_child_pages(notion_token, child_id)
                            st.session_state.notion_nav_path.append({"title": selected_child, "id": child_id})
                            st.session_state.notion_children = deeper_children
                            st.rerun()
                    with col_b:
                        # 뒤로 가기
                        if len(st.session_state.notion_nav_path) > 1:
                            if st.button("⬅️ 뒤로", key="notion_back"):
                                st.session_state.notion_nav_path.pop()
                                parent_id = st.session_state.notion_nav_path[-1]["id"]
                                st.session_state.notion_children = notion_get_child_pages(notion_token, parent_id)
                                st.rerun()

                    # 선택한 하위 페이지를 분석 대상으로 설정
                    if selected_child:
                        notion_page_id = child_options[selected_child]
                        st.caption(f"✅ 선택: **{selected_child}**")
                else:
                    st.info("하위 페이지가 없습니다. 이 페이지에 직접 내용이 있습니다.")
                    # 현재 경로의 마지막 페이지를 분석 대상으로
                    if st.session_state.notion_nav_path:
                        notion_page_id = st.session_state.notion_nav_path[-1]["id"]
                        st.caption(f"✅ 현재 페이지를 분석합니다")

            # 검색 결과에서 바로 분석 (하위 탐색 안 한 경우)
            elif "notion_pages" in st.session_state and st.session_state.notion_pages and not st.session_state.get("notion_children"):
                if selected_title:
                    notion_page_id = page_options[selected_title]

        # 버튼 분기: Notion 모드일 때는 별도 버튼
        if input_method == "📓 Notion 페이지":
            analyze_btn = st.button(
                "🎨 Notion 페이지 분류 & 새 페이지 생성",
                use_container_width=True, type="primary"
            )
        else:
            analyze_btn = st.button("🔍 분석 시작", use_container_width=True, type="primary")

        st.markdown("---")

        # ─── 통계 대시보드 ───
        st.markdown("### 📊 유형별 통계")
        if "classified" in st.session_state and st.session_state.classified:
            data = st.session_state.classified
            type_counts = {}
            for item in data:
                t = item["type"]
                type_counts[t] = type_counts.get(t, 0) + 1

            total = len(data)
            for type_key, config in TYPE_CONFIG.items():
                count = type_counts.get(type_key, 0)
                pct = (count / total * 100) if total > 0 else 0
                st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-num" style="color:{config['border']};">{count}</div>
                    <div class="stat-label">{config['icon']} {config['label']} ({pct:.0f}%)</div>
                </div>
                """, unsafe_allow_html=True)

            # 비용 절감 지표
            st.markdown("---")
            st.markdown("### 💰 API 비용 추적")
            if "api_calls" not in st.session_state:
                st.session_state.api_calls = 0
            if "cache_hits" not in st.session_state:
                st.session_state.cache_hits = 0
            saved = st.session_state.cache_hits
            total_req = st.session_state.api_calls + saved
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-num" style="color:#6EE7B7;">{saved}</div>
                <div class="stat-label">캐시 적중 (API 절약)</div>
            </div>
            """, unsafe_allow_html=True)
            if total_req > 0:
                save_rate = saved / total_req * 100
                st.progress(save_rate / 100, text=f"절약률 {save_rate:.0f}%")
        else:
            st.markdown("*분석 결과가 여기에 표시됩니다*")

        return text_input, analyze_btn, use_api, api_key, model, use_notion, notion_token, notion_page_id, input_method


# ══════════════════════════════════════════════════════════════════════════════
# 메인 화면 렌더링
# ══════════════════════════════════════════════════════════════════════════════

def render_classified_text(classified: List[Dict], filter_type: Optional[str] = None):
    """분류된 문장을 파스텔 톤 하이라이트로 렌더링합니다."""
    for item in classified:
        t = item["type"]
        if filter_type and filter_type != "전체" and t != filter_type:
            continue
        config = TYPE_CONFIG.get(t, TYPE_CONFIG["reference"])
        st.markdown(f"""
        <div class="sentence-card" style="background:{config['bg']};border-color:{config['border']};">
            <span class="type-badge" style="background:{config['border']};color:white;">
                {config['icon']} {t.upper()}
            </span>
            {item['sentence']}
        </div>
        """, unsafe_allow_html=True)


def render_learning_modules(classified: List[Dict], api_key: str):
    """유형별 맞춤 학습 모듈 탭을 렌더링합니다."""
    # 유형별 문장 분리
    by_type = {}
    for item in classified:
        by_type.setdefault(item["type"], []).append(item["sentence"])

    tabs = st.tabs([
        "🧠 페이만 학습법",
        "🔢 순서 맞추기",
        "⚖️ 비교 테이블",
        "✏️ 빈칸 퀴즈"
    ])

    # ─── 탭 1: 페이만 학습법 (개념형 + 근거형) ───
    with tabs[0]:
        concept_sents = by_type.get("concept", []) + by_type.get("rationale", [])
        if not concept_sents:
            st.info("개념형 또는 근거형 정보가 없습니다.")
        else:
            st.markdown("""
            <div class="module-box">
                <h3>🧠 페이만 학습법 챗봇</h3>
                <p style="color:#64748B;">AI가 학생 역할을 합니다. 당신이 선생님이 되어 개념을 쉽게 설명해보세요!</p>
            </div>
            """, unsafe_allow_html=True)

            # 다룰 개념 목록 표시
            with st.expander("📋 다룰 개념 목록", expanded=False):
                for i, s in enumerate(concept_sents[:10]):
                    st.markdown(f"`{i+1}.` {s}")

            # 채팅 히스토리 관리
            if "feynman_history" not in st.session_state:
                st.session_state.feynman_history = []

            # 대화 표시
            for msg in st.session_state.feynman_history:
                css_class = "chat-user" if msg["role"] == "user" else "chat-ai"
                icon = "👨‍🏫" if msg["role"] == "user" else "🧑‍🎓"
                st.markdown(f'<div class="{css_class}">{icon} {msg["content"]}</div>',
                            unsafe_allow_html=True)

            # 입력
            col1, col2 = st.columns([5, 1])
            with col1:
                user_msg = st.text_input("설명을 입력하세요:", key="feynman_input",
                                          placeholder="이 개념은 쉽게 말하면...")
            with col2:
                st.markdown("<br>", unsafe_allow_html=True)
                send = st.button("전송", key="feynman_send", use_container_width=True)

            if send and user_msg:
                st.session_state.feynman_history.append({"role": "user", "content": user_msg})
                system_prompt = generate_feynman_prompt(concept_sents)
                ai_reply = feynman_chat(
                    user_msg, st.session_state.feynman_history, system_prompt, api_key
                )
                st.session_state.feynman_history.append({"role": "assistant", "content": ai_reply})
                st.rerun()

            if st.button("🗑️ 대화 초기화", key="feynman_reset"):
                st.session_state.feynman_history = []
                st.rerun()

    # ─── 탭 2: 절차형 순서 맞추기 ───
    with tabs[1]:
        proc_sents = by_type.get("procedure", [])
        if not proc_sents:
            st.info("절차형 정보가 없습니다.")
        else:
            st.markdown("""
            <div class="module-box">
                <h3>🔢 절차 순서 맞추기</h3>
                <p style="color:#64748B;">아래 단계들이 무작위로 섞여 있습니다. 올바른 순서의 번호를 입력하세요.</p>
            </div>
            """, unsafe_allow_html=True)

            # 퀴즈 생성 (세션에 캐싱)
            if "proc_quiz" not in st.session_state:
                st.session_state.proc_quiz = generate_procedure_quiz(proc_sents)

            quiz = st.session_state.proc_quiz

            # 섞인 단계 표시
            st.markdown("**📝 섞인 단계들:**")
            for i, step in enumerate(quiz["shuffled"]):
                config = TYPE_CONFIG["procedure"]
                st.markdown(f"""
                <div class="sentence-card" style="background:{config['bg']};border-color:{config['border']};">
                    <span class="type-badge" style="background:{config['border']};color:white;">
                        보기 {chr(65+i)}
                    </span>
                    {step}
                </div>
                """, unsafe_allow_html=True)

            # 정답 입력
            st.markdown("**올바른 순서를 입력하세요** (예: A, C, B, D)")
            user_order = st.text_input("순서:", key="proc_order", placeholder="A, B, C, ...")

            col1, col2 = st.columns(2)
            with col1:
                if st.button("✅ 정답 확인", key="proc_check"):
                    if user_order:
                        # 사용자 입력 파싱
                        user_letters = [c.strip().upper() for c in user_order.split(",") if c.strip()]
                        user_indices = [ord(c) - 65 for c in user_letters if c.isalpha()]

                        # 정답: 원래 순서로 복원하는 배열
                        correct_order = sorted(range(len(quiz["shuffled_indices"])),
                                                key=lambda i: quiz["shuffled_indices"][i])

                        if user_indices == correct_order:
                            st.success("🎉 정답입니다! 완벽하게 순서를 맞추셨어요!")
                        else:
                            correct_letters = ", ".join(chr(65 + i) for i in correct_order)
                            st.error(f"❌ 아쉽습니다! 정답: {correct_letters}")
            with col2:
                if st.button("🔄 다시 섞기", key="proc_reshuffle"):
                    st.session_state.proc_quiz = generate_procedure_quiz(proc_sents)
                    st.rerun()

    # ─── 탭 3: 유사형 비교 테이블 ───
    with tabs[2]:
        ana_sents = by_type.get("analogy", [])
        if not ana_sents:
            st.info("유사형 정보가 없습니다.")
        else:
            st.markdown("""
            <div class="module-box">
                <h3>⚖️ 자동 비교 테이블</h3>
                <p style="color:#64748B;">유사형 정보에서 자동 추출된 비교/대조 테이블입니다.</p>
            </div>
            """, unsafe_allow_html=True)
            table_html = generate_comparison_table(ana_sents)
            st.markdown(table_html, unsafe_allow_html=True)

            # 원문도 표시
            with st.expander("📄 원문 보기"):
                for s in ana_sents:
                    st.markdown(f"- {s}")

    # ─── 탭 4: 빈칸 퀴즈 (전체 유형) ───
    with tabs[3]:
        all_sents = [item["sentence"] for item in classified]
        if len(all_sents) < 2:
            st.info("퀴즈를 생성하기에 문장이 부족합니다.")
        else:
            st.markdown("""
            <div class="module-box">
                <h3>✏️ 핵심 키워드 빈칸 채우기</h3>
                <p style="color:#64748B;">빈칸에 들어갈 키워드를 맞춰보세요!</p>
            </div>
            """, unsafe_allow_html=True)

            # 퀴즈 생성 (세션에 캐싱)
            if "blank_quizzes" not in st.session_state:
                st.session_state.blank_quizzes = generate_fill_blank_quiz(all_sents)

            quizzes = st.session_state.blank_quizzes

            if not quizzes:
                st.warning("퀴즈를 생성할 수 있는 적절한 문장이 없습니다.")
            else:
                for i, q in enumerate(quizzes):
                    st.markdown(f"**문제 {i+1}.**")
                    st.markdown(q["blanked"], unsafe_allow_html=True)

                    user_ans = st.text_input(
                        f"정답 입력 (쉼표로 구분):",
                        key=f"blank_{i}",
                        placeholder=f"답 {len(q['answers'])}개를 입력하세요"
                    )

                    if st.button(f"확인", key=f"blank_check_{i}"):
                        if user_ans:
                            user_answers = [a.strip() for a in user_ans.split(",")]
                            correct = set(q["answers"])
                            given = set(user_answers)
                            if correct == given:
                                st.success(f"🎉 정답!")
                            elif correct & given:
                                st.warning(f"부분 정답! 전체 정답: {', '.join(q['answers'])}")
                            else:
                                st.error(f"❌ 정답: {', '.join(q['answers'])}")

                    st.markdown("---")

                if st.button("🔄 새 퀴즈 생성", key="blank_regenerate"):
                    st.session_state.blank_quizzes = generate_fill_blank_quiz(all_sents)
                    st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# 메인 앱 실행
# ══════════════════════════════════════════════════════════════════════════════

def main():
    inject_custom_css()

    # 사이드바 렌더링
    text_input, analyze_btn, use_api, api_key, model, use_notion, notion_token, notion_page_id, input_method = render_sidebar()

    # ─── 메인 헤더 ───
    st.markdown("""
    <div class="main-header">
        <h1>🎓 Adaptive Learning Engine</h1>
        <p>텍스트를 입력하면 5가지 정보 유형으로 자동 분류하고, 맞춤형 학습 모듈을 생성합니다</p>
    </div>
    """, unsafe_allow_html=True)

    # ─── Notion 모드 분석 실행 ───
    if analyze_btn and input_method == "📓 Notion 페이지" and notion_page_id:
        gemini_key = api_key if use_api and api_key else ""
        gemini_model = model if use_api else "gemini-2.5-flash"
        new_url = process_notion_page(notion_token, gemini_key, notion_page_id, gemini_model)
        if new_url:
            st.success("🎉 새 Notion 페이지가 생성되었습니다!")
            st.markdown(f"""
            <div class="module-box" style="text-align:center;">
                <h3>📓 분류 완료!</h3>
                <p>원본 페이지는 그대로 유지되고, 색상이 적용된 새 페이지가 생성되었습니다.</p>
                <a href="{new_url}" target="_blank"
                   style="display:inline-block; background:#1E293B; color:white;
                          padding:0.7rem 1.5rem; border-radius:10px; text-decoration:none;
                          font-weight:600; margin-top:0.5rem;">
                    📄 새 페이지 열기 →
                </a>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.error("페이지 생성에 실패했습니다. 토큰 권한과 페이지 연결을 확인해주세요.")

    # ─── 일반 모드 분석 실행 ───
    elif analyze_btn and text_input and input_method != "📓 Notion 페이지":
        # 전처리 (비용 절감)
        processed = preprocess_text(text_input)
        sentences = split_sentences(processed)

        if not sentences:
            st.warning("분석할 문장이 없습니다. 텍스트를 확인해주세요.")
            return

        text_hash = compute_text_hash(processed)
        sentences_json = json.dumps(sentences, ensure_ascii=False)

        # ── 분류 실행 (캐시 확인) ──
        with st.spinner("🔍 문장 분류 중..."):
            if use_api and api_key:
                classified = cached_classify(text_hash, sentences_json, api_key, model)
                st.session_state.api_calls = st.session_state.get("api_calls", 0) + 1
            else:
                classified = cached_classify_demo(text_hash, sentences_json)

        if classified:
            st.session_state.classified = classified
            # 학습 모듈용 세션 초기화
            if "proc_quiz" in st.session_state:
                del st.session_state.proc_quiz
            if "blank_quizzes" in st.session_state:
                del st.session_state.blank_quizzes
            st.rerun()

    # ─── 결과 표시 ───
    if "classified" in st.session_state and st.session_state.classified:
        classified = st.session_state.classified

        # 필터 UI
        filter_options = ["전체"] + [
            f"{c['icon']} {k}" for k, c in TYPE_CONFIG.items()
        ]
        filter_keys = ["전체"] + list(TYPE_CONFIG.keys())

        col1, col2 = st.columns([3, 1])
        with col2:
            selected_filter_display = st.selectbox(
                "유형 필터",
                filter_options,
                label_visibility="collapsed"
            )
            selected_idx = filter_options.index(selected_filter_display)
            filter_type = filter_keys[selected_idx]

        with col1:
            total = len(classified)
            if filter_type != "전체":
                shown = sum(1 for item in classified if item["type"] == filter_type)
                st.markdown(f"**📄 분류 결과** — {shown}/{total}개 문장 표시 중")
            else:
                st.markdown(f"**📄 분류 결과** — 총 {total}개 문장")

        # 하이라이트된 텍스트 표시
        render_classified_text(classified, filter_type if filter_type != "전체" else None)

        st.markdown("---")

        # ─── 학습 모듈 ───
        st.markdown("## 📚 학습 모듈")
        render_learning_modules(classified, api_key if use_api else "")

    else:
        # 빈 상태 안내
        st.markdown("""
        <div style="text-align:center; padding:4rem 2rem;">
            <div style="font-size:4rem; margin-bottom:1rem;">📖</div>
            <h2 style="color:#475569; font-weight:600;">학습할 텍스트를 입력해주세요</h2>
            <p style="color:#94A3B8; font-size:1.1rem; max-width:500px; margin:0 auto;">
                왼쪽 사이드바에서 텍스트를 직접 입력하거나<br>
                PDF / 이미지 파일을 업로드하세요
            </p>
            <div style="margin-top:2rem; padding:1.5rem; background:#F8FAFC; border-radius:12px; max-width:600px; margin-left:auto; margin-right:auto;">
                <p style="color:#64748B; font-size:0.9rem; text-align:left;">
                    <strong>💡 사용 예시:</strong><br><br>
                    <strong style="color:#1E40AF;">🔵 개념형:</strong> "머신러닝은 데이터에서 패턴을 학습하는 AI의 한 분야이다."<br>
                    <strong style="color:#065F46;">🟢 절차형:</strong> "먼저 데이터를 수집하고, 다음으로 전처리를 수행한다."<br>
                    <strong style="color:#9A3412;">🟠 유사형:</strong> "지도학습은 정답이 있지만, 비지도학습은 정답 없이 패턴을 찾는다."<br>
                    <strong style="color:#991B1B;">🔴 근거형:</strong> "정확도가 높은 이유는 대규모 데이터셋을 사용했기 때문이다."<br>
                    <strong style="color:#6B21A8;">🟣 참고형:</strong> "2024년 기준으로 GPT-4의 파라미터는 약 1.7조 개이다."
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ─── 하단 정보 ───
    st.markdown("---")
    st.markdown("""
    <div style="text-align:center; color:#94A3B8; font-size:0.8rem; padding:1rem;">
        🎓 Adaptive Learning Engine | 5가지 정보 유형 분류 기반 AI 학습 플랫폼<br>
        💡 API 비용 최적화: 최소 JSON 응답 • 해시 캐싱 • 전처리 필터링
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
