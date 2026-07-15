#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""law_router.py — 일상어 질문 → 법령 라우팅 RAG 실험 (주말 프로젝트)

목표: "전세금 못 받았어" 같은 일상어를 올바른 법령명으로 연결한다.
      원문 조회는 법제처 API(또는 korean-law-mcp)에 맡기고,
      이 스크립트는 '어느 법을 봐야 하는지'만 찾는다. — "RAG로 찾고, API로 확정"

사용 순서:
  0) pip install requests numpy scikit-learn sentence-transformers
  1) 법제처 OC 키 발급: open.law.go.kr → Open API 신청 (무료, 이메일 아이디가 곧 키)
  2) python law_router.py collect --oc 내이메일아이디   # 현행 법령 목록 수집 → data/laws.json
  3) python law_router.py eval --backend tfidf          # 베이스라인(문자 매칭) 성적표
  4) python law_router.py eval --backend e5             # 임베딩 성적표와 비교
  5) python law_router.py query "전세금 못 받았어"       # 직접 질문해보기

실험 A: python law_router.py collect_passages           # 제1조 수집 (중단 재개 가능)
         python law_router.py eval --backend e5_passage  # passage 강화 임베딩
실험 B: python law_router.py eval --backend hybrid --alpha 0.3  # 하이브리드 스윕
실험 C: python law_router.py eval --backend bge_m3       # 대안 모델 비교
         python law_router.py eval --backend ko_sroberta

OC 키 없이 감만 보려면 모든 명령에 --sample 을 붙이면 내장 법령 80개로 실행된다.
(주의: 80개 중에서 고르는 건 실제 수천 개보다 쉬운 문제다. 진짜 성적은 collect 후에.)
"""

import argparse, hashlib, json, os, re, sys, time

# LangSmith 계측 (개발용 관측 — 제출 필수 아님). 켜는 법(환경변수만, 키는 셸에서 export):
#   export LANGSMITH_TRACING=true
#   export LANGSMITH_API_KEY=<본인 키>      # 채팅·커밋·.env(제출물) 금지 — 셸 export만
#   export LANGSMITH_PROJECT=kakaopay-compliance   # 선택(대시보드 프로젝트명)
# 위 변수가 없으면 traceable은 아무 데이터도 보내지 않는다(성능·동작 영향 없음).
# langsmith 미설치 환경에서도 no-op 폴백으로 안전(키 없어도 오류 없음).
try:
    from langsmith import traceable
except ImportError:
    def traceable(*a, **k):  # langsmith 미설치 환경 대비 no-op 폴백
        return lambda f: f

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SECURITIES_CARDS_PATH = os.path.join(BASE_DIR, "domain_cards_securities.json")
SECURITIES_CARDS_MODEL = "jhgan/ko-sroberta-multitask"
DEEP_LAWS_PATH = os.path.join(DATA_DIR, "securities_deep_laws.json")

# ──────────────────────────────────────────────────────────────────────
# 1. 데이터: 법령 목록
# ──────────────────────────────────────────────────────────────────────

# --sample 모드용 내장 법령명 (실제 현행 법령명 80개 발췌)
SAMPLE_LAWS = [
    "민법", "형법", "상법", "난민법", "근로기준법", "최저임금법", "임금채권보장법",
    "근로자퇴직급여 보장법", "고용보험법", "산업재해보상보험법", "중대재해 처벌 등에 관한 법률",
    "노동조합 및 노동관계조정법", "남녀고용평등과 일ㆍ가정 양립 지원에 관한 법률",
    "기간제 및 단시간근로자 보호 등에 관한 법률", "파견근로자 보호 등에 관한 법률",
    "채용절차의 공정화에 관한 법률", "주택임대차보호법", "상가건물 임대차보호법",
    "공인중개사법", "부동산등기법", "주택법", "건축법", "도시 및 주거환경정비법",
    "공동주택관리법", "소음ㆍ진동관리법", "도로교통법", "교통사고처리 특례법",
    "자동차손해배상 보장법", "도로법", "개인정보 보호법", "신용정보의 이용 및 보호에 관한 법률",
    "정보통신망 이용촉진 및 정보보호 등에 관한 법률", "통신비밀보호법", "전기통신사업법",
    "전기통신금융사기 피해 방지 및 피해금 환급에 관한 특별법",
    "스토킹범죄의 처벌 등에 관한 법률", "성폭력범죄의 처벌 등에 관한 특례법",
    "가정폭력범죄의 처벌 등에 관한 특례법", "경범죄 처벌법", "형사소송법", "민사소송법",
    "가사소송법", "소액사건심판법", "동물보호법", "수의사법",
    "학교폭력예방 및 대책에 관한 법률", "초ㆍ중등교육법", "청소년 보호법", "아동복지법",
    "영유아보육법", "전자상거래 등에서의 소비자보호에 관한 법률", "소비자기본법",
    "할부거래에 관한 법률", "방문판매 등에 관한 법률", "약관의 규제에 관한 법률",
    "제조물 책임법", "이자제한법", "대부업 등의 등록 및 금융이용자 보호에 관한 법률",
    "자본시장과 금융투자업에 관한 법률", "저작권법", "특허법", "상표법",
    "부정경쟁방지 및 영업비밀보호에 관한 법률", "게임산업진흥에 관한 법률", "방송법",
    "의료법", "약사법", "식품위생법", "감염병의 예방 및 관리에 관한 법률",
    "화학물질관리법", "관세법", "소득세법", "부가가치세법", "국민연금법",
    "국민건강보험법", "출입국관리법", "국적법", "여권법", "병역법",
    "하도급거래 공정화에 관한 법률", "유실물법", "실화책임에 관한 법률",
]

def collect(oc: str, out_path: str):
    """법제처 Open API에서 현행 법령 전체 목록을 페이지 순회로 수집한다."""
    import requests
    laws, page = [], 1
    # korean-law-mcp의 교훈: 기본 User-Agent는 봇으로 차단되므로 브라우저로 위장
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    while True:
        r = requests.get(
            "http://www.law.go.kr/DRF/lawSearch.do",
            params={"OC": oc, "target": "law", "type": "JSON",
                    "display": 100, "page": page},
            headers=headers, timeout=30,
        )
        try:
            data = r.json()
        except ValueError:
            # korean-law-mcp의 교훈 2: 에러 시 JSON 대신 HTML 페이지가 온다
            sys.exit(f"[오류] JSON이 아닌 응답 (OC 키 확인 필요). 응답 앞부분: {r.text[:200]}")
        body = data.get("LawSearch", {})
        items = body.get("law", [])
        if isinstance(items, dict):
            items = [items]
        if not items:
            break
        for it in items:
            name = (it.get("법령명한글") or "").strip()
            if name:
                laws.append({"name": name,
                             "type": it.get("법령구분명", ""),
                             "mst": str(it.get("법령일련번호", "")),
                             "lawId": str(it.get("법령ID", ""))})
        total = int(body.get("totalCnt", 0))
        print(f"  page {page}: 누적 {len(laws)} / 전체 {total}")
        if page * 100 >= total:
            break
        page += 1
        time.sleep(0.2)  # 공공 API 예의
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(laws, f, ensure_ascii=False, indent=1)
    print(f"[완료] {len(laws)}건 저장 → {out_path}")


def _save_passages(passages: dict, out_path: str):
    """passages dict를 JSON으로 저장 (디렉토리 없으면 생성)."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(passages, f, ensure_ascii=False, indent=1)


_LAW_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"


def _fetch_jo1(oc: str, mst: str, session=None):
    """법제처 lawService API에서 mst 법령의 제1조 목적조문 텍스트를 반환 (없으면 "").
    collect_passages와 answer 데모가 공유하는 단건 조회 헬퍼."""
    import requests
    getter = session or requests
    r = getter.get(
        "http://www.law.go.kr/DRF/lawService.do",
        params={"OC": oc, "target": "law", "MST": mst, "type": "JSON"},
        headers={"User-Agent": _LAW_UA}, timeout=15,
    )
    data = r.json()
    law_body = data.get("법령", {})
    jo_block = law_body.get("조문", {})
    if isinstance(jo_block, list):
        jo_block = jo_block[0] if jo_block else {}
    articles = jo_block.get("조문단위", [])
    if isinstance(articles, dict):
        articles = [articles]
    for art in articles:
        jo_num = str(art.get("조문번호", "")).strip()
        jo_type = str(art.get("조문여부", "")).strip()
        # "전문"(장 제목)은 제외, "조문"만 채택
        if jo_num in ("1", "제1조") and jo_type == "조문":
            content = art.get("조문내용", "")
            if not content:
                hangs = art.get("항", [])
                if isinstance(hangs, dict):
                    hangs = [hangs]
                content = " ".join(h.get("항내용", "") for h in hangs)
            return content[:300].strip()
    return ""


def _article_full_text(art, limit=3000):
    """조문단위 dict에서 조문내용 + 항내용 + 호내용을 이어붙인 원문 (제2조 정의용).
    제1조(목적)는 짧게 잘라도 되지만, 제2조 정의는 청킹 전에 원문 전체가 필요하다."""
    parts = []

    def _flat(v):
        if isinstance(v, list):
            return " ".join(str(x) for x in v if x)
        return str(v) if v else ""

    content = _flat(art.get("조문내용", ""))
    if content:
        parts.append(content)
    hangs = art.get("항", [])
    if isinstance(hangs, dict):
        hangs = [hangs]
    for h in hangs:
        hc = _flat(h.get("항내용", ""))
        if hc:
            parts.append(hc)
        hos = h.get("호", [])
        if isinstance(hos, dict):
            hos = [hos]
        for ho in hos:
            hoc = _flat(ho.get("호내용", ""))
            if hoc:
                parts.append(hoc)
    text = " ".join(p.strip() for p in parts if p and p.strip())
    return text[:limit].strip()


def _fetch_jo2(oc: str, mst: str, session=None):
    """법제처 lawService API에서 mst 법령의 제2조(정의) 원문 텍스트를 반환 (없으면 "").
    JO=000200(조 4자리 0002 + 가지 2자리 00)으로 제2조만 조회한다.
    collect_cards가 쓰는 단건 조회 헬퍼 — _fetch_jo1과 같은 파싱 규약."""
    import requests
    getter = session or requests
    r = getter.get(
        "http://www.law.go.kr/DRF/lawService.do",
        params={"OC": oc, "target": "law", "MST": mst, "type": "JSON", "JO": "000200"},
        headers={"User-Agent": _LAW_UA}, timeout=15,
    )
    data = r.json()
    law_body = data.get("법령", {})
    jo_block = law_body.get("조문", {})
    if isinstance(jo_block, list):
        jo_block = jo_block[0] if jo_block else {}
    articles = jo_block.get("조문단위", [])
    if isinstance(articles, dict):
        articles = [articles]
    # 우선 조문번호 2인 조문
    for art in articles:
        jo_num = str(art.get("조문번호", "")).strip()
        jo_type = str(art.get("조문여부", "")).strip()
        if jo_num in ("2", "제2조") and jo_type == "조문":
            return _article_full_text(art)
    # JO 필터가 단건을 반환했으나 조문번호 표기가 다른 경우: 첫 '조문' 폴백
    for art in articles:
        if str(art.get("조문여부", "")).strip() == "조문":
            return _article_full_text(art)
    return ""


def _fetch_full_articles(oc: str, mst: str, session=None, max_chunks=300):
    """법제처 lawService.do를 MST(JO 없이)로 호출해 전 조문 조회.
    _article_full_text + chunk_article2를 재사용해 전 조문 청크 목록 반환.
    조문번호·제목 접두어를 각 청크에 붙여 어느 조문인지 구분 가능하게 한다.
    max_chunks=300: 캐시용 넉넉한 상한(모든 조문 포함). 카드 편입 시에는
    _select_deep_chunks()가 candidate_articles 우선 60청크로 재선별한다."""
    import requests
    getter = session or requests
    r = getter.get(
        "http://www.law.go.kr/DRF/lawService.do",
        params={"OC": oc, "target": "law", "MST": mst, "type": "JSON"},
        headers={"User-Agent": _LAW_UA}, timeout=30,
    )
    data = r.json()
    law_body = data.get("법령", {})
    jo_block = law_body.get("조문", {})
    if isinstance(jo_block, list):
        jo_block = jo_block[0] if jo_block else {}
    articles = jo_block.get("조문단위", [])
    if isinstance(articles, dict):
        articles = [articles]

    all_chunks = []
    for art in articles:
        jo_type = str(art.get("조문여부", "")).strip()
        if jo_type != "조문":          # 전문(편·장 제목) 제외, 조문만 채택
            continue
        text = _article_full_text(art, limit=6000)
        if not text:
            continue
        jo_num = str(art.get("조문번호", "")).strip()
        jo_title = str(art.get("조문제목", "")).strip()
        prefix = f"제{jo_num}조"
        if jo_title:
            prefix += f"({jo_title})"
        prefix += " "
        remain = max(1, max_chunks - len(all_chunks))
        # 조문당 최대 10청크, 전체 상한은 max_chunks
        art_chunks = chunk_article2(text, max_chunks=min(10, remain))
        for c in art_chunks:
            all_chunks.append(prefix + c)
            if len(all_chunks) >= max_chunks:
                break
        if len(all_chunks) >= max_chunks:
            break

    return all_chunks


# ──────────────────────────────────────────────────────────────────────
# 제2조 청킹 — 규칙 기반(정규식만, LLM/임베딩 미사용)
# ──────────────────────────────────────────────────────────────────────

_CHUNK_MAX = 40          # 카드당 청크 수 상한 (정의 수십 호 폭발 방지)
_CHUNK_LEN = 400         # 청크 길이 상한(자)
_HANG_MARKS = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
_DEEP_CHUNK_MAX = 60     # 딥 카드 최종 편입 청크 수 상한 (스펙 "~60" 준수)
                         # 캐시(definitions.json)에는 max_chunks=300으로 전 조문 보관,
                         # _select_deep_chunks가 candidate_articles 우선 60개로 재선별.


def _split_by_ho(text):
    """호 번호(`1. ` `2. ` …) 경계로 분할. 정의 조항의 각 호 = 한 용어 정의."""
    parts = re.split(r'(?<=[\s.])(?=\d{1,2}\.\s)', text)
    return [p for p in parts if p.strip()]


def _split_by_hang(text):
    """항 기호(①②③ …) 경계로 분할."""
    parts = re.split(rf'(?=[{_HANG_MARKS}])', text)
    return [p for p in parts if p.strip()]


def _split_by_length(text, max_len):
    """폴백: 문장(마침표) 경계로 모으되 max_len을 넘지 않게 누적 분할."""
    sents = re.split(r'(?<=[.。])\s+', text)
    chunks, cur = [], ""
    for s in sents:
        if cur and len(cur) + len(s) + 1 > max_len:
            chunks.append(cur)
            cur = s
        else:
            cur = (cur + " " + s).strip() if cur else s
    if cur:
        chunks.append(cur)
    return chunks or [text]


def chunk_article2(text, max_chunks=_CHUNK_MAX, max_len=_CHUNK_LEN):
    """제2조 원문을 정의 항목 경계로 분할한다.
    경계 우선순위: ① 호 번호(1. 2. …) ② 항 기호(①②③) ③ 폴백(문장/길이).
    카드당 청크 수·청크 길이 상한으로 폭발을 막는다. 순수 파이썬(re)만 사용."""
    text = (text or "").strip()
    if not text:
        return []
    chunks = _split_by_ho(text)
    if len(chunks) <= 1:
        chunks = _split_by_hang(text)
    if len(chunks) <= 1:
        chunks = _split_by_length(text, max_len)
    out = []
    for c in chunks:
        c = " ".join(c.split()).strip()   # 공백 정규화
        if not c:
            continue
        if len(c) > max_len:
            # 초장문 청크는 길이로 재분할
            for i in range(0, len(c), max_len):
                out.append(c[i:i + max_len])
                if len(out) >= max_chunks:
                    break
        else:
            out.append(c)
        if len(out) >= max_chunks:
            break
    return out[:max_chunks]


def _select_deep_chunks(all_chunks, candidate_articles, max_chunks=_DEEP_CHUNK_MAX):
    """딥 카드용 청크 선별: candidate_articles 해당 조문 청크 우선 배치 후 순서대로 채움.
    캐시에는 전 조문(300청크)을 보관하고, 카드 편입 시 이 함수로 60청크를 선별한다.
    candidate_articles = ["제22조", "제55조"] 형식(enrichment 자동 생성).
    - 우선: candidate_articles에 속하는 청크 (접두어 "제N조" 매칭)
    - 나머지: 앞에서부터 순서대로 채움
    candidate_articles가 없거나 all_chunks가 상한 이하면 단순 앞쪽 상한 적용."""
    if not all_chunks:
        return []
    if len(all_chunks) <= max_chunks:
        return list(all_chunks)
    if not candidate_articles:
        return list(all_chunks[:max_chunks])

    # candidate_articles 청크 우선 (접두어 "제N조" 또는 "제N조(" 매칭)
    cand_set = set(candidate_articles)
    priority = [
        c for c in all_chunks
        if any(c.startswith(art) or c.startswith(art + "(") for art in cand_set)
    ]
    others = [c for c in all_chunks if c not in set(priority)]
    return (priority + others)[:max_chunks]


def collect_passages(oc: str, laws_path: str, out_path: str, mst_whitelist=None):
    """laws.json의 각 법령에서 제1조 목적조문을 수집해 passages.json으로 저장.
    중단 재개 가능 (기존 out_path 결과를 이어서 수집).
    mst_whitelist: 수집 대상 MST 집합 (None이면 전체 수집).
    """
    import requests

    if not os.path.exists(laws_path):
        sys.exit(f"[오류] {laws_path} 없음. 먼저 'collect'를 실행하세요.")

    with open(laws_path, encoding="utf-8") as f:
        laws = json.load(f)

    # 기존 수집 결과 로드 (중단 재개)
    passages = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            passages = json.load(f)
        print(f"  기존 {len(passages)}건 로드, 이어서 수집...")

    target_laws = [l for l in laws
                   if mst_whitelist is None
                   or str(l.get("mst", "")) in mst_whitelist]

    new_count = skip_count = 0

    for i, law in enumerate(target_laws):
        mst = str(law.get("mst", ""))
        name = law.get("name", "")
        if not mst:
            continue
        if mst in passages:
            skip_count += 1
            continue

        jo1 = ""
        try:
            jo1 = _fetch_jo1(oc, mst)
        except Exception as e:
            print(f"  [오류] {name[:30]}: {e}", file=sys.stderr)

        passages[mst] = {"name": name, "jo1": jo1}
        new_count += 1

        # 100건마다 중간 저장 (재개 대비)
        if new_count % 100 == 0:
            _save_passages(passages, out_path)
            n_jo1 = sum(1 for v in passages.values() if v.get("jo1"))
            print(f"  진행 {i+1}/{len(target_laws)}: 신규={new_count}, 제1조 있음={n_jo1}")

        time.sleep(0.2)

    _save_passages(passages, out_path)
    n_jo1 = sum(1 for v in passages.values() if v.get("jo1"))
    print(f"[완료] {len(passages)}건 처리 (신규={new_count}, 재개skip={skip_count}), "
          f"제1조 텍스트 있음={n_jo1}건 → {out_path}")


# ──────────────────────────────────────────────────────────────────────
# 카드 보강(자동): decisions.md·testset·examples에서 근거 조문·출처 추출
# ──────────────────────────────────────────────────────────────────────

# 근거 조문 표기 예: 「금융소비자 보호에 관한 법률」 제22조 제4항, 「자본시장…」 제55조
_LAW_BRACKET_RE = re.compile(r'「([^」]+)」')
_ARTICLE_RE = re.compile(r'제\d+조')


def _parse_law_articles(text):
    """텍스트에서 「법령명」 뒤에 붙는 제N조들을 {법령명: set(제N조)} 로 추출한다.
    각 「」 뒤 다음 「」(또는 120자) 전까지의 구간에서 조문 번호를 모은다."""
    out = {}
    marks = list(_LAW_BRACKET_RE.finditer(text))
    for i, m in enumerate(marks):
        name = m.group(1).strip()
        seg_end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        seg = text[m.end():seg_end][:120]
        arts = _ARTICLE_RE.findall(seg)
        if arts:
            out.setdefault(name, set()).update(arts)
    return out


def _build_enrichment(base_dir):
    """보강 소스(compliance-log/decisions.md·examples·증권 testset)에서
    {법령명: {"candidate_articles": [...], "source_refs": [...]}} 맵을 만든다.
    소스가 없으면 빈 맵을 반환한다(콜드스타트 정상 동작)."""
    enrich = {}

    def _add(name, articles, ref):
        slot = enrich.setdefault(name, {"candidate_articles": set(), "source_refs": []})
        slot["candidate_articles"].update(articles)
        if ref and ref not in slot["source_refs"]:
            slot["source_refs"].append(ref)

    # 1) 마크다운 소스: decisions.md + compliance-check examples
    md_candidates = [
        os.path.join(base_dir, "..", "compliance-log", "decisions.md"),
        os.path.join(base_dir, "..", "src", "skills", "compliance-check",
                     "examples", "seed-decisions.md"),
        os.path.join(base_dir, "..", "src", "skills", "compliance-check",
                     "examples", "batch-sample.md"),
    ]
    for path in md_candidates:
        if not os.path.exists(path):
            continue
        ref_tag = os.path.basename(path)
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    for name, arts in _parse_law_articles(line).items():
                        _add(name, arts, ref_tag)
        except Exception as e:  # 보강 실패는 카드 생성을 막지 않는다
            print(f"  [보강 경고] {ref_tag}: {e}", file=sys.stderr)

    # 2) 증권 testset(정답 법령 + expected_articles)
    ts_path = os.path.join(base_dir, "testsets", "testset_securities.json")
    if os.path.exists(ts_path):
        try:
            with open(ts_path, encoding="utf-8") as f:
                for it in json.load(f):
                    name = it.get("answer")
                    if name:
                        _add(name, it.get("expected_articles", []),
                             "testset_securities.json")
        except Exception as e:
            print(f"  [보강 경고] testset_securities.json: {e}", file=sys.stderr)

    # set → 정렬 리스트로 고정
    for slot in enrich.values():
        slot["candidate_articles"] = sorted(slot["candidate_articles"])
    return enrich


_LEGAL_TERM_RE = re.compile(r'["“]([^"”]{1,20})["”](?:이란|란|라\s*함은|이라\s*함은)')


def _fallback_legal_terms(text, limit=12):
    """제2조 수집 실패(폴백) 시에만 쓰는 얇은 용어 추출.
    정의 조항의 `"용어"란 …` 패턴에서 따옴표 안 용어를 뽑는다."""
    terms = []
    for m in _LEGAL_TERM_RE.finditer(text or ""):
        t = m.group(1).strip()
        if t and t not in terms:
            terms.append(t)
        if len(terms) >= limit:
            break
    return terms


def _save_json(obj, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def collect_cards(oc, laws_path, passages_path, definitions_path, out_path,
                  mst_whitelist=None, deep_whitelist=None):
    """laws.json 전 법령에 대해 법령 카드를 생성해 data/law_cards.json으로 저장한다.
    - 제1조: passages.json(mst→{name,jo1}) 재사용(재수집 안 함).
    - 제2조(얕은 경로): definitions.json 캐시 확인 → 없으면 lawService JO=000200 조회(oc 필요).
      oc가 없으면 제2조는 폴백(빈 청크 + legal_terms 폴백)로 두고 카드를 조립한다.
    - 청킹: chunk_article2로 정의 항·호 경계 분할.
    - 보강: decisions.md·examples·testset에서 candidate_articles·source_refs 자동 채움.
    - 딥 경로(deep_whitelist): 해당 MST는 definitions.json의 status="deep" 캐시(fetch_deep
      으로 사전 수집)에서 전 조문 청크를 가져온다. 캐시 미비 시 _fetch_full_articles 실시간 수집.
      딥 카드는 card_depth="deep", 나머지는 card_depth="shallow" 필드로 구분.
    중단 재개: definitions.json에 status(ok/fallback/deep)로 저장, 재실행 시 fallback 재시도."""
    import requests

    if not os.path.exists(laws_path):
        sys.exit(f"[오류] {laws_path} 없음. 먼저 'collect'를 실행하세요.")
    with open(laws_path, encoding="utf-8") as f:
        laws = json.load(f)

    passages = {}
    if os.path.exists(passages_path):
        with open(passages_path, encoding="utf-8") as f:
            passages = json.load(f)
    else:
        print("  [경고] passages.json 없음 — 제1조 없이 카드 생성 "
              "(collect_passages 먼저 권장)", file=sys.stderr)

    # 정의 캐시(중단 재개): mst → {"text": str, "status": "ok"|"fallback"|"deep", ...}
    definitions = {}
    if os.path.exists(definitions_path):
        with open(definitions_path, encoding="utf-8") as f:
            definitions = json.load(f)
        n_deep_cached = sum(1 for v in definitions.values() if v.get("status") == "deep")
        print(f"  기존 정의 캐시 {len(definitions)}건 로드 (딥 {n_deep_cached}건)")

    base_dir = os.path.dirname(os.path.abspath(laws_path))
    base_dir = os.path.dirname(base_dir)  # data/ 의 부모 = 프로젝트 루트
    enrichment = _build_enrichment(base_dir)
    if enrichment:
        print(f"  보강 소스: {len(enrichment)}개 법령에 candidate_articles/source_refs 매칭됨")
    if deep_whitelist:
        print(f"  딥 대상: {len(deep_whitelist)}개 MST (전 조문 청크 경로)")

    target_laws = [l for l in laws
                   if mst_whitelist is None
                   or str(l.get("mst", "")) in mst_whitelist]

    cards = []
    n_fetch = n_ok2 = n_fallback2 = n_legal_thin = n_deep = 0
    session = requests.Session() if oc else None

    for idx, law in enumerate(target_laws):
        mst = str(law.get("mst", ""))
        name = law.get("name", "")
        law_type = law.get("type", "")
        law_id = str(law.get("lawId", ""))

        art1 = passages.get(mst, {}).get("jo1", "") if mst else ""

        # enrich를 루프 선두에서 계산 — 딥 경로 청크 선별(_select_deep_chunks)에서 사용
        enrich = enrichment.get(name, {})

        is_deep = (deep_whitelist is not None and mst in deep_whitelist)

        if is_deep:
            # ── 딥 경로: 전 조문 청크 ──
            # definitions.json의 status="deep" 캐시 우선 (fetch_deep으로 사전 수집된 것)
            cached_d = definitions.get(mst)
            if cached_d and cached_d.get("status") == "deep":
                all_chunks = cached_d.get("chunks", [])
            elif oc and mst:
                try:
                    all_chunks = _fetch_full_articles(oc, mst, session=session)
                except Exception as e:
                    print(f"  [딥 수집 오류] {name[:24]}: {e}", file=sys.stderr)
                    all_chunks = []
                definitions[mst] = {
                    "text": "", "status": "deep",
                    "chunks": all_chunks, "n_chunks": len(all_chunks), "name": name,
                }
                n_fetch += 1
                time.sleep(0.2)
            else:
                all_chunks = []
            # candidate_articles 우선 배치로 60청크 선별 (금지·준수 조문 보장)
            chunks = _select_deep_chunks(
                all_chunks, enrich.get("candidate_articles", []), _DEEP_CHUNK_MAX)
            legal_terms = []   # 딥 경로: 전 조문 청크가 있으므로 용어 별도 추출 불필요
            status2 = "deep"
            n_deep += 1

        else:
            # ── 얕은 경로: 기존 제2조 로직 ──
            cached = definitions.get(mst)
            art2, status2 = "", "fallback"
            if cached and cached.get("status") == "ok":
                art2, status2 = cached.get("text", ""), "ok"
            elif oc and mst:
                try:
                    art2 = _fetch_jo2(oc, mst, session=session)
                    status2 = "ok" if art2 else "fallback"
                except Exception as e:
                    print(f"  [제2조 오류] {name[:24]}: {e}", file=sys.stderr)
                    status2 = "fallback"
                definitions[mst] = {"text": art2, "status": status2}
                n_fetch += 1
                if n_fetch % 100 == 0:
                    _save_json(definitions, definitions_path)
                    print(f"  진행 {idx+1}/{len(target_laws)}: 신규조회={n_fetch}")
                time.sleep(0.2)  # 공공 API 예의
            else:
                art2 = ""

            chunks = chunk_article2(art2)
            # legal_terms: 제2조 청크가 있으면 얇게(생략), 실패 시에만 폴백 추출
            if chunks:
                legal_terms = []
                n_legal_thin += 1
            else:
                legal_terms = _fallback_legal_terms(art2)

            if status2 == "ok":
                n_ok2 += 1
            else:
                n_fallback2 += 1
        cards.append({
            "id": mst or law_id or str(idx),
            "law_name": name,
            "law_type": law_type,
            "mst": mst,
            "law_id": law_id,
            "article1_text": art1,
            "article2_chunks": chunks,
            "legal_terms": legal_terms,
            "domain_phrases": [],   # 사용 로그 자동 보강 대상(콜드스타트=빈 리스트)
            "candidate_articles": enrich.get("candidate_articles", []),
            "source_refs": enrich.get("source_refs", []),
            "collect_status": "ok" if (art1 or chunks) else "fallback",
            "card_depth": "deep" if is_deep else "shallow",
        })

    if session is not None:
        _save_json(definitions, definitions_path)
    _save_json(cards, out_path)

    n_cand = sum(1 for c in cards if c["candidate_articles"])
    print(f"[완료] 카드 {len(cards)}건 저장 → {out_path}")
    print(f"  딥 카드(전 조문)={n_deep}, 얕은 카드(제1·2조)={len(cards) - n_deep}")
    print(f"  얕은 경로 제2조 수집: 성공={n_ok2}, 폴백={n_fallback2}  "
          f"(이번 신규 조회={n_fetch}건)")
    print(f"  청크 있는 카드(legal_terms 얇게)={n_legal_thin}, "
          f"candidate_articles 붙은 카드={n_cand}")


def fetch_deep_articles(oc: str, deep_laws_path: str, cache_path: str):
    """Phase 8.1: 증권 딥 대상 법령 전 조문을 수집해 definitions.json 캐시에 저장.
    중단 재개 가능 — status=="deep" 항목은 skip.
    deep_laws_path: data/securities_deep_laws.json
    cache_path:     data/definitions.json (status="deep" 항목 추가)"""
    import requests

    if not os.path.exists(deep_laws_path):
        sys.exit(f"[오류] {deep_laws_path} 없음. "
                 f"data/securities_deep_laws.json이 필요합니다.")

    with open(deep_laws_path, encoding="utf-8") as f:
        deep_laws = json.load(f)

    # 기존 definitions.json 로드 (중단 재개)
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = json.load(f)
        n_deep = sum(1 for v in cache.values() if v.get("status") == "deep")
        print(f"  기존 캐시 {len(cache)}건 로드 (딥 {n_deep}건)")

    session = requests.Session()
    n_new = n_skip = n_err = 0

    for law in deep_laws:
        mst = str(law.get("mst", ""))
        name = law.get("name", "")
        tier = law.get("tier", "")
        if not mst:
            continue
        # 딥 캐시가 이미 있으면 skip (중단 재개)
        if cache.get(mst, {}).get("status") == "deep":
            n_skip += 1
            continue

        chunks = []
        try:
            chunks = _fetch_full_articles(oc, mst, session=session)
        except Exception as e:
            print(f"  [오류] [{tier}] {name[:24]}: {e}", file=sys.stderr)
            n_err += 1
            continue

        cache[mst] = {
            "text": "",       # 딥 경로는 제2조 원문 불필요(전 조문 청크 사용)
            "status": "deep",
            "chunks": chunks,
            "n_chunks": len(chunks),
            "name": name,
            "tier": tier,
        }
        n_new += 1
        print(f"  [{tier}] {name[:34]}: {len(chunks)}청크")
        time.sleep(0.2)   # 공공 API 예의

        if n_new % 5 == 0:
            _save_json(cache, cache_path)

    _save_json(cache, cache_path)
    n_deep_total = sum(1 for v in cache.values() if v.get("status") == "deep")
    print(f"[완료] 신규={n_new}, 재개skip={n_skip}, 오류={n_err} "
          f"→ 딥 총 {n_deep_total}건 → {cache_path}")


def load_laws(sample: bool):
    if sample:
        return [{"name": n, "type": "", "mst": "", "lawId": ""} for n in SAMPLE_LAWS]
    path = os.path.join(DATA_DIR, "laws.json")
    if not os.path.exists(path):
        sys.exit("[오류] data/laws.json 없음. 먼저 collect를 실행하거나 --sample을 붙이세요.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_securities_cards(path=SECURITIES_CARDS_PATH):
    """증권 컴플라이언스 검색 보강 카드 로드.
    카드는 조문 원문 저장소가 아니라 MCP 검색어를 안정화하는 얇은 라우팅 코퍼스다."""
    if not os.path.exists(path):
        sys.exit(f"[오류] 증권 도메인 카드 파일 없음: {path}")
    with open(path, encoding="utf-8") as f:
        cards = json.load(f)
    required = {
        "id", "law_name", "article", "official_terms",
        "user_aliases", "search_queries", "mcp_query",
    }
    for idx, card in enumerate(cards):
        missing = required - set(card)
        if missing:
            sys.exit(f"[오류] 카드 #{idx} 필수 필드 누락: {', '.join(sorted(missing))}")
    return cards


CARDS_PATH = os.path.join(DATA_DIR, "law_cards.json")
CARDS_MODEL = "jhgan/ko-sroberta-multitask"


def _fetch_new_law(oc, mst, session=None):
    """Phase 10.5 add_laws 전용 단건 조회: lawService.do 1회 호출로
    기본정보(법령명·법종·법령ID)와 제1조·제2조 원문을 함께 추출한다.
    신규 법령은 얕은(shallow) 카드로 편입 — 기존 collect_cards 얕은 경로와 동일한
    제1조+제2조 청킹 규약. 반환: (name, law_type, law_id, art1, art2) — 실패 시 name="" ."""
    import requests
    getter = session or requests
    try:
        r = getter.get(
            "http://www.law.go.kr/DRF/lawService.do",
            params={"OC": oc, "target": "law", "MST": mst, "type": "JSON"},
            headers={"User-Agent": _LAW_UA}, timeout=30,
        )
        data = r.json()
    except Exception:
        return "", "", "", "", ""
    law_body = data.get("법령", {})
    info = law_body.get("기본정보", {}) or {}
    name = (info.get("법령명_한글") or info.get("법령명한글") or "").strip()
    lt = info.get("법종구분", "")
    if isinstance(lt, dict):
        lt = lt.get("content", "") or lt.get("법종구분명", "")
    law_type = str(lt).strip()
    law_id = str(info.get("법령ID", "") or "").strip()

    jo_block = law_body.get("조문", {})
    if isinstance(jo_block, list):
        jo_block = jo_block[0] if jo_block else {}
    articles = jo_block.get("조문단위", [])
    if isinstance(articles, dict):
        articles = [articles]
    art1, art2 = "", ""
    for art in articles:
        if str(art.get("조문여부", "")).strip() != "조문":
            continue
        jo_num = str(art.get("조문번호", "")).strip()
        if jo_num in ("1", "제1조") and not art1:
            content = art.get("조문내용", "")
            if not content:
                hangs = art.get("항", [])
                if isinstance(hangs, dict):
                    hangs = [hangs]
                content = " ".join(h.get("항내용", "") for h in hangs)
            art1 = str(content)[:300].strip()
        elif jo_num in ("2", "제2조") and not art2:
            art2 = _article_full_text(art)
    return name, law_type, law_id, art1, art2


def _append_field_embeddings(field, new_texts, slug, old_key, new_key, model, np):
    """필드 공통 증분 임베딩 인프라(10.9 domain 증분도 같은 경로 재사용).

    기존 emb_cards_{field}_{slug}_{old_key}.npy 를 로드해 new_texts를 인코딩한 행을
    뒤에 vstack하고, 새 키(new_key) 이름으로 float16 저장한 뒤 옛 키 파일을 제거한다.
    행 순서 = 카드 순서(기존 카드 뒤에 신규 카드 append)라 정렬이 유지된다.
    반환: 결합 행렬(np.ndarray). 옛 파일이 없으면 None(그 필드는 미동봉 → 스킵)."""
    old_path = os.path.join(DATA_DIR, f"emb_cards_{field}_{slug}_{old_key}.npy")
    if not os.path.exists(old_path):
        return None
    old = np.load(old_path)
    dtype = old.dtype              # 동봉 규약: float16 유지(제출물 크기)
    if new_texts:
        add = model.encode(new_texts, normalize_embeddings=True,
                           batch_size=32, show_progress_bar=False)
        add = np.asarray(add, dtype=dtype)
        combined = np.vstack([old, add])
    else:
        combined = old
    new_path = os.path.join(DATA_DIR, f"emb_cards_{field}_{slug}_{new_key}.npy")
    np.save(new_path, combined.astype(dtype))
    if os.path.abspath(new_path) != os.path.abspath(old_path) and os.path.exists(old_path):
        os.remove(old_path)
    return combined


def add_laws(oc, mst_list, cards_path=CARDS_PATH, max_new=50):
    """Phase 10.5: 신규 법령을 증분으로 카드+임베딩에 반영(전량 재인코딩 금지).

    흐름: 신규 mst만 수집(멱등: 이미 law_cards.json에 있으면 스킵) → law_cards.json에
    append → **신규 카드만** 로컬 인코딩(ko-sroberta 필드별) → 기존 .npy에 행 append →
    article2 index·cache_key 갱신 → .npy/index를 새 해시명으로 rename.
    가드: 신규 카드가 max_new(기본 50)건을 넘으면 수집·인코딩 전에 중단(대량은 Colab)."""
    import requests, glob
    try:
        import numpy as np
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("[오류] pip install sentence-transformers")

    if not os.path.exists(cards_path):
        sys.exit(f"[오류] {cards_path} 없음 — 먼저 collect_cards 실행")
    with open(cards_path, encoding="utf-8") as f:
        cards = json.load(f)
    existing = {str(c.get("mst", "")) for c in cards if c.get("mst")}

    # ── 멱등 dedup: 이미 수록된 mst·중복 요청 제거 ──
    req = [m.strip() for m in mst_list if m and m.strip()]
    new_msts, seen = [], set()
    for m in req:
        if m in existing:
            print(f"  [스킵] mst={m}: 이미 수록됨(멱등)")
            continue
        if m in seen:
            continue
        seen.add(m)
        new_msts.append(m)
    if not new_msts:
        print("[완료] 추가할 신규 법령 없음(요청 mst 모두 이미 수록)")
        return

    # ── 가드: 수집·인코딩 전에 신규 건수 검사(대량은 Colab 전량 재인코딩) ──
    if len(new_msts) > max_new:
        sys.exit(f"[중단] 신규 {len(new_msts)}건 > 상한 {max_new}건 — "
                 f"소량 증분만 로컬 허용입니다. Colab에서 전량 재인코딩하세요.")

    # ── 신규 카드 수집(얕은 경로: 제1·2조) ──
    base_dir = os.path.dirname(DATA_DIR)   # src/router (collect_cards의 enrichment 기준과 동일)
    enrichment = _build_enrichment(base_dir)
    session = requests.Session()
    new_cards = []
    for mst in new_msts:
        name, law_type, law_id, art1, art2 = _fetch_new_law(oc, mst, session)
        if not name:
            print(f"  [건너뜀] mst={mst}: 법령 조회 실패", file=sys.stderr)
            continue
        chunks = chunk_article2(art2)
        legal_terms = [] if chunks else _fallback_legal_terms(art2)
        enrich = enrichment.get(name, {})
        new_cards.append({
            "id": mst or law_id,
            "law_name": name,
            "law_type": law_type,
            "mst": mst,
            "law_id": law_id,
            "article1_text": art1,
            "article2_chunks": chunks,
            "legal_terms": legal_terms,
            "domain_phrases": [],
            "candidate_articles": enrich.get("candidate_articles", []),
            "source_refs": enrich.get("source_refs", []),
            "collect_status": "ok" if (art1 or chunks) else "fallback",
            "card_depth": "shallow",
        })
        print(f"  [추가] {name[:34]} (제1조 {'있음' if art1 else '없음'}, 청크 {len(chunks)})")
        time.sleep(0.2)   # 공공 API 예의

    if not new_cards:
        sys.exit("[오류] 신규 카드 0건 수집 — 임베딩 변경 없이 중단")

    # ── 옛 cache_key 확인(기존 article1 .npy 파일명에서) ──
    slug = CARDS_MODEL.replace("/", "__").replace("-", "_")
    a1_glob = glob.glob(os.path.join(DATA_DIR, f"emb_cards_article1_{slug}_*.npy"))
    if not a1_glob:
        sys.exit("[오류] 기존 article1 임베딩 .npy 없음 — 증분 불가(Colab 전량 인코딩 필요)")
    old_key = os.path.basename(a1_glob[0]).rsplit("_", 1)[-1][:-4]   # ..._{key}.npy

    old_index_path = os.path.join(DATA_DIR, f"emb_cards_article2_index_{old_key}.json")
    if not os.path.exists(old_index_path):
        sys.exit(f"[오류] 기존 article2 index 없음: {old_index_path}")
    with open(old_index_path, encoding="utf-8") as f:
        old_index = json.load(f)

    # ── 결합 카드·신규 cache_key(전체 인덱싱 텍스트 md5[:8]) ──
    combined_cards = cards + new_cards
    new_key = cards_cache_key(combined_cards)

    # ── 필드별 인덱싱 텍스트(기존 인코딩 규약 _card_field_texts와 동일) ──
    a1_new_texts = [_card_field_texts(c)[0] for c in new_cards]
    a2_offset = old_index[-1][1] if old_index else 0
    a2_new_texts, a2_new_index = [], []
    for c in new_cards:
        _, a2, _, _ = _card_field_texts(c)   # a2 = 비어있지 않은 청크만
        start = a2_offset
        a2_new_texts.extend(a2)
        a2_offset += len(a2)
        a2_new_index.append([start, a2_offset])

    # ── 인코딩(신규 행만) + .npy append(필드 공통 함수) ──
    print(f"  신규 {len(new_cards)}건 로컬 인코딩(ko-sroberta) — "
          f"article1 {len(a1_new_texts)}행, article2 {len(a2_new_texts)}행", file=sys.stderr)
    model = SentenceTransformer(CARDS_MODEL)
    _append_field_embeddings("article1", a1_new_texts, slug, old_key, new_key, model, np)
    _append_field_embeddings("article2", a2_new_texts, slug, old_key, new_key, model, np)

    # ── article2 index json 갱신(새 키 이름) ──
    new_index = old_index + a2_new_index
    new_index_path = os.path.join(DATA_DIR, f"emb_cards_article2_index_{new_key}.json")
    _save_json(new_index, new_index_path)
    if os.path.abspath(new_index_path) != os.path.abspath(old_index_path) \
            and os.path.exists(old_index_path):
        os.remove(old_index_path)

    # ── 카드 파일 저장(append 결과) ──
    _save_json(combined_cards, cards_path)

    print(f"[완료] 신규 {len(new_cards)}건 편입 → 카드 총 {len(combined_cards)}건")
    print(f"  cache_key: {old_key} → {new_key} (.npy·index 파일명 갱신, 옛 키 제거)")


# ──────────────────────────────────────────────────────────────────────
# 10.12 행정규칙(감독규정) 딥 편입 — admrul API 수집 + 쟁점 선별
# ──────────────────────────────────────────────────────────────────────
# 법제처 admrul API는 법령 DB와 별개다(다음에 규정을 추가할 사람을 위한 메모):
#   · 검색: lawSearch.do?target=admrul&query=<규정명> → 각 항목에 '행정규칙ID'(예 36022)와
#     '행정규칙일련번호'(LID, 예 2100000278346)가 함께 온다. **본문 조회는 LID로만** 된다
#     (행정규칙ID로 lawService 조회 시 "일치하는 행정규칙이 없습니다"). 그래서
#     규정명으로 검색 → 행정규칙ID로 항목 매칭 → LID 획득 순서로 간다.
#   · 본문: lawService.do?target=admrul&ID=<LID> → 루트 'AdmRulService',
#     본문은 '조문내용' **통짜 텍스트**(법령 API의 조문단위 구조가 아니다).
#   · 조문 번호 체계는 편-조("제1-1조") 또는 "제N조/제N조의M". 조 헤더는 항상
#     '제…조(제목)' 꼴(제목 괄호 동반)이라 본문 속 상호참조("제3-5조제1항")와 구분된다.
# 감독규정은 수백~수천 조라 전 조문(full)은 3,000청크를 초과한다 → 쟁점 키워드 우선
# **선별 편입**(전 조문 아님). 미편입 조문은 5단계 원문 확정·MCP search_law 폴백이 커버한다.

ADMRUL_REGS_PATH = os.path.join(DATA_DIR, "admrul_deep_regs.json")

# 포지셔닝(고객에게 나가는 산출물 점검)에 맞춘 쟁점 키워드 — 이 계열을 담은 조문 우선 선별.
_ADMRUL_ISSUE_KEYWORDS = [
    "광고", "표시", "광고심의", "심의", "공시", "설명의무", "설명서",
    "투자권유", "부당권유", "권유", "손실", "보전", "보장", "약관",
    "청약", "과장", "오인", "일반투자자", "전문투자자", "통지", "안내문",
]
_ADMRUL_HEAD_KEEP = 3   # 총칙(목적·정의) 앞부분 조문은 항상 포함(규정명·목적 질의 도달용)
_ADMRUL_ART_HDR = re.compile(r'제\d+(?:-\d+)?조(?:의\d+)?\s*(?=\()')  # '제…조(제목)' 헤더 경계


def _split_admrul_articles(blob):
    """admrul '조문내용' 통짜 텍스트를 조 헤더('제…조(제목)') 경계로 분할.
    반환: [(marker, article_text), ...]. 상호참조("제3-5조제1항")는 제목 괄호가 없어
    경계로 잡히지 않는다. 헤더 앞 서문(편/장 제목)은 첫 헤더 전이라 버려진다."""
    if isinstance(blob, list):
        blob = " ".join(str(x) for x in blob)
    blob = (blob or "").strip()
    if not blob:
        return []
    starts = [m.start() for m in _ADMRUL_ART_HDR.finditer(blob)]
    if not starts:
        return []
    arts = []
    for idx, s in enumerate(starts):
        e = starts[idx + 1] if idx + 1 < len(starts) else len(blob)
        seg = " ".join(blob[s:e].split()).strip()
        mk = re.match(r'제\d+(?:-\d+)?조(?:의\d+)?', seg)
        arts.append((mk.group(0) if mk else "", seg))
    return arts


def _select_admrul_chunks(articles, cap, extra_terms=None):
    """쟁점 키워드 우선 선별 + 총칙 앞부분 보존. 조문을 청크로 펼치되 cap 상한.
    - head(_ADMRUL_HEAD_KEEP): 목적·정의 등 앞부분 조문 항상 포함.
    - priority: 쟁점 키워드(_ADMRUL_ISSUE_KEYWORDS + extra_terms=앵커/참조맵 어휘) 포함 조문.
    - others: 나머지(남는 상한만큼).
    반환: (chunks[list[str]], selected_markers[list[str]])."""
    kws = list(_ADMRUL_ISSUE_KEYWORDS) + list(extra_terms or [])
    head, rest = articles[:_ADMRUL_HEAD_KEEP], articles[_ADMRUL_HEAD_KEEP:]
    def _has_kw(t):
        return any(k in t for k in kws)
    priority = [a for a in rest if _has_kw(a[1])]
    others = [a for a in rest if not _has_kw(a[1])]
    chunks, markers = [], []
    for marker, atext in head + priority + others:
        if len(chunks) >= cap:
            break
        prefix = (marker + " ") if marker else ""
        for c in chunk_article2(atext, max_chunks=10):
            chunks.append(prefix + c)
            if marker and marker not in markers:
                markers.append(marker)
            if len(chunks) >= cap:
                break
    return chunks, markers


def _fetch_admrul(oc, name, admrul_id, session=None):
    """규정명으로 admrul 검색 → 행정규칙ID 매칭 → LID → 본문(조문내용 blob).
    반환: (resolved_name, kind, lid, blob) — 실패 시 ("", "", "", "")."""
    import requests
    getter = session or requests
    try:
        r = getter.get(
            "http://www.law.go.kr/DRF/lawSearch.do",
            params={"OC": oc, "target": "admrul", "type": "JSON",
                    "query": name, "display": 20},
            headers={"User-Agent": _LAW_UA}, timeout=30,
        )
        items = r.json().get("AdmRulSearch", {}).get("admrul", [])
    except Exception:
        return "", "", "", ""
    if isinstance(items, dict):
        items = [items]
    match = [it for it in items if str(it.get("행정규칙ID", "")) == str(admrul_id)]
    if not match:
        return "", "", "", ""
    it = match[0]
    lid = str(it.get("행정규칙일련번호", "")).strip()
    kind = str(it.get("행정규칙종류", "")).strip() or "행정규칙"   # 고시/훈령/예규
    resolved = str(it.get("행정규칙명", name)).strip() or name
    try:
        b = getter.get(
            "http://www.law.go.kr/DRF/lawService.do",
            params={"OC": oc, "target": "admrul", "ID": lid, "type": "JSON"},
            headers={"User-Agent": _LAW_UA}, timeout=30,
        )
        root = b.json().get("AdmRulService", {})
    except Exception:
        return "", "", "", ""
    return resolved, kind, lid, root.get("조문내용", "")


def add_admrul(oc, regs_path=ADMRUL_REGS_PATH, cards_path=CARDS_PATH, max_chunks=3000):
    """10.12: 감독규정(행정규칙)을 쟁점 선별 딥 카드로 증분 편입(전량 재인코딩 금지).

    add_laws와 동일한 증분 인프라(신규 카드만 로컬 인코딩 → .npy append → cache_key
    재계산 → 새 해시명 rename)를 재사용한다. 카드는 card_source='admrul' + 행정규칙ID·LID·
    선별 메타를 담는다(mst 아님). 가드: 총 신규 청크 > max_chunks면 인코딩 전 중단(대량은 Colab)."""
    import requests, glob
    try:
        import numpy as np
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit("[오류] pip install sentence-transformers")

    if not os.path.exists(regs_path):
        sys.exit(f"[오류] {regs_path} 없음 — 편입 대상 목록 필요")
    with open(regs_path, encoding="utf-8") as f:
        regs = json.load(f)
    if not os.path.exists(cards_path):
        sys.exit(f"[오류] {cards_path} 없음 — 먼저 collect_cards 실행")
    with open(cards_path, encoding="utf-8") as f:
        cards = json.load(f)
    existing = {str(c.get("admrul_id", "")) for c in cards
                if c.get("card_source") == "admrul" and c.get("admrul_id")}

    # 쟁점 선별 확장어: 앵커 시드 트리거 어휘(참조 법령 맵 유래)로 일관성 보강
    try:
        extra_terms = sorted({t for trigs, _ in _load_anchors() for t in trigs})
    except Exception:
        extra_terms = []

    base_dir = os.path.dirname(DATA_DIR)   # src/router (enrichment 기준 동일)
    enrichment = _build_enrichment(base_dir)
    session = requests.Session()
    new_cards, total_new_chunks = [], 0
    for reg in regs:
        name, rid, cap = reg.get("name", ""), str(reg.get("admrul_id", "")), int(reg.get("cap", 120))
        if rid in existing:
            print(f"  [스킵] {name[:28]} (행정규칙ID={rid}): 이미 편입됨(멱등)")
            continue
        rname, kind, lid, blob = _fetch_admrul(oc, name, rid, session)
        if not rname or not blob:
            print(f"  [건너뜀] {name[:28]}: admrul 조회 실패", file=sys.stderr)
            time.sleep(0.3)
            continue
        arts = _split_admrul_articles(blob)
        if not arts:
            print(f"  [건너뜀] {name[:28]}: 조문 분할 실패", file=sys.stderr)
            continue
        chunks, markers = _select_admrul_chunks(arts, cap, extra_terms=extra_terms)
        art1 = arts[0][1][:300]
        enrich = enrichment.get(rname, {})
        new_cards.append({
            "id": rid,
            "law_name": rname,
            "law_type": kind,
            "mst": "",
            "law_id": "",
            "admrul_id": rid,
            "lid": lid,
            "card_source": "admrul",
            "article1_text": art1,
            "article2_chunks": chunks,
            "legal_terms": [],
            "domain_phrases": [],
            "candidate_articles": enrich.get("candidate_articles", []),
            "source_refs": enrich.get("source_refs", []) or ["admrul:법제처"],
            "selected_articles": markers,
            "selection_note": "선별 편입(쟁점 조문 우선, 전 조문 아님)",
            "article_count_total": len(arts),
            "chunks_selected": len(chunks),
            "collect_status": "ok",
            "card_depth": "deep",
        })
        total_new_chunks += len(chunks)
        print(f"  [추가] {rname[:30]} ({kind}) 조문 {len(arts)} → 선별청크 {len(chunks)}/cap{cap}")
        time.sleep(0.3)

    if not new_cards:
        print("[완료] 추가할 신규 감독규정 없음(모두 이미 편입 또는 조회 실패)")
        return

    # ── 가드: 총 신규 청크가 상한 초과면 인코딩 전 중단(대량은 Colab) ──
    if total_new_chunks > max_chunks:
        sys.exit(f"[중단] 신규 청크 {total_new_chunks} > 상한 {max_chunks} — "
                 f"Colab 전량/증분 인코딩으로 처리하세요(로컬 인코딩 취소).")

    # ── 옛 cache_key(기존 article1 .npy) 확인 ──
    slug = CARDS_MODEL.replace("/", "__").replace("-", "_")
    a1_glob = glob.glob(os.path.join(DATA_DIR, f"emb_cards_article1_{slug}_*.npy"))
    if not a1_glob:
        sys.exit("[오류] 기존 article1 임베딩 .npy 없음 — 증분 불가(Colab 전량 인코딩 필요)")
    old_key = os.path.basename(a1_glob[0]).rsplit("_", 1)[-1][:-4]
    old_index_path = os.path.join(DATA_DIR, f"emb_cards_article2_index_{old_key}.json")
    if not os.path.exists(old_index_path):
        sys.exit(f"[오류] 기존 article2 index 없음: {old_index_path}")
    with open(old_index_path, encoding="utf-8") as f:
        old_index = json.load(f)

    combined_cards = cards + new_cards
    new_key = cards_cache_key(combined_cards)

    # ── 필드별 인덱싱 텍스트(기존 인코딩 규약과 동일: _card_field_texts) ──
    a1_new_texts = [_card_field_texts(c)[0] for c in new_cards]
    a2_offset = old_index[-1][1] if old_index else 0
    a2_new_texts, a2_new_index = [], []
    for c in new_cards:
        _, a2, _, _ = _card_field_texts(c)
        start = a2_offset
        a2_new_texts.extend(a2)
        a2_offset += len(a2)
        a2_new_index.append([start, a2_offset])

    print(f"  신규 {len(new_cards)}건 로컬 인코딩(ko-sroberta) — "
          f"article1 {len(a1_new_texts)}행, article2 {len(a2_new_texts)}행", file=sys.stderr)
    model = SentenceTransformer(CARDS_MODEL)
    _append_field_embeddings("article1", a1_new_texts, slug, old_key, new_key, model, np)
    _append_field_embeddings("article2", a2_new_texts, slug, old_key, new_key, model, np)

    new_index = old_index + a2_new_index
    new_index_path = os.path.join(DATA_DIR, f"emb_cards_article2_index_{new_key}.json")
    _save_json(new_index, new_index_path)
    if os.path.abspath(new_index_path) != os.path.abspath(old_index_path) \
            and os.path.exists(old_index_path):
        os.remove(old_index_path)

    _save_json(combined_cards, cards_path)
    print(f"[완료] 감독규정 {len(new_cards)}건 딥 편입(선별 총 {total_new_chunks}청크) → "
          f"카드 총 {len(combined_cards)}건")
    print(f"  cache_key: {old_key} → {new_key} (.npy·index 파일명 갱신, 옛 키 제거)")


def _find_dev_data_dir():
    """law-router/data/ 를 프로젝트 내에서 탐색 — dev 영역(gitignored, Colab 업로드용).
    DATA_DIR의 상위를 위로 탐색해 찾으면 반환, 없으면 DATA_DIR로 폴백한다."""
    d = os.path.dirname(DATA_DIR)
    for _ in range(5):
        candidate = os.path.join(d, "law-router", "data")
        if os.path.isdir(candidate):
            return candidate
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return DATA_DIR


def add_admrul_full(oc, regs_path=ADMRUL_REGS_PATH, cards_path=CARDS_PATH, out_path=None):
    """Phase 11.1: 감독규정 6건 full 수집 → Colab 인코딩 입력 파일 생성.

    cap 선별 없이 전 조문을 청킹하고, law_cards.json 기편입 청크(card_source='admrul')를
    제외한 신규 청크를 JSON으로 출력한다. sentence-transformers 로드·law_cards.json 수정 없음.
    기존 add_admrul 쟁점 선별 경로는 완전 보존(회귀 없음).

    이름 검색 실패 시 기존 카드의 캐시 lid로 직접 재시도(폴백).
    출력: law-router/data/admrul_full_chunks.json (Colab 업로드용 dev 영역)
    포함 필드: text / law_name / admrul_id / lid / law_type / article_marker
    """
    import requests

    if not os.path.exists(regs_path):
        sys.exit(f"[오류] {regs_path} 없음 — 편입 대상 목록 필요")
    with open(regs_path, encoding="utf-8") as f:
        regs = json.load(f)
    if not os.path.exists(cards_path):
        sys.exit(f"[오류] {cards_path} 없음 — 먼저 collect_cards 실행")
    with open(cards_path, encoding="utf-8") as f:
        cards = json.load(f)

    # 기편입 청크 인덱스 + 캐시 lid/메타 (폴백 직접 조회용)
    existing_by_rid = {}
    cached_meta = {}   # rid -> {lid, law_name, law_type}
    for c in cards:
        if c.get("card_source") == "admrul":
            rid = str(c.get("admrul_id", ""))
            existing_by_rid[rid] = set(c.get("article2_chunks", []))
            cached_meta[rid] = {
                "lid": str(c.get("lid", "")),
                "law_name": c.get("law_name", ""),
                "law_type": c.get("law_type", "행정규칙"),
            }

    # 출력 경로: law-router/data/ (dev 영역, gitignored — Colab 업로드용)
    if out_path is None:
        dev_dir = _find_dev_data_dir()
        out_path = os.path.join(dev_dir, "admrul_full_chunks.json")

    session = requests.Session()
    all_new_records = []
    report_rows = []
    total_full = total_existing_matched = total_new = 0
    total_existing = 0   # law_cards.json 기편입 청크 총수(실측, 계획상 764)
    failed_regs = []

    for reg in regs:
        name = reg.get("name", "")
        rid = str(reg.get("admrul_id", ""))
        print(f"  [수집] {name[:38]} (admrul_id={rid}) ...", flush=True)
        rname, kind, lid, blob = _fetch_admrul(oc, name, rid, session)

        # 이름 검색 실패 시 캐시 lid로 직접 재시도
        if not rname or not blob:
            meta = cached_meta.get(rid, {})
            cached_lid = meta.get("lid", "")
            if cached_lid:
                print(f"    [폴백] 캐시 lid={cached_lid}로 직접 재시도...", flush=True)
                try:
                    b = session.get(
                        "http://www.law.go.kr/DRF/lawService.do",
                        params={"OC": oc, "target": "admrul",
                                "ID": cached_lid, "type": "JSON"},
                        headers={"User-Agent": _LAW_UA}, timeout=30,
                    )
                    root = b.json().get("AdmRulService", {})
                    blob2 = root.get("조문내용", "")
                    if blob2:
                        rname = meta.get("law_name", name)
                        kind = meta.get("law_type", "행정규칙")
                        lid = cached_lid
                        blob = blob2
                except Exception:
                    pass

        if not rname or not blob:
            print(f"  [건너뜀] {name[:38]}: admrul 조회 실패(폴백도 실패)", file=sys.stderr)
            failed_regs.append(name)
            time.sleep(0.3)
            continue

        arts = _split_admrul_articles(blob)
        if not arts:
            print(f"  [건너뜀] {name[:38]}: 조문 분할 실패", file=sys.stderr)
            failed_regs.append(name)
            continue

        # 전 조문 → 전 청크 (cap 없음, 기존 선별 경로와 동일한 marker+chunk_article2 규약)
        full_chunks = []   # (marker, chunk_text_with_prefix)
        for marker, atext in arts:
            prefix = (marker + " ") if marker else ""
            for c in chunk_article2(atext, max_chunks=10):
                full_chunks.append((marker, prefix + c))

        existing_set = existing_by_rid.get(rid, set())
        existing_cnt = len(existing_set)
        full_cnt = len(full_chunks)

        new_records = [
            {
                "text": chunk_text,
                "law_name": rname,
                "admrul_id": rid,
                "lid": lid,
                "law_type": kind,
                "article_marker": marker,
            }
            for marker, chunk_text in full_chunks
            if chunk_text not in existing_set
        ]
        new_cnt = len(new_records)
        matched_cnt = full_cnt - new_cnt   # 현 full 응답에서 기편입과 일치한 수

        report_rows.append({"name": name, "admrul_id": rid,
                             "full": full_cnt, "existing": existing_cnt,
                             "matched": matched_cnt, "new": new_cnt})
        all_new_records.extend(new_records)
        total_full += full_cnt
        total_existing_matched += matched_cnt
        total_existing += existing_cnt
        total_new += new_cnt
        print(f"    → 전체 {full_cnt}청크 / 기편입일치 {matched_cnt} / 신규 {new_cnt}")
        time.sleep(0.2)

    # 검증 1: new + matched = full (set 제외 논리에 의해 항상 성립해야 함 — 분할 항등식)
    if total_new + total_existing_matched != total_full:
        print(f"[오류] 내부 검증 실패: new({total_new}) + matched({total_existing_matched})"
              f" ≠ full({total_full})", file=sys.stderr)
    else:
        print(f"\n[검증 OK] new({total_new}) + matched({total_existing_matched})"
              f" = full({total_full})")

    # 검증 2(DoD): 신규 = full − 기편입. matched == existing(실측 총수)일 때만 성립.
    #   matched < existing 이면 기편입 청크 일부가 현 full 응답에 없음(원문 개정 등 드리프트).
    expected_new = total_full - total_existing
    if total_existing_matched != total_existing:
        drift = total_existing - total_existing_matched
        print(f"[주의] 기편입 청크 {drift}개가 현 full 응답에 없음 — 원문 개정 가능성. "
              f"기편입(카드 실측)={total_existing}, full일치={total_existing_matched}",
              file=sys.stderr)
    if total_new == expected_new:
        print(f"[검증 OK · DoD] 신규({total_new}) = full({total_full}) − 기편입({total_existing})")
    else:
        print(f"[주의 · DoD] 신규({total_new}) ≠ full({total_full}) − 기편입({total_existing})"
              f"={expected_new} (드리프트 {total_existing - total_existing_matched}개 반영)",
              file=sys.stderr)

    if failed_regs:
        print(f"[주의] 수집 실패 규정 {len(failed_regs)}건: {failed_regs}", file=sys.stderr)

    output = {
        "description": "Phase 11.1 admrul full chunks — Colab 인코딩 입력",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_full": total_full,
        "total_existing": total_existing,
        "total_existing_matched": total_existing_matched,
        "total_new": total_new,
        "failed_regs": failed_regs,
        "chunks": all_new_records,
    }
    _save_json(output, out_path)

    # 규정별 내역표 (전체 / 기편입=카드실측 / 일치=현 full에서 매칭 / 신규)
    w = 38
    print(f"\n{'규정명':<{w}} {'admrul_id':>10} {'전체':>6} {'기편입':>6} {'일치':>6} {'신규':>6}")
    print("─" * (w + 40))
    for r in report_rows:
        print(f"{r['name']:<{w}} {r['admrul_id']:>10} {r['full']:>6} "
              f"{r['existing']:>6} {r['matched']:>6} {r['new']:>6}")
    if failed_regs:
        for fn in failed_regs:
            print(f"{fn:<{w}} {'':>10} {'실패':>6}")
    print("─" * (w + 40))
    print(f"{'합계':<{w}} {'':>10} {total_full:>6} {total_existing:>6} "
          f"{total_existing_matched:>6} {total_new:>6}")
    print(f"\n[완료] 인코딩 입력 파일: {out_path}")
    sz = os.path.getsize(out_path)
    print(f"  파일 크기: {sz:,}바이트 ({sz/1024/1024:.2f} MB)")
    print(f"  총 신규 청크: {total_new}개 (Phase 11.4 Colab 인코딩 입력)")


# ──────────────────────────────────────────────────────────────────────
# 11.2 인접법 딥 승격 — 일반 법률(target=law) 전 조문 full 수집 → Colab 인코딩 입력
# ──────────────────────────────────────────────────────────────────────
# 대상 목록·선정 근거는 data/adjacent_deep_laws.json (adopted[]/excluded[]). 인접법은
# admrul(행정규칙)이 아니라 일반 '법률'이라 _fetch_full_articles(target=law, MST)로 수집한다.
# 감독규정(11.1 add_admrul_full)과 달리 쟁점 선별·cap 없이 전 조문을 청킹한다(인접법은
# 유사수신법 등 짧은 단행법이라 full이 수십 청크에 그침). 인코딩·임베딩은 하지 않는다
# (Colab 전제) — 신규 청크를 JSON으로 출력해 11.1 admrul_full_chunks.json과 같은 Colab
# 인코딩 배치에 합쳐 넣는다. 실제 카드·.npy 통합은 Phase 11.4.
ADJACENT_DEEP_PATH = os.path.join(DATA_DIR, "adjacent_deep_laws.json")


def add_adjacent_full(oc, adjacent_path=ADJACENT_DEEP_PATH, cards_path=CARDS_PATH,
                      out_path=None, key_articles=None):
    """Phase 11.2: 인접법(adopted) 전 조문 full 수집 → Colab 인코딩 입력 파일 생성.

    adjacent_deep_laws.json의 adopted[]를 대상으로 _fetch_full_articles(target=law)로
    전 조문을 청킹한다. 기존 얕은 카드(card_depth=shallow)의 제2조 청크는 접두어 없는
    형식이라, 딥 카드 규약(조문 접두어 '제N조(제목)' 부착)의 full 청크와 문자열이 달라
    전량 신규로 취급된다(딥 승격 = 카드 교체이므로 정상, 통합은 11.4). sentence-transformers
    로드·law_cards.json 수정 없음. 기존 add_laws/collect_cards 딥 경로 완전 보존(회귀 없음).

    출력: law-router/data/adjacent_full_chunks.json (dev 영역, gitignored — Colab 업로드용)
    포함 필드: text / law_name / mst / law_id / law_type / article_marker / card_source
    """
    import requests

    if not os.path.exists(adjacent_path):
        sys.exit(f"[오류] {adjacent_path} 없음 — 편입 대상 목록(adopted) 필요")
    with open(adjacent_path, encoding="utf-8") as f:
        spec = json.load(f)
    adopted = spec.get("adopted", []) if isinstance(spec, dict) else spec
    if not adopted:
        sys.exit(f"[오류] {adjacent_path}에 adopted 항목이 없음")
    if not os.path.exists(cards_path):
        sys.exit(f"[오류] {cards_path} 없음 — 먼저 collect_cards 실행")
    with open(cards_path, encoding="utf-8") as f:
        cards = json.load(f)

    # 기존 카드의 mst별 청크(중복 제외용). 얕은 카드는 제2조 청크(접두어 없음)만 보유.
    existing_by_mst = {}
    depth_by_mst = {}
    for c in cards:
        m = str(c.get("mst", ""))
        if m:
            existing_by_mst.setdefault(m, set()).update(c.get("article2_chunks", []))
            depth_by_mst[m] = c.get("card_depth", "shallow")

    # 핵심(금지) 조문 마커 — 청크 존재 검증용(DoD: 핵심 금지 조문 청크 존재 확인).
    # 미지정 시 유사수신법 기준 기본값(제3조 금지·제4조 표시광고 금지).
    key_articles = key_articles or ["제3조", "제4조"]

    if out_path is None:
        dev_dir = _find_dev_data_dir()
        out_path = os.path.join(dev_dir, "adjacent_full_chunks.json")

    session = requests.Session()
    all_new_records = []
    report_rows = []
    total_full = total_existing_matched = total_new = 0
    failed_laws = []
    key_hits = {}   # law_name -> set(마커) 발견된 핵심 조문

    for law in adopted:
        name = law.get("name", "")
        mst = str(law.get("mst", "")).strip()
        law_id = str(law.get("lawId", law.get("law_id", ""))).strip()
        law_type = law.get("type", "법률")
        if not mst:
            print(f"  [건너뜀] {name[:34]}: mst 없음", file=sys.stderr)
            failed_laws.append(name)
            continue
        print(f"  [수집] {name[:38]} (mst={mst}) ...", flush=True)
        try:
            full_chunks = _fetch_full_articles(oc, mst, session, max_chunks=300)
        except Exception as e:
            print(f"  [건너뜀] {name[:38]}: 조회 실패({type(e).__name__})", file=sys.stderr)
            failed_laws.append(name)
            time.sleep(0.3)
            continue
        if not full_chunks:
            print(f"  [건너뜀] {name[:38]}: 조문 0건", file=sys.stderr)
            failed_laws.append(name)
            continue

        def _marker(ch):
            m = re.match(r'제\d+조(?:의\d+)?', ch)
            return m.group(0) if m else ""

        existing_set = existing_by_mst.get(mst, set())
        new_records = [
            {
                "text": ch,
                "law_name": name,
                "mst": mst,
                "law_id": law_id,
                "law_type": law_type,
                "article_marker": _marker(ch),
                "card_source": "adjacent_law",
            }
            for ch in full_chunks
            if ch not in existing_set
        ]
        full_cnt = len(full_chunks)
        new_cnt = len(new_records)
        matched_cnt = full_cnt - new_cnt

        # 핵심 금지 조문 청크 존재 확인 (청크는 '제N조(제목) ...' 접두어 규약)
        markers_present = {_marker(ch) for ch in full_chunks}
        found = {ka for ka in key_articles if ka in markers_present}
        key_hits[name] = found

        report_rows.append({"name": name, "mst": mst, "full": full_cnt,
                            "existing": len(existing_set), "matched": matched_cnt,
                            "new": new_cnt, "depth": depth_by_mst.get(mst, "—"),
                            "key": "".join(sorted(found)) or "없음"})
        all_new_records.extend(new_records)
        total_full += full_cnt
        total_existing_matched += matched_cnt
        total_new += new_cnt
        print(f"    → 전체 {full_cnt}청크 / 기존일치 {matched_cnt} / 신규 {new_cnt} "
              f"/ 핵심조문 {''.join(sorted(found)) or '없음'}")
        time.sleep(0.2)

    # 검증 1: new + matched = full (분할 항등식)
    if total_new + total_existing_matched != total_full:
        print(f"[오류] 내부 검증 실패: new({total_new}) + matched({total_existing_matched})"
              f" ≠ full({total_full})", file=sys.stderr)
    else:
        print(f"\n[검증 OK] new({total_new}) + matched({total_existing_matched})"
              f" = full({total_full})")

    # 검증 2(DoD): 채택 법령 전부에 핵심 금지 조문 청크 존재
    missing_key = [n for n, f in key_hits.items() if not f]
    if missing_key:
        print(f"[주의 · DoD] 핵심 금지 조문 청크 누락 법령: {missing_key} "
              f"(기대 마커 {key_articles})", file=sys.stderr)
    else:
        print(f"[검증 OK · DoD] 채택 {len(key_hits)}건 전부 핵심 금지 조문 청크 존재")

    if failed_laws:
        print(f"[주의] 수집 실패 법령 {len(failed_laws)}건: {failed_laws}", file=sys.stderr)

    output = {
        "description": "Phase 11.2 adjacent law full chunks — Colab 인코딩 입력"
                       "(11.1 admrul_full_chunks.json과 같은 배치에 합침)",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_full": total_full,
        "total_new": total_new,
        "failed_laws": failed_laws,
        "chunks": all_new_records,
    }
    _save_json(output, out_path)

    w = 34
    print(f"\n{'법령명':<{w}} {'mst':>8} {'전체':>6} {'기존':>6} {'신규':>6} "
          f"{'현depth':>7} {'핵심조문':>8}")
    print("─" * (w + 46))
    for r in report_rows:
        print(f"{r['name']:<{w}} {r['mst']:>8} {r['full']:>6} "
              f"{r['existing']:>6} {r['new']:>6} {r['depth']:>7} {r['key']:>8}")
    print("─" * (w + 46))
    print(f"{'합계':<{w}} {'':>8} {total_full:>6} {'':>6} {total_new:>6}")
    print(f"\n[완료] 인접법 인코딩 입력 파일: {out_path}")
    sz = os.path.getsize(out_path)
    print(f"  파일 크기: {sz:,}바이트 ({sz/1024/1024:.2f} MB)")
    print(f"  총 신규 청크: {total_new}개 (Phase 11.4 Colab 인코딩 입력 — admrul과 같은 배치)")

    # ── 통합: admrul_full_chunks.json + 인접법 → 단일 Colab 인코딩 입력 ──
    _merge_phase11_encode_input(all_new_records, out_dir=os.path.dirname(out_path))


def _merge_phase11_encode_input(adjacent_records, out_dir):
    """Phase 11.2: admrul full 청크(11.1) + 인접법 full 청크(11.2)를 단일 Colab
    인코딩 입력(phase11_encode_input.json)으로 병합. 개별 파일은 유지한다.
    스키마 통일: 공통(text·law_name·law_type·article_marker·card_source) + 출처별 메타
    (admrul: admrul_id·lid / 법령: mst·law_id). 합계 = admrul + 인접 검증."""
    admrul_path = os.path.join(out_dir, "admrul_full_chunks.json")
    admrul_records = []
    if os.path.exists(admrul_path):
        with open(admrul_path, encoding="utf-8") as f:
            admrul_records = json.load(f).get("chunks", [])
        # card_source 판별자 부여(admrul 개별 파일에는 없음 — 원본 미변경, 병합본에만)
        admrul_records = [{**r, "card_source": r.get("card_source", "admrul")}
                          for r in admrul_records]
    else:
        print(f"[주의] {admrul_path} 없음 — 인접법 단독으로 인코딩 입력 생성"
              f"(11.1 collect_admrul_full 선행 권장)", file=sys.stderr)

    merged = admrul_records + list(adjacent_records)
    n_admrul, n_adjacent, n_total = len(admrul_records), len(adjacent_records), len(merged)

    out_path = os.path.join(out_dir, "phase11_encode_input.json")
    output = {
        "description": "Phase 11 통합 Colab 인코딩 입력 — 감독규정 full(11.1) + 인접법 full(11.2)",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total": n_total,
        "total_admrul": n_admrul,
        "total_adjacent": n_adjacent,
        "sources": ["admrul_full_chunks.json", "adjacent_full_chunks.json"],
        "chunks": merged,
    }
    _save_json(output, out_path)

    # 합계 검증(DoD): total == admrul + 인접
    if n_total == n_admrul + n_adjacent:
        print(f"[검증 OK · 통합] 합계 {n_total} = admrul {n_admrul} + 인접 {n_adjacent}")
    else:
        print(f"[오류 · 통합] 합계 {n_total} ≠ admrul {n_admrul} + 인접 {n_adjacent}",
              file=sys.stderr)
    sz = os.path.getsize(out_path)
    print(f"[완료] 통합 인코딩 입력 파일: {out_path} "
          f"({sz:,}바이트, {sz/1024/1024:.2f} MB, {n_total}청크)")


def integrate_phase11(input_path=None, emb_path=None, cards_path=CARDS_PATH):
    """Phase 11.4: Colab 인코딩 산출물을 카드 RAG에 통합(재임베딩 금지 — 배열 수술만).

    입력: phase11_encode_input.json(청크 목록 — 배열 순서가 임베딩 행 순서와 1:1) +
    emb_phase11_new_chunks_f16.npy(같은 순서 N×768 float16 정규화, Colab 산출).
    신규 청크를 **기존 카드에 append**한다: admrul 청크→기존 admrul 카드(card_source=
    'admrul'+행정규칙ID·LID 규약 유지, 선별→full 승격), 인접법 청크→기존 법령 카드
    (shallow→deep 승격, 얕은 청크 유지). 신규 카드를 만들지 않으므로 article1 임베딩은
    내용 불변(파일명만 새 키로 rename).

    article2 행렬은 '카드 순서 × 카드 내 청크 순서' 평탄화 규약이라 카드 중간에 청크가
    붙으면 행 재배열이 필요하다 → 옛 행렬 슬라이스 + 신규 행을 카드 순서대로
    np.concatenate(순수 배열 수술 — sentence-transformers 로드·인코딩 없음).
    cache_key 재계산 → .npy/index를 새 해시명으로 저장, 옛 키 파일 제거(add_laws 규약).

    드리프트 메모(11.1 실측): 기편입 760청크 중 757만 현 full 응답과 일치(3건 원문 개정
    드리프트). 11.1이 matched 목록을 저장하지 않아 로컬 데이터만으로 3건의 정확한 식별은
    불가하며, 개정 후 최신 텍스트는 full−기편입 차집합 규칙상 **신규 청크에 이미 포함**돼
    이번 통합으로 편입된다. 옛 3청크는 삭제 금지 규약(append만)에 따라 유지 — 라우팅은
    카드 단위 max 점수라 같은 카드의 최신 청크가 함께 있어 낡은 텍스트가 최종 답변으로
    새지 않는다(원문 확정은 5단계 API·MCP 폴백이 담당)."""
    import glob
    try:
        import numpy as np
    except ImportError:
        sys.exit("[오류] pip install numpy")

    # ── 입력 경로(기본: law-router/data — Colab 산출물 수령 위치) ──
    dev_dir = _find_dev_data_dir()
    if input_path is None:
        input_path = os.path.join(dev_dir, "phase11_encode_input.json")
    if emb_path is None:
        emb_path = os.path.join(dev_dir, "emb_phase11_new_chunks_f16.npy")
    for p in (input_path, emb_path, cards_path):
        if not os.path.exists(p):
            sys.exit(f"[오류] 입력 파일 없음: {p}")

    with open(input_path, encoding="utf-8") as f:
        enc = json.load(f)
    chunks = enc.get("chunks", [])
    new_emb = np.load(emb_path)
    if len(chunks) != new_emb.shape[0]:
        sys.exit(f"[오류] 청크 수({len(chunks)}) ≠ 임베딩 행수({new_emb.shape[0]}) — "
                 f"입력 json과 .npy가 같은 배치인지 확인")

    with open(cards_path, encoding="utf-8") as f:
        cards = json.load(f)

    # ── 옛 cache_key·행렬·index 로드(add_laws 규약 재사용) ──
    slug = CARDS_MODEL.replace("/", "__").replace("-", "_")
    a1_glob = glob.glob(os.path.join(DATA_DIR, f"emb_cards_article1_{slug}_*.npy"))
    if not a1_glob:
        sys.exit("[오류] 기존 article1 임베딩 .npy 없음 — 통합 불가(Colab 전량 인코딩 필요)")
    old_key = os.path.basename(a1_glob[0]).rsplit("_", 1)[-1][:-4]
    old_a1_path = a1_glob[0]
    old_a2_path = os.path.join(DATA_DIR, f"emb_cards_article2_{slug}_{old_key}.npy")
    old_index_path = os.path.join(DATA_DIR, f"emb_cards_article2_index_{old_key}.json")
    for p in (old_a2_path, old_index_path):
        if not os.path.exists(p):
            sys.exit(f"[오류] 기존 산출물 없음: {p}")
    old_a2 = np.load(old_a2_path)
    with open(old_index_path, encoding="utf-8") as f:
        old_index = json.load(f)
    if new_emb.shape[1] != old_a2.shape[1]:
        sys.exit(f"[오류] 임베딩 차원 불일치: 신규 {new_emb.shape[1]} ≠ 기존 {old_a2.shape[1]}")
    if len(old_index) != len(cards):
        sys.exit(f"[오류] index 엔트리({len(old_index)}) ≠ 카드 수({len(cards)})")
    if old_index[-1][1] != old_a2.shape[0]:
        sys.exit(f"[오류] index 마지막 end({old_index[-1][1]}) ≠ 행렬 행수({old_a2.shape[0]})")
    # index-카드 정합(카드별 비어있지 않은 청크 수 == index 폭) — 평탄화 규약 사전 검증
    for i, c in enumerate(cards):
        n_ch = sum(1 for ch in c.get("article2_chunks", []) if ch)
        if old_index[i][1] - old_index[i][0] != n_ch:
            sys.exit(f"[오류] 카드 #{i}({c.get('law_name','')[:20]}) index 폭 불일치")

    # ── 대상 카드 매핑(admrul_id / mst) ──
    by_rid = {str(c.get("admrul_id", "")): i for i, c in enumerate(cards)
              if c.get("card_source") == "admrul" and c.get("admrul_id")}
    by_mst = {str(c.get("mst", "")): i for i, c in enumerate(cards) if c.get("mst")}

    # ── 청크→카드 배정(입력 순서 유지, 멱등: 이미 있는 텍스트는 행과 함께 스킵) ──
    appended_rows = {}    # card_idx -> [행 번호(new_emb), ...]
    per_card_before = {}  # card_idx -> 통합 전 청크 수
    n_skip = 0
    for j, rec in enumerate(chunks):
        src = rec.get("card_source", "")
        if src == "admrul":
            i = by_rid.get(str(rec.get("admrul_id", "")))
        else:
            i = by_mst.get(str(rec.get("mst", "")))
        if i is None:
            sys.exit(f"[오류] 청크 #{j} 대상 카드 없음({src}, "
                     f"{rec.get('law_name','')[:24]}) — 신규 카드 생성은 article1 인코딩이 "
                     f"필요해 로컬 통합 불가(재임베딩 금지)")
        card = cards[i]
        if i not in per_card_before:
            per_card_before[i] = len(card.get("article2_chunks", []))
        text = rec.get("text", "")
        if not text or text in card["article2_chunks"]:
            n_skip += 1
            continue
        card["article2_chunks"].append(text)
        appended_rows.setdefault(i, []).append(j)

    total_appended = sum(len(v) for v in appended_rows.values())
    if total_appended == 0:
        print(f"[완료] 신규 0건 — 이미 통합됨(멱등, 스킵 {n_skip}건). 파일 변경 없음")
        return

    # ── 카드 메타 갱신(승격 표기) ──
    for i in appended_rows:
        c = cards[i]
        new_markers = [chunks[j].get("article_marker", "") for j in appended_rows[i]]
        if c.get("card_source") == "admrul":
            seen_m = set(c.get("selected_articles", []))
            c["selected_articles"] = c.get("selected_articles", []) + \
                [m for m in dict.fromkeys(new_markers) if m and m not in seen_m]
            c["selection_note"] = "full 편입(Phase 11.4 — 선별→전 조문, Colab 인코딩 통합)"
            c["chunks_selected"] = len(c["article2_chunks"])
        else:
            c["card_depth"] = "deep"
            c["selection_note"] = ("full 편입(Phase 11.4 인접법 딥 승격 — "
                                   "기존 얕은 청크 유지+전 조문 append)")

    # ── article2 행렬 재조립(배열 수술: 옛 슬라이스 + 신규 행, 카드 순서) ──
    dtype = old_a2.dtype              # 동봉 규약: float16 유지(제출물 크기)
    pieces = []
    for i in range(len(cards)):
        s, e = old_index[i]
        if e > s:
            pieces.append(old_a2[s:e])
        rows = appended_rows.get(i)
        if rows:
            pieces.append(new_emb[rows].astype(dtype))
    combined = np.concatenate(pieces, axis=0).astype(dtype)

    # ── 신규 cache_key·index(카드에서 재계산 — 행렬과 정합 검증) ──
    new_key = cards_cache_key(cards)
    new_index, flat = [], 0
    for c in cards:
        n_ch = sum(1 for ch in c.get("article2_chunks", []) if ch)
        new_index.append([flat, flat + n_ch])
        flat += n_ch
    if flat != combined.shape[0]:
        sys.exit(f"[오류] 재조립 검증 실패: index 총행({flat}) ≠ 행렬({combined.shape[0]})")
    if combined.shape[0] != old_a2.shape[0] + total_appended:
        sys.exit(f"[오류] 행수 검증 실패: {combined.shape[0]} ≠ "
                 f"{old_a2.shape[0]}+{total_appended}")

    # ── 저장: article2 새 키 저장→옛 키 제거 / article1 내용 불변 rename / index / 카드 ──
    new_a2_path = os.path.join(DATA_DIR, f"emb_cards_article2_{slug}_{new_key}.npy")
    np.save(new_a2_path, combined)
    if os.path.abspath(new_a2_path) != os.path.abspath(old_a2_path):
        os.remove(old_a2_path)
    new_a1_path = os.path.join(DATA_DIR, f"emb_cards_article1_{slug}_{new_key}.npy")
    if os.path.abspath(new_a1_path) != os.path.abspath(old_a1_path):
        os.rename(old_a1_path, new_a1_path)
    new_index_path = os.path.join(DATA_DIR, f"emb_cards_article2_index_{new_key}.json")
    _save_json(new_index, new_index_path)
    if os.path.abspath(new_index_path) != os.path.abspath(old_index_path) \
            and os.path.exists(old_index_path):
        os.remove(old_index_path)
    _save_json(cards, cards_path)

    # ── 요약 ──
    w = 34
    print(f"\n{'카드(법령/규정)':<{w}} {'전':>7} {'후':>7} {'신규':>6}")
    print("─" * (w + 24))
    for i in sorted(appended_rows):
        c = cards[i]
        before = per_card_before[i]
        print(f"{c.get('law_name','')[:w]:<{w}} {before:>7} "
              f"{len(c['article2_chunks']):>7} {len(appended_rows[i]):>6}")
    print("─" * (w + 24))
    print(f"[완료] 신규 {total_appended}행 통합(스킵 {n_skip}) → "
          f"article2 {old_a2.shape[0]} → {combined.shape[0]}행 (dtype {dtype})")
    print(f"  cache_key: {old_key} → {new_key} (.npy·index 파일명 갱신, 옛 키 제거)")


# ──────────────────────────────────────────────────────────────────────
# 11.5 편입 제거 — remove_laws (배열 수술만: 모델 로드·재인코딩·네트워크 없음)
# ──────────────────────────────────────────────────────────────────────

def remove_laws(id_list, cards_path=CARDS_PATH):
    """Phase 11.5: 편입 제거(폐지·개정 대응) — 카드 삭제 + 임베딩 .npy 해당 행 삭제 +
    article2 index·cache_key 갱신. 재임베딩 없는 배열 수술(로컬, GPU·모델 로드·네트워크 불요).

    식별자: 법령 카드는 mst, 행정규칙 카드는 admrul_id 또는 LID, 공통으로 카드 id —
    문자열 완전일치. 미수록 식별자는 경고 후 스킵(멱등).
    **갱신(개정 반영) = remove_laws + add_laws/add_admrul 재수집 조합** — 제거 후 같은
    법령을 다시 편입하면 최신 원문으로 갱신된다(판정 안전장치는 실시간 원문 확정이 담당).
    """
    import glob
    try:
        import numpy as np
    except ImportError:
        sys.exit("[오류] pip install numpy")

    if not os.path.exists(cards_path):
        sys.exit(f"[오류] {cards_path} 없음 — 제거할 카드가 없습니다")
    with open(cards_path, encoding="utf-8") as f:
        cards = json.load(f)

    # ── 대상 식별(멱등: 미수록 식별자는 경고 후 스킵) ──
    targets = {t.strip() for t in id_list if t and t.strip()}
    if not targets:
        sys.exit("[오류] 제거할 식별자가 없습니다 (--mst-list ID1,ID2,...)")
    removed_idx, matched_ids = [], set()
    for i, c in enumerate(cards):
        ids = {str(c.get("mst") or ""), str(c.get("admrul_id") or ""),
               str(c.get("lid") or ""), str(c.get("id") or "")} - {""}
        hit = ids & targets
        if hit:
            removed_idx.append(i)
            matched_ids |= hit
    for t in sorted(targets - matched_ids):
        print(f"  [스킵] {t}: 수록된 카드 없음(멱등)")
    if not removed_idx:
        print("[완료] 제거할 카드 없음 — 변경 없음")
        return
    if len(removed_idx) >= len(cards):
        sys.exit("[중단] 전체 카드 제거 요청 — 코퍼스가 비게 되므로 거부")

    # ── 기존 임베딩 산출물 로드(add_laws 파일명 규약) ──
    slug = CARDS_MODEL.replace("/", "__").replace("-", "_")
    a1_glob = glob.glob(os.path.join(DATA_DIR, f"emb_cards_article1_{slug}_*.npy"))
    if not a1_glob:
        sys.exit("[오류] 기존 article1 임베딩 .npy 없음 — 제거 불가")
    if len(a1_glob) > 1:
        sys.exit(f"[오류] article1 .npy가 {len(a1_glob)}개 — 낡은 키 파일을 정리 후 재실행: "
                 f"{sorted(os.path.basename(p) for p in a1_glob)}")
    old_key = os.path.basename(a1_glob[0]).rsplit("_", 1)[-1][:-4]   # ..._{key}.npy
    old_a1_path = os.path.join(DATA_DIR, f"emb_cards_article1_{slug}_{old_key}.npy")
    old_a2_path = os.path.join(DATA_DIR, f"emb_cards_article2_{slug}_{old_key}.npy")
    old_index_path = os.path.join(DATA_DIR, f"emb_cards_article2_index_{old_key}.json")
    for p in (old_a2_path, old_index_path):
        if not os.path.exists(p):
            sys.exit(f"[오류] 기존 산출물 없음: {p}")
    a1 = np.load(old_a1_path)            # dtype 보존(float16이면 float16 그대로 수술)
    a2 = np.load(old_a2_path)
    with open(old_index_path, encoding="utf-8") as f:
        old_index = json.load(f)

    # ── 정합 검증(행 삭제 오프셋 사고 방지 — 불일치면 수술 전에 중단) ──
    if a1.shape[0] != len(cards):
        sys.exit(f"[오류] article1 행수 {a1.shape[0]} ≠ 카드 수 {len(cards)}")
    if len(old_index) != len(cards):
        sys.exit(f"[오류] article2 index 길이 {len(old_index)} ≠ 카드 수 {len(cards)}")
    pos = 0
    for i, (c, (s, e)) in enumerate(zip(cards, old_index)):
        n_chunks = len(_card_field_texts(c)[1])
        if s != pos or e - s != n_chunks:
            sys.exit(f"[오류] index 불일치 — 카드 #{i} {c.get('law_name', '')[:24]}: "
                     f"span [{s},{e}) vs 기대 [{pos},{pos + n_chunks})")
        pos = e
    if pos != a2.shape[0]:
        sys.exit(f"[오류] article2 행수 {a2.shape[0]} ≠ index 총합 {pos}")

    # ── 배열 수술: 카드 행(article1)·청크 행(article2) 삭제 ──
    removed_set = set(removed_idx)
    keep_cards_mask = np.ones(len(cards), dtype=bool)
    keep_a2_mask = np.ones(a2.shape[0], dtype=bool)
    for i in removed_idx:
        keep_cards_mask[i] = False
        s, e = old_index[i]
        keep_a2_mask[s:e] = False
    new_a1 = a1[keep_cards_mask]
    new_a2 = a2[keep_a2_mask]
    kept_cards = [c for i, c in enumerate(cards) if i not in removed_set]

    # ── 새 index(잔존 카드 순서 누적 재계산)·cache_key ──
    new_index, off = [], 0
    for i in range(len(cards)):
        if i in removed_set:
            continue
        n = old_index[i][1] - old_index[i][0]
        new_index.append([off, off + n])
        off += n
    new_key = cards_cache_key(kept_cards)

    # ── 저장(새 키) → 옛 키 파일 제거(add_laws 규약) ──
    new_a1_path = os.path.join(DATA_DIR, f"emb_cards_article1_{slug}_{new_key}.npy")
    new_a2_path = os.path.join(DATA_DIR, f"emb_cards_article2_{slug}_{new_key}.npy")
    new_index_path = os.path.join(DATA_DIR, f"emb_cards_article2_index_{new_key}.json")
    np.save(new_a1_path, new_a1)
    np.save(new_a2_path, new_a2)
    _save_json(new_index, new_index_path)
    _save_json(kept_cards, cards_path)
    for p_old in (old_a1_path, old_a2_path, old_index_path):
        if os.path.abspath(p_old) not in (os.path.abspath(new_a1_path),
                                          os.path.abspath(new_a2_path),
                                          os.path.abspath(new_index_path)) \
                and os.path.exists(p_old):
            os.remove(p_old)
    # legal/domain 필드 .npy는 현재 미생성(100% 빈 필드)이나 존재 시 같은 카드 행 삭제로 동기
    for field in ("legal", "domain"):
        p_old = os.path.join(DATA_DIR, f"emb_cards_{field}_{slug}_{old_key}.npy")
        if os.path.exists(p_old):
            mat = np.load(p_old)
            np.save(os.path.join(DATA_DIR, f"emb_cards_{field}_{slug}_{new_key}.npy"),
                    mat[keep_cards_mask])
            os.remove(p_old)

    n_chunks_removed = int((~keep_a2_mask).sum())
    print(f"[완료] {len(removed_idx)}건 제거 → 카드 {len(cards)} → {len(kept_cards)}건, "
          f"article2 {a2.shape[0]} → {new_a2.shape[0]}행 "
          f"(청크 {n_chunks_removed}행 삭제, dtype {a2.dtype})")
    for i in removed_idx:
        print(f"  [제거] {cards[i].get('law_name', '')[:38]}")
    print(f"  cache_key: {old_key} → {new_key} (.npy·index 파일명 갱신, 옛 키 제거)")
    print("  갱신(개정 반영) = remove_laws + add_laws/add_admrul 재수집 조합으로 처리하세요.")


def load_cards(path=CARDS_PATH):
    """Phase 7/8 법령 카드(data/law_cards.json) 로드 + 스키마 검증.
    카드는 collect_cards가 자동 생성한다(사람이 직접 쓰지 않는다).
    Phase 8.2부터 card_depth("deep"|"shallow") 필드가 추가됨 — 하위호환(선택 필드)."""
    if not os.path.exists(path):
        sys.exit(f"[오류] 법령 카드 파일 없음: {path} — 먼저 collect_cards 실행")
    with open(path, encoding="utf-8") as f:
        cards = json.load(f)
    required = {
        "id", "law_name", "law_type", "mst", "law_id",
        "article1_text", "article2_chunks", "legal_terms",
        "domain_phrases", "candidate_articles", "source_refs",
    }
    for idx, card in enumerate(cards):
        missing = required - set(card)
        if missing:
            sys.exit(f"[오류] 카드 #{idx} 필수 필드 누락: {', '.join(sorted(missing))}")
    n_deep = sum(1 for c in cards if c.get("card_depth") == "deep")
    if n_deep:
        print(f"  카드 로드: 총 {len(cards)}건 (딥 {n_deep}건, 얕은 {len(cards)-n_deep}건)")
    return cards


def _card_field_texts(card, fold_legal=False):
    """카드의 필드별 인덱싱 텍스트를 반환.
    a1: 법령명+제1조 / a2_chunks: 청크들 / legal / domain (임베딩 규약 정본)."""
    name = card.get("law_name", "")
    a1 = f"{name} {card.get('article1_text', '')}".strip()
    a2 = [c for c in card.get("article2_chunks", []) if c]
    legal_terms = card.get("legal_terms", [])
    legal = f"{name} {' '.join(legal_terms)}".strip() if (legal_terms and not fold_legal) else None
    domain_phrases = card.get("domain_phrases", [])
    domain = f"{name} {' '.join(domain_phrases)}".strip() if domain_phrases else None
    return a1, a2, legal, domain


def _card_index_text(card, fold_legal=False):
    """카드 1장의 전체 인덱싱 텍스트(cache_key 계산용) — 필드 텍스트를 이어붙임."""
    a1, a2, legal, domain = _card_field_texts(card, fold_legal=fold_legal)
    parts = [a1] + a2
    if legal is not None:
        parts.append(legal)
    if domain is not None:
        parts.append(domain)
    return "\n".join(parts)


def cards_cache_key(cards, fold_legal=False):
    """임베딩 캐시 키 = 카드 인덱싱 텍스트 전체 md5[:8].
    제2조 편입/청킹으로 텍스트가 바뀌면 키가 바뀌어 낡은 임베딩 재사용을 막는다
    (법령명 md5 금지 — law-router-rag-plan.md 캐시 무효화 요구)."""
    blob = "\n\n".join(_card_index_text(c, fold_legal=fold_legal) for c in cards)
    return hashlib.md5(blob.encode()).hexdigest()[:8]

# ──────────────────────────────────────────────────────────────────────
# 2. 검색 백엔드: 같은 인터페이스 rank(query, k) → [(index, score), ...]
# ──────────────────────────────────────────────────────────────────────

class TfidfBackend:
    """베이스라인: 문자 n-gram 겹침으로 찾기. '글자가 겹쳐야만' 찾을 수 있다.
    → 임베딩이 정말 나은지 비교할 대조군."""
    name = "tfidf"

    def __init__(self, names):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))
        self.mat = self.vec.fit_transform(names)

    @traceable(name="tfidf_rank")
    def rank(self, query, k):
        from sklearn.metrics.pairwise import cosine_similarity
        sims = cosine_similarity(self.vec.transform([query]), self.mat)[0]
        idx = sims.argsort()[::-1][:k]
        return [(int(i), float(sims[i])) for i in idx]


class E5Backend:
    """임베딩: 문장의 '의미'를 벡터로 바꿔서 찾기. 글자가 하나도 안 겹쳐도 된다.
    모델: intfloat/multilingual-e5-small (~470MB, 무료, 로컬 실행)"""
    name = "e5"
    MODEL = "intfloat/multilingual-e5-small"

    def __init__(self, names, cache_key):
        import numpy as np
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            sys.exit("[오류] pip install sentence-transformers 후 다시 실행하세요.")
        self.np = np
        self.model = SentenceTransformer(self.MODEL)
        cache = os.path.join(DATA_DIR, f"emb_e5_{cache_key}.npy")
        if os.path.exists(cache):
            self.mat = np.load(cache)  # 같은 목록이면 재계산 안 함
        else:
            # e5 계열 규칙: 문서에는 "passage: ", 질문에는 "query: " 접두어
            self.mat = self.model.encode(
                ["passage: " + n for n in names],
                normalize_embeddings=True, batch_size=64, show_progress_bar=True)
            os.makedirs(DATA_DIR, exist_ok=True)
            np.save(cache, self.mat)

    @traceable(name="e5_rank")
    def rank(self, query, k):
        q = self.model.encode(["query: " + query], normalize_embeddings=True)[0]
        sims = self.mat @ q  # 정규화된 벡터의 내적 = 코사인 유사도
        idx = sims.argsort()[::-1][:k]
        return [(int(i), float(sims[i])) for i in idx]


def _load_passage_texts(laws):
    """법령명 + 제1조 목적조문 병합 텍스트 리스트 (laws 순서 유지).
    passages.json 없으면 법령명만. E5PassageBackend와 build_backend의
    passage × 대안모델 조합(--backend e5_passage --model ...)이 공유."""
    passages_path = os.path.join(DATA_DIR, "passages.json")
    passages = {}
    if os.path.exists(passages_path):
        with open(passages_path, encoding="utf-8") as f:
            passages = json.load(f)
        enriched = sum(
            1 for l in laws
            if passages.get(str(l.get("mst", "")), {}).get("jo1"))
        print(f"  → passages.json: {len(passages)}건 수집됨, "
              f"제1조 텍스트 있음 {enriched}/{len(laws)}건")
    else:
        print("  → passages.json 없음 — 법령명만 사용 "
              "(먼저 collect_passages 실행 권장)")

    def text(law):
        jo1 = passages.get(str(law.get("mst", "")), {}).get("jo1", "")
        name = law.get("name", "")
        return f"{name} {jo1}" if jo1 else name

    return [text(l) for l in laws]


class E5PassageBackend:
    """실험 A: 법령명 + 제1조 목적조문 병합 임베딩 (passage 강화).
    data/passages.json 있으면 활용, 없으면 법령명만 사용 (폴백).
    cache_key는 인덱싱 텍스트(법령명+제1조) 기반 해시 — e5와 캐시 구분."""
    name = "e5_passage"
    MODEL = "intfloat/multilingual-e5-small"

    def __init__(self, laws, cache_key):
        import numpy as np
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            sys.exit("[오류] pip install sentence-transformers")
        self.np = np
        self.model = SentenceTransformer(self.MODEL)

        passage_texts = _load_passage_texts(laws)
        # cache_key: 인덱싱 텍스트 기반 해시 (passage가 달라지면 재인코딩)
        pcache_key = hashlib.md5("".join(passage_texts).encode()).hexdigest()[:8]
        cache = os.path.join(DATA_DIR, f"emb_e5passage_{pcache_key}.npy")
        if os.path.exists(cache):
            self.mat = np.load(cache)
        else:
            self.mat = self.model.encode(
                ["passage: " + t for t in passage_texts],
                normalize_embeddings=True, batch_size=64, show_progress_bar=True)
            os.makedirs(DATA_DIR, exist_ok=True)
            np.save(cache, self.mat)

    @traceable(name="e5_passage_rank")
    def rank(self, query, k):
        q = self.model.encode(["query: " + query], normalize_embeddings=True)[0]
        sims = self.mat @ q
        idx = sims.argsort()[::-1][:k]
        return [(int(i), float(sims[i])) for i in idx]


class HybridBackend:
    """실험 B: tfidf + e5 점수를 alpha로 가중 합산.
    score = (1−alpha)×tfidf_norm + alpha×e5_norm  (양쪽 [0,1] 정규화)
    alpha=0 → tfidf만,  alpha=1 → e5만."""

    def __init__(self, names, cache_key, alpha=0.5):
        self.alpha = alpha
        self.name = f"hybrid_a{alpha:.1f}"
        self._tfidf = TfidfBackend(names)
        self._e5 = E5Backend(names, cache_key)
        print(f"  → HybridBackend α={alpha}: tfidf×{1-alpha:.1f} + e5×{alpha:.1f}")

    @traceable(name="hybrid_rank")
    def rank(self, query, k):
        from sklearn.metrics.pairwise import cosine_similarity as cs

        tfidf_sims = cs(self._tfidf.vec.transform([query]), self._tfidf.mat)[0]
        t_max = float(tfidf_sims.max())
        tfidf_norm = (tfidf_sims / t_max) if t_max > 0 else tfidf_sims

        q_vec = self._e5.model.encode(["query: " + query], normalize_embeddings=True)[0]
        e5_sims = self._e5.mat @ q_vec
        e_min, e_max = float(e5_sims.min()), float(e5_sims.max())
        e5_norm = (e5_sims - e_min) / (e_max - e_min + 1e-9)

        combined = (1 - self.alpha) * tfidf_norm + self.alpha * e5_norm
        idx = combined.argsort()[::-1][:k]
        return [(int(i), float(combined[i])) for i in idx]


# e5 계열 모델 식별 태그 (접두어 유무 결정)
_E5_TAGS = ("multilingual-e5", "e5-small", "e5-base", "e5-large")

# --model 기본값 (미지정 시 현행 동작 유지)
_DEFAULT_MODEL = "intfloat/multilingual-e5-small"

class AltModelBackend:
    """실험 C: 대안 임베딩 모델 비교.
    e5 계열(model_hf_id에 e5 태그 포함): 'query:'/'passage:' 접두어 사용.
    기타(bge-m3, ko-sroberta 등): 접두어 없음."""

    def __init__(self, model_hf_id: str, names, cache_key):
        import numpy as np
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            sys.exit("[오류] pip install sentence-transformers")
        self.np = np
        self.model_hf_id = model_hf_id
        self.name = model_hf_id.split("/")[-1][:22]
        print(f"  → AltModelBackend: {model_hf_id}")
        self.model = SentenceTransformer(model_hf_id)

        is_e5 = any(tag in model_hf_id.lower() for tag in _E5_TAGS)
        self._qpfx = "query: " if is_e5 else ""
        self._dpfx = "passage: " if is_e5 else ""

        slug = model_hf_id.replace("/", "__").replace("-", "_")
        cache = os.path.join(DATA_DIR, f"emb_{slug}_{cache_key}.npy")
        if os.path.exists(cache):
            self.mat = np.load(cache)
        else:
            self.mat = self.model.encode(
                [self._dpfx + n for n in names],
                normalize_embeddings=True, batch_size=32, show_progress_bar=True)
            os.makedirs(DATA_DIR, exist_ok=True)
            np.save(cache, self.mat)

    @traceable(name="alt_model_rank")
    def rank(self, query, k):
        q = self.model.encode([self._qpfx + query], normalize_embeddings=True)[0]
        sims = self.mat @ q
        idx = sims.argsort()[::-1][:k]
        return [(int(i), float(sims[i])) for i in idx]


def _join_card_values(card, key):
    value = card.get(key, [])
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    return str(value)


def securities_card_text(card):
    """카드 검색 텍스트: 법령명 + 조문 + 공식 용어 + 실무 표현 + 검색 쿼리."""
    return " ".join([
        card.get("law_name", ""),
        card.get("article", ""),
        _join_card_values(card, "official_terms"),
        _join_card_values(card, "user_aliases"),
        _join_card_values(card, "search_queries"),
    ])


class SecuritiesCardsBackend:
    """증권 도메인 보강 카드 검색.
    목적은 최종 조문 확정이 아니라 MCP search_law에 넘길 공식 용어와 후보 법령을
    안정적으로 뽑는 것이다."""
    name = "securities_cards"

    def __init__(self, cards, model_hf_id=SECURITIES_CARDS_MODEL):
        import numpy as np
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            sys.exit("[오류] pip install sentence-transformers")
        self.np = np
        self.cards = cards
        self.model_hf_id = model_hf_id
        self.texts = [securities_card_text(c) for c in cards]
        self.model = SentenceTransformer(model_hf_id)

        text_key = hashlib.md5("".join(self.texts).encode()).hexdigest()[:8]
        slug = model_hf_id.replace("/", "__").replace("-", "_")
        cache = os.path.join(DATA_DIR, f"emb_securities_cards_{slug}_{text_key}.npy")
        if os.path.exists(cache):
            self.mat = np.load(cache)
        else:
            self.mat = self.model.encode(
                self.texts,
                normalize_embeddings=True, batch_size=32, show_progress_bar=True)
            os.makedirs(DATA_DIR, exist_ok=True)
            np.save(cache, self.mat)

    @traceable(name="securities_cards_rank")
    def rank(self, query, k):
        q = self.model.encode([query], normalize_embeddings=True)[0]
        sims = self.mat @ q
        idx = sims.argsort()[::-1][:k]
        return [(int(i), float(sims[i])) for i in idx]


# ── 9.1 도메인 앵커 부스트 (옵트인 --anchor) ──
# 콜로퀄 트리거 키워드 → 정답 법령명 집합. 법령명은 참조 법령 맵 SSOT
# (src/skills/compliance-check/SKILL.md 123~130행)와 카드 law_name에 정확히 일치.
# 매칭은 _norm() 정규화(공백/가운뎃점 제거) 후: 트리거는 부분 문자열 포함,
# 법령명은 정규화 후 완전 일치. (트리거의 공백 유무 차이도 _norm으로 흡수)
#
# 10.11: 하드코딩 사전(_DOMAIN_ANCHORS)을 폐기하고 데이터로 런타임 로드한다.
#   (1) 시드 data/anchors_seed.json — 참조 법령 맵·decisions.md 선례에서 일반화한
#       큐레이션 트리거·법령(과거 하드코딩 5그룹 무손실 이전). 큐레이션 신뢰 →
#       트리거 길이 가드 없이 그대로 사용(예: "광고"·"약관" 2자 트리거 보존).
#   (2) 학습 장부 compliance-log/anchors.md — 판정 선례에서 지속 수확되는 append-only
#       표(| 날짜 | 트리거 표현 | 법령명 |). 미검증 표현이라 _norm 후 3자 미만 트리거는
#       노이즈로 무시. 쓸수록 질문자(우리 회사) 표현에 맞춰진다. 파일 없으면 조용히 스킵.


def _load_anchors(base_dir=None):
    """도메인 앵커를 런타임에 로드한다(하드코딩 폐기).
    반환: [(triggers[list[str]], law_names[set[str]]), ...]. 소스가 없으면 빈 리스트.
    - 시드: DATA_DIR/anchors_seed.json (큐레이션 → 길이 가드 없음).
    - 학습 장부: <base_dir>/../compliance-log/anchors.md (수확 → 3자 미만 트리거 무시).
      decisions.md와 동일한 경로 해석 방식(_build_enrichment 참조).
    로드는 질의당 1회(파일 읽기 수 ms — 성능 영향 없음)."""
    anchors = []

    # (1) 시드 json — 큐레이션, 트리거 길이 가드 없이 그대로(중복만 제거)
    seed_path = os.path.join(DATA_DIR, "anchors_seed.json")
    if os.path.exists(seed_path):
        try:
            with open(seed_path, encoding="utf-8") as f:
                for grp in json.load(f):
                    trigs, seen = [], set()
                    for t in grp.get("triggers", []):
                        if t and _norm(t) and _norm(t) not in seen:
                            seen.add(_norm(t))
                            trigs.append(t)
                    laws = {ln for ln in grp.get("laws", []) if ln}
                    if trigs and laws:
                        anchors.append((trigs, laws))
        except Exception as e:  # 앵커 로드 실패는 검색을 막지 않는다
            print(f"  [앵커 경고] anchors_seed.json: {e}", file=sys.stderr)

    # (2) 학습 장부 anchors.md — 판정 선례에서 수확, 3자 미만 트리거 무시
    if base_dir is None:
        base_dir = os.path.dirname(DATA_DIR)   # src/router (또는 law-router)
    # 경로 후보(첫 존재하는 것 사용): decisions.md 해석(law-router 레이아웃)·
    # src/router 레이아웃(프로젝트 루트)·cwd. 어느 위치에 있든 수확 장부를 찾는다.
    md_candidates = [
        os.path.join(base_dir, "..", "compliance-log", "anchors.md"),
        os.path.join(base_dir, "..", "..", "compliance-log", "anchors.md"),
        os.path.join(os.getcwd(), "compliance-log", "anchors.md"),
    ]
    md_path = next((p for p in md_candidates if os.path.exists(p)), None)
    if md_path:
        try:
            learned = {}   # law_name -> {정규화트리거: 원본트리거}
            with open(md_path, encoding="utf-8") as f:
                for line in f:
                    if "|" not in line:
                        continue
                    cells = [c.strip() for c in line.split("|")]
                    if len(cells) < 5 or cells[0] != "" or cells[-1] != "":
                        continue
                    cols = cells[1:-1]
                    if len(cols) < 3:
                        continue
                    date_c, trig_c, law_c = cols[0], cols[1], cols[2]
                    if not law_c or law_c == "법령명":          # 헤더 행
                        continue
                    if set("".join(cols)) <= set("-: "):        # 구분선 행
                        continue
                    slot = learned.setdefault(law_c, {})
                    for t in trig_c.split(","):
                        t = t.strip()
                        if t and len(_norm(t)) >= 3:            # 3자 미만 노이즈 컷
                            slot.setdefault(_norm(t), t)
            for law_c, trigmap in learned.items():
                if trigmap:
                    anchors.append((list(trigmap.values()), {law_c}))
        except Exception as e:
            print(f"  [앵커 경고] anchors.md: {e}", file=sys.stderr)

    return anchors


class CardsBackend:
    """Phase 7 카드 백엔드 — 제1조·제2조(청크)·legal·domain 필드별 멀티벡터 검색.
    통짜 body_vector 폐기: 각 필드를 각각 임베딩하고 카드 점수는 필드 점수들의
    late fusion + 규칙 리랭킹으로 합친다. 저신뢰 컷으로 무관 질의는 '후보 없음'.
    모델: jhgan/ko-sroberta-multitask (normalize=True → 코사인=내적).
    e5 접두어 규약은 적용하지 않는다(모델별 규약)."""
    name = "cards"
    MODEL = CARDS_MODEL

    # 저신뢰 컷 상수 (7.4에서 negative 점수 분포로 튜닝) — 무관 질의를 빈 결과로.
    THRESH = 0.32      # 최종 top1 점수 하한
    GAP = 0.0          # top1-top2 격차 하한: 0.0 = 격차컷 비활성화
    # ADR-010: GAP=0.015 때 대형 코퍼스(5,596장)에서 정답까지 죽임 — 비활성화.
    # THRESH는 옵트인(현 기본값 0.32) 유지 — 완전히 무관한 질의는 여전히 컷.

    # 보너스 파라미터
    _FIELD_MATCH_THRESH = 0.45   # 이 유사도 이상이면 '필드 매칭'으로 카운트
    _MULTI_FIELD_W = 0.03        # 다중 필드 매칭 보너스(매칭 필드 수-1 당)
    _EXACT_KW_W = 0.05           # 정확 키워드(구 전체 일치) 보너스
    _RULE_W = 0.05               # 규칙 리랭킹 보너스 단위(토큰 겹침 1개 or 후보조문 언급)
    _RULE_CAP = 3                # 토큰 겹침 보너스 상한(폭주 방지)
    _DOMAIN_W = 0.7             # domain 필드 가중치(낮춤)
    _ANCHOR_W = 0.12             # 도메인 앵커 부스트(10.10: 0.06→0.12). 트리거가 도메인을
                                 # 확신할 때 매핑 법령을 결정적으로 끌어올림 — 콜로퀄 질의의
                                 # 정답 법령이 순위 57~129위에 묻혀 +0.06으론 top-3 미도달이라 상향.

    def __init__(self, cards, model_hf_id=None, fold_legal=False, anchor=False):
        import numpy as np
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            sys.exit("[오류] pip install sentence-transformers")
        self.np = np
        self.cards = cards
        self.fold_legal = fold_legal
        self._anchor_on = anchor   # 9.1 앵커 부스트 옵트인 (기본 off = 무변화)
        # 10.11: 앵커는 하드코딩이 아니라 시드 json + 학습 장부(anchors.md)에서 런타임 로드.
        self._anchors = _load_anchors() if anchor else []
        self.model_hf_id = model_hf_id or self.MODEL
        self.key = cards_cache_key(cards, fold_legal=fold_legal)
        self.slug = self.model_hf_id.replace("/", "__").replace("-", "_")
        self.model = SentenceTransformer(self.model_hf_id)
        self._debug = {}   # rank 시 카드별 matched fields 기록 (query_cards가 읽음)

        # 필드별 인덱싱 텍스트 준비
        a1_texts, a2_flat, a2_index = [], [], []
        legal_texts, domain_texts = [], []
        self.has_legal, self.has_domain = [], []
        for c in cards:
            a1, a2, legal, domain = _card_field_texts(c, fold_legal=fold_legal)
            a1_texts.append(a1)
            start = len(a2_flat)
            a2_flat.extend(a2)
            a2_index.append([start, len(a2_flat)])   # end 배타적, 청크없음=[s,s]
            legal_texts.append(legal if legal is not None else "")
            domain_texts.append(domain if domain is not None else "")
            self.has_legal.append(legal is not None)
            self.has_domain.append(domain is not None)
        self.a2_index = a2_index

        # 임베딩 로드(있으면) 또는 CPU 인코딩 폴백(소규모 로컬 검증용, 대량은 Colab)
        self.emb_a1 = self._load_or_encode("article1", a1_texts)
        self.emb_a2 = (self._load_or_encode("article2", a2_flat)
                       if a2_flat else np.zeros((0, self.emb_a1.shape[1]), dtype=self.emb_a1.dtype))
        self._save_a2_index()
        # 9.3 legal/domain은 '파일 존재 시에만' 로드(없으면 None — 로컬 재임베딩 금지).
        self.emb_legal = (None if fold_legal else self._load_only("legal"))
        self.emb_domain = self._load_only("domain")
        # domain 임베딩 파일이 없으면 has_domain 전건 False로 낮춰 rank에서 스킵.
        if self.emb_domain is None:
            self.has_domain = [False] * len(self.cards)

    # ── 임베딩 산출물 로드/생성 (Colab 노트북과 동일 규약) ──
    def _emb_path(self, field):
        return os.path.join(DATA_DIR, f"emb_cards_{field}_{self.slug}_{self.key}.npy")

    def _a2_index_path(self):
        return os.path.join(DATA_DIR, f"emb_cards_article2_index_{self.key}.json")

    def _save_a2_index(self):
        if not os.path.exists(self._a2_index_path()):
            _save_json(self.a2_index, self._a2_index_path())

    def _promote(self, mat):
        """9.3 .npy가 float16이면 float32로 승격(내적 정밀도·질의벡터 dtype 일치)."""
        if mat is not None and getattr(mat, "dtype", None) == self.np.float16:
            return mat.astype("float32")
        return mat

    def _load_only(self, field):
        """9.3 파일 존재 시에만 로드(없으면 None — 로컬 재임베딩 금지). float16 승격."""
        path = self._emb_path(field)
        if os.path.exists(path):
            return self._promote(self.np.load(path))
        return None

    def _load_or_encode(self, field, texts):
        np = self.np
        path = self._emb_path(field)
        if os.path.exists(path):
            return self._promote(np.load(path))
        # 폴백: CPU 인코딩 후 저장 (대량은 Colab GPU에서 사전 생성)
        if not texts:
            return np.zeros((0, self.model.get_sentence_embedding_dimension()),
                            dtype="float32")
        mat = self.model.encode(texts, normalize_embeddings=True,
                                batch_size=32, show_progress_bar=False)
        mat = np.asarray(mat, dtype="float32")
        os.makedirs(DATA_DIR, exist_ok=True)
        np.save(path, mat)
        return mat

    def _card_a2_score(self, i, s_a2_all):
        """카드 i의 제2조 필드 점수 = 청크들의 max (청크 없으면 None)."""
        s, e = self.a2_index[i]
        if e > s:
            return float(s_a2_all[s:e].max())
        return None

    @traceable(name="cards_rank")
    def rank(self, query, k):
        np = self.np
        q = self.model.encode([query], normalize_embeddings=True)[0]
        q = np.asarray(q, dtype="float32")

        s_a1 = self.emb_a1 @ q
        s_a2_all = self.emb_a2 @ q if self.emb_a2.shape[0] else None
        s_legal = self.emb_legal @ q if self.emb_legal is not None else None
        s_domain = self.emb_domain @ q if self.emb_domain is not None else None

        q_norm = _norm(query)

        # 10.11 도메인 앵커: 질의당 1회 — 트리거가 걸린 앵커의 법령명 집합을 미리 모은다.
        # (per-card 재매칭 대신 사전 계산 → 성능·가독성. 부스트 로직·_ANCHOR_W 불변.)
        anchor_law_norms = set()
        if self._anchor_on:
            for triggers, law_names in self._anchors:
                if any(_norm(t) in q_norm for t in triggers):
                    anchor_law_norms.update(_norm(ln) for ln in law_names)

        self._debug = {}
        results = []
        for i, card in enumerate(self.cards):
            field_scores = {}
            field_scores["제1조"] = float(s_a1[i])
            if s_a2_all is not None:
                a2 = self._card_a2_score(i, s_a2_all)
                if a2 is not None:
                    field_scores["제2조"] = a2
            if s_legal is not None and self.has_legal[i]:
                field_scores["용어"] = float(s_legal[i])
            if s_domain is not None and self.has_domain[i]:
                field_scores["업무표현"] = self._DOMAIN_W * float(s_domain[i])

            base = max(field_scores.values())

            # 다중 필드 매칭 보너스 (임계 넘은 필드 수 - 1)
            matched = [f for f, s in field_scores.items() if s >= self._FIELD_MATCH_THRESH]
            multi_bonus = self._MULTI_FIELD_W * max(0, len(matched) - 1)

            # 정확 키워드 보너스 (legal_terms/domain_phrases 구 전체가 질의에 그대로)
            phrases = [p for p in card.get("legal_terms", []) + card.get("domain_phrases", []) if p]
            kw_hit = any(_norm(p) in q_norm for p in phrases)
            kw_bonus = self._EXACT_KW_W if kw_hit else 0.0

            # 규칙 리랭킹 보너스: candidate_articles 직접 언급(강) + 구 토큰 겹침 개수 비례
            # (candidate_articles는 임베딩하지 않고 여기 규칙 보너스로만 쓴다)
            art_hit = any(_norm(a) in q_norm for a in card.get("candidate_articles", []) if a)
            overlap = 0
            for p in phrases:
                for sub in re.split(r'\s+', p.strip()):
                    s = _norm(sub)
                    if len(s) >= 2 and s in q_norm:
                        overlap += 1
            rule_bonus = self._RULE_W * min(overlap, self._RULE_CAP)
            if art_hit:
                rule_bonus += self._RULE_W

            # 9.1 도메인 앵커 부스트(옵트인): 질의가 앵커 트리거와 매칭되고
            # 해당 앵커의 정답 법령명 집합에 이 카드의 law_name이 들면 가산.
            anchor_bonus = 0.0
            if self._anchor_on and anchor_law_norms:
                if _norm(card.get("law_name", "")) in anchor_law_norms:
                    anchor_bonus = self._ANCHOR_W

            final = base + multi_bonus + kw_bonus + rule_bonus + anchor_bonus
            self._debug[i] = {
                "fields": sorted(field_scores, key=field_scores.get, reverse=True),
                "matched": matched,
                "base": base,
                "bonus": round(multi_bonus + kw_bonus + rule_bonus + anchor_bonus, 4),
            }
            results.append((i, final))

        results.sort(key=lambda x: x[1], reverse=True)

        # 저신뢰 컷: 최고 점수 미달 또는 1·2위 격차 부족 → "후보 없음"
        if not results:
            return []
        top1 = results[0][1]
        top2 = results[1][1] if len(results) > 1 else 0.0
        if top1 < self.THRESH or (top1 - top2) < self.GAP:
            return []
        return [(int(i), float(s)) for i, s in results[:k]]


class Reranker:
    """실험 E: CrossEncoder 리랭커 (BAAI/bge-reranker-v2-m3).
    1단계 백엔드(retriever)가 올린 상위 top_n 후보를
    query-document 쌍 직접 채점으로 재정렬한다.
    text_fn: 카드 인덱스 i → 리랭크 문서 텍스트. None이면 names[i](법령명)를 사용.
      cards 백엔드는 text_fn=카드 본문(law_name+article1+상위 청크 ~1500자)으로 설정해
      법령명 단독 입력의 오배선 문제(ADR-010)를 해결한다.
    지연시간(질의당 ms) 측정 포함."""
    MODEL = "BAAI/bge-reranker-v2-m3"

    def __init__(self, first_stage_backend, top_n: int = 10, text_fn=None,
                 fusion: bool = False, gate: bool = False, w: float = 0.5):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            sys.exit("[오류] pip install sentence-transformers")
        self._fs = first_stage_backend
        self._top_n = top_n
        self._text_fn = text_fn   # None → 법령명(names[i]) 사용
        self._fusion = fusion     # 9.2 1단계 점수 × ce 융합(옵트인)
        self._gate = gate         # 9.2 1단계 격차 크면 리랭크 생략(옵트인)
        self._w = w               # 융합 가중(1단계 비중), 기본 0.5
        src = "카드 본문" if text_fn is not None else "법령명"
        opt = []
        if fusion:
            opt.append(f"fusion(w={w})")
        if gate:
            opt.append("gate")
        opt_s = f", 옵션={'+'.join(opt)}" if opt else ""
        print(f"  → Reranker: {self.MODEL}  (1단계 top-{top_n} → CrossEncoder 재정렬, "
              f"문서={src}{opt_s})")
        self._ce = CrossEncoder(self.MODEL)

    def rerank(self, query: str, names: list, k: int):
        """(reranked_results, elapsed_ms) 반환.
        reranked_results: [(index, score), ...] (재정렬 순)
        문서 텍스트: text_fn(i) 우선, 없으면 names[i](법령명) 폴백."""
        import time
        t0 = time.perf_counter()
        candidates = self._fs.rank(query, self._top_n)          # 1단계 top-N

        # 빈 후보 가드: 1단계가 저신뢰 컷(THRESH/GAP)으로 []를 반환하면
        # (예: 생활법령 질의) 리랭크 대상이 없으므로 즉시 []. (fusion _mm의
        # min()/max() empty 크래시 방지 — CrossEncoder predict([])도 회피)
        if not candidates:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            return [], elapsed_ms

        # 9.2 게이트(옵트인): 1단계 top1-top2 격차가 0.05 이상이면 리랭크 생략.
        if self._gate and len(candidates) >= 2:
            if (candidates[0][1] - candidates[1][1]) >= 0.05:
                elapsed_ms = (time.perf_counter() - t0) * 1000
                return [(int(i), float(s)) for i, s in candidates[:k]], elapsed_ms

        if self._text_fn is not None:
            pairs = [(query, self._text_fn(i)) for i, _ in candidates]  # 카드 본문
        else:
            pairs = [(query, names[i]) for i, _ in candidates]          # 법령명(기존)
        ce_scores = self._ce.predict(pairs)                      # CrossEncoder 점수
        ce_list = ce_scores.tolist()

        if self._fusion:
            # 9.2 융합(옵트인): 1단계 점수 s1과 ce를 각각 min-max 정규화 후 가중합.
            s1 = [s for _, s in candidates]

            def _mm(xs):
                lo, hi = min(xs), max(xs)
                if hi - lo < 1e-12:
                    return [0.0 for _ in xs]
                return [(x - lo) / (hi - lo) for x in xs]

            s1n, cen = _mm(s1), _mm(ce_list)
            scored = list(zip(
                [i for i, _ in candidates],
                [self._w * a + (1 - self._w) * b for a, b in zip(s1n, cen)],
            ))
        else:
            # 기본(융합 off): 순수 ce 정렬 경로 그대로.
            scored = list(zip([i for i, _ in candidates], ce_list))

        reranked = sorted(scored, key=lambda x: x[1], reverse=True)[:k]
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return [(int(i), float(s)) for i, s in reranked], elapsed_ms


# ──────────────────────────────────────────────────────────────────────
# Phase 10.1: 리랭커 온디맨드 — HF 캐시 감지(순수 파일시스템)·구성 헬퍼
# ──────────────────────────────────────────────────────────────────────

def _reranker_cache_dirs():
    """리랭커 모델이 놓이는 HF hub 캐시 디렉토리 (huggingface_hub 해석 규칙 그대로).

    우선순위(먼저 설정된 것 하나만 사용): HUGGINGFACE_HUB_CACHE(직접 hub 경로) →
    HF_HOME/hub → ~/.cache/huggingface/hub. HF_HOME이 설정되면 기본 ~/.cache로
    폴백하지 않는다(실제 huggingface_hub와 동일 — 그래야 HF_HOME 격리가 성립).
    sentence_transformers/huggingface_hub import 없이 순수 경로 계산만 한다."""
    hub = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hub:
        return [hub]
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return [os.path.join(hf_home, "hub")]
    return [os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")]


def _reranker_cache_ok():
    """리랭커(BAAI/bge-reranker-v2-m3) HF 캐시가 존재+완전한지 순수 파일시스템 검사.

    모델 import·다운로드·로드 없음(즉시 반환). 캐시 후보 디렉토리 아래
    models--BAAI--bge-reranker-v2-m3/snapshots/*/model.safetensors 존재 시 True."""
    import glob
    repo = "models--BAAI--bge-reranker-v2-m3"
    for base in _reranker_cache_dirs():
        pattern = os.path.join(base, repo, "snapshots", "*", "model.safetensors")
        if glob.glob(pattern):
            return True
    return False


def _reranker_for_query(args, backend, cards):
    """query --rerank-auto: 캐시 있으면 Reranker(융합), 없으면 stderr 안내 후 None.

    캐시 없음 → 안내 한 줄(stderr) 후 None을 돌려 리랭크 없이 정상 진행(앵커 모드).
    캐시 있음 → --rerank + --rerank-fusion을 켠 것과 동일한 Reranker.
    앵커 보너스는 1단계(backend.rank) 점수에 이미 포함되므로 fusion=True면 자동 반영."""
    if not getattr(args, "rerank_auto", False):
        return None
    if not _reranker_cache_ok():
        print("리랭커 미설치 — 기본 앵커 모드로 진행. "
              "정밀 모드: python law_router.py fetch_reranker", file=sys.stderr)
        return None
    # cards는 top-20 재정렬(7.3), 그 외 백엔드는 top-10 유지
    top_n = 20 if args.backend == "cards" else 10
    # cards 백엔드는 카드 본문(~1500자)으로 리랭크 (법령명 오배선 수정, 8.3)
    text_fn = None
    if args.backend == "cards" and cards is not None:
        _cards_ref = cards  # 클로저 캡처
        def text_fn(i):
            card = _cards_ref[i]
            parts = [card.get("law_name", ""), card.get("article1_text", "")]
            parts.extend(card.get("article2_chunks", [])[:3])  # 상위 3청크
            return " ".join(p for p in parts if p)[:1500]
    # 캐시 존재 ≠ 로드 가능: 메모리 부족·torch 호환성·캐시 손상이면 CrossEncoder
    # 로드가 예외로 죽는다 → "캐시 없음" 경로와 대칭으로 앵커 모드 폴백.
    try:
        return Reranker(backend, top_n=top_n, text_fn=text_fn, fusion=True, gate=False)
    except Exception as e:
        print(f"리랭커 로드 실패({type(e).__name__}) — 기본 앵커 모드로 진행. "
              "메모리 부족이 잦으면 캐시 삭제 후 앵커 모드 사용 권장.", file=sys.stderr)
        return None


# ──────────────────────────────────────────────────────────────────────
# 실험 A′: 법령 유형(type) 메타데이터 가중치 (소프트 가중치 변형)
# ──────────────────────────────────────────────────────────────────────

# --type-weight 기본 W (기타 법령에 곱할 하한 가중치)
_DEFAULT_TYPE_W = 0.85


def _type_tier_weight(law_type: str, w_floor: float) -> float:
    """대한민국 법 위계에 따른 유형별 가중치.
    위계: 헌법 > 법률 > 대통령령(시행령) > 총리령·부령(시행규칙) > 각종 규칙.
    일상어·업무 질의는 상위법(법률)을 원하고, 하위 시행령·시행규칙·특수법령이
    의미 벡터 공간의 노이즈(실험 4·5-A 진단)이므로 하위 유형에 감점.
      - 법률/헌법/대통령긴급명령 → 1.0
      - 대통령령(시행령 격)       → (1.0 + W)/2   (중간 감점)
      - 그 외(부령·규칙 등)       → W             (최대 감점)
    W는 --type-weight 로 조정 (기본 0.85). e5 코사인 유사도가 ~0.75~0.90의
    좁은 대역에 몰려 있어, W=0.85면 하위 법령을 절대 배제하지 않으면서
    동점 부근에서 상위법을 밀어올리는 '소프트' 재정렬로 작동한다."""
    if law_type in ("법률", "헌법", "대통령긴급명령"):
        return 1.0
    if law_type == "대통령령":
        return (1.0 + w_floor) / 2.0
    return w_floor


class TypeWeightBackend:
    """실험 A′ 변형 2 (소프트 가중치): 임의의 1단계 백엔드를 감싸,
    전체 코퍼스 인덱싱은 그대로 두되 최종 점수에 유형별 가중을 곱해 재정렬한다.
    base.rank(query, 전체건수)로 모든 후보 점수를 받아 가중 후 top-k를 다시 뽑으므로
    백엔드 종류(e5/e5_passage/tfidf/hybrid…)에 무관하게 동작하고,
    임베딩 캐시는 base가 그대로 재사용한다(재인코딩 없음)."""

    def __init__(self, base, types, w_floor=_DEFAULT_TYPE_W):
        self._base = base
        self._n = len(types)
        self._w = [_type_tier_weight(t, w_floor) for t in types]
        self._w_floor = w_floor
        self.name = f"{base.name}+typew{w_floor:.2f}"
        from collections import Counter
        tier = Counter(round(x, 3) for x in self._w)
        print(f"  → TypeWeightBackend W={w_floor}: "
              f"가중 분포 {dict(sorted(tier.items(), reverse=True))} "
              f"(법률=1.0, 대통령령={(1.0+w_floor)/2.0:.3f}, 기타={w_floor})")

    @traceable(name="type_weight_rank")
    def rank(self, query, k):
        full = self._base.rank(query, self._n)          # 전체 후보 점수
        weighted = [(i, s * self._w[i]) for i, s in full]
        weighted.sort(key=lambda x: x[1], reverse=True)
        return [(int(i), float(s)) for i, s in weighted[:k]]


def build_backend(kind, names, cache_key, laws=None, alpha=0.5, model=_DEFAULT_MODEL,
                  cards=None, fold_legal=False, anchor=False):
    """백엔드 팩토리.
    - laws: e5_passage 전용 (법령 전체 객체 필요)
    - model: --model로 지정한 HF 모델 ID (기본값 = intfloat/multilingual-e5-small).
      e5 / e5_passage 백엔드에서 model이 기본값이 아니면 AltModelBackend로 투명하게 전환.
      bge_m3 / ko_sroberta 백엔드는 model 인수 무시 (자체 모델 고정).
    """
    if kind == "tfidf":
        return TfidfBackend(names)
    if kind == "e5":
        if model != _DEFAULT_MODEL:
            # 비기본 모델 → AltModelBackend (접두어·캐시키 자동 처리)
            print(f"  → --model override: {model}")
            return AltModelBackend(model, names, cache_key)
        return E5Backend(names, cache_key)
    if kind == "e5_passage":
        if laws is None:
            sys.exit("[오류] e5_passage 백엔드는 laws 객체 리스트가 필요합니다.")
        if model != _DEFAULT_MODEL:
            # 조합 실험: passage 텍스트 × 대안 모델 (ko-sroberta 등).
            # AltModelBackend에 법령명 대신 passage 텍스트를 넘긴다 (laws 순서 유지
            # → rank 인덱스가 laws 인덱스와 일치). 캐시키는 passage 텍스트 기반.
            print(f"  → passage × --model 조합: {model}")
            texts = _load_passage_texts(laws)
            pkey = hashlib.md5("".join(texts).encode()).hexdigest()[:8]
            return AltModelBackend(model, texts, pkey)
        return E5PassageBackend(laws, cache_key)
    if kind == "hybrid":
        return HybridBackend(names, cache_key, alpha=alpha)
    if kind in ("bge_m3", "bge-m3"):
        return AltModelBackend("BAAI/bge-m3", names, cache_key)
    if kind in ("ko_sroberta", "ko-sroberta"):
        return AltModelBackend("jhgan/ko-sroberta-multitask", names, cache_key)
    if kind == "securities_cards":
        if cards is None:
            sys.exit("[오류] securities_cards 백엔드는 카드 리스트가 필요합니다.")
        return SecuritiesCardsBackend(cards, model_hf_id=model)
    if kind == "cards":
        if cards is None:
            sys.exit("[오류] cards 백엔드는 카드 리스트가 필요합니다.")
        mid = model if model != _DEFAULT_MODEL else CARDS_MODEL
        return CardsBackend(cards, model_hf_id=mid, fold_legal=fold_legal,
                            anchor=anchor)
    sys.exit(f"[오류] 알 수 없는 backend: {kind}")

# ──────────────────────────────────────────────────────────────────────
# 3. 평가: 일상어 질문 18개 정답셋
#    (질문, [정답으로 인정할 법령명 조각들]) — 공백 제거 후 부분일치로 채점
# ──────────────────────────────────────────────────────────────────────

TESTSET = [
    ("전세금을 돌려받지 못했어",            ["주택임대차보호법"]),
    ("회사가 월급을 안 줘",                 ["근로기준법", "임금채권보장법"]),
    ("윗집 층간소음 때문에 미치겠어",        ["공동주택관리법", "소음"]),
    ("음주운전 걸리면 처벌 어떻게 돼",       ["도로교통법"]),
    ("내 개인정보가 유출됐어",              ["개인정보보호법"]),
    ("부당하게 해고당했어",                 ["근로기준법"]),
    ("돌아가신 아버지 재산 상속 문제",       ["민법"]),
    ("보이스피싱 당해서 돈을 보냈어",        ["전기통신금융사기"]),
    ("헤어진 애인이 계속 따라다니면서 연락해", ["스토킹"]),
    ("옆집 개한테 물렸어",                  ["동물보호법"]),
    ("아이가 학교에서 괴롭힘을 당하고 있어",  ["학교폭력"]),
    ("일하다 다쳤는데 보상받을 수 있어?",     ["산업재해보상보험법"]),
    ("육아휴직을 쓰고 싶은데",              ["남녀고용평등"]),
    ("가게 월세 계약 갱신을 거절당했어",      ["상가건물임대차보호법"]),
    ("온라인 쇼핑몰이 환불을 거부해",        ["전자상거래", "소비자기본법"]),
    ("퇴직금을 못 받았어",                  ["퇴직급여"]),
    ("사채업자가 이자를 너무 많이 요구해",    ["이자제한법", "대부업"]),
    ("새로 산 가전제품이 폭발해서 다쳤어",    ["제조물책임법"]),
]

def _norm(s):  # 채점용 정규화: 공백/가운뎃점 제거
    return s.replace(" ", "").replace("ㆍ", "").replace("·", "")

def load_testset(path=None):
    """외부 JSON 테스트셋 로드. path=None이면 내장 TESTSET 반환.
    외부 형식: [{"query":str, "answer":str|null, "type":"positive"|"negative", ...}, ...]
    """
    if path is None:
        return [(q, a) for q, a in TESTSET], None
    with open(path, encoding="utf-8") as f:
        items = json.load(f)
    return items, path

@traceable(name="run_eval")
def run_eval(backend, names, k=3, testset_path=None, reranker=None, cards=None):
    """정답셋 채점.
    reranker: Reranker 인스턴스 (None이면 기존 1단계 결과 그대로 사용).
    cards: cards 백엔드일 때 candidate_articles 적중을 별도 관찰(7.4)하기 위한 카드 리스트.
    """
    items, ext_path = load_testset(testset_path)
    latencies_ms: list = []  # reranker 사용 시 질의당 지연시간 기록

    def _rank(query):
        """reranker 유무에 따라 결과와 지연시간(ms) 반환."""
        if reranker is not None:
            ranked, ms = reranker.rerank(query, names, k)
            latencies_ms.append(ms)
        else:
            ranked = backend.rank(query, k)
        return ranked

    if ext_path is None:
        # ── 내장 TESTSET 경로 (기존 동작 유지) ──
        hit1 = hit3 = 0
        print(f"\n{'질문':<28} {'1위 결과':<26} 판정")
        print("─" * 72)
        for query, answers in items:
            ranked = _rank(query)
            top_names = [names[i] for i, _ in ranked]
            top1_score = ranked[0][1] if ranked else 0.0
            ok_at = next((r for r, nm in enumerate(top_names)
                          if any(_norm(a) in _norm(nm) for a in answers)), None)
            if ok_at == 0: hit1 += 1
            if ok_at is not None: hit3 += 1
            mark = "✅ 1위" if ok_at == 0 else (f"🔶 {ok_at+1}위" if ok_at is not None else "❌ 실패")
            top1_name = top_names[0][:24] if top_names else "(후보 없음)"
            print(f"{query:<28} {top1_name:<26} {mark}  [top1={top1_score:.3f}]")
        n = len(items)
        print("─" * 72)
        tag = f"+rerank({reranker.MODEL.split('/')[-1]})" if reranker else ""
        print(f"[{backend.name}{tag}] hit@1 = {hit1}/{n} ({hit1/n:.0%})   "
              f"hit@3 = {hit3}/{n} ({hit3/n:.0%})")
        print("→ hit@3이 높으면: 후보 3개를 AI에게 넘겨 고르게 하는 구조로 충분히 실전 투입 가능")
    else:
        # ── 외부 JSON 테스트셋 경로 ──
        positives = [it for it in items if it.get("type") == "positive"]
        negatives  = [it for it in items if it.get("type") == "negative"]

        hit1 = hit3 = 0
        cand_hit = cand_total = 0   # candidate_articles 적중 별도 관찰(7.4)
        print(f"\n[positive 문항 — hit 채점]")
        print(f"{'질문':<36} {'1위 결과':<30} 판정            top1점수")
        print("─" * 90)
        pos_scores = []
        for it in positives:
            query   = it["query"]
            answer  = it["answer"]
            ranked  = _rank(query)
            top_names = [names[i] for i, _ in ranked]
            top1_score = ranked[0][1] if ranked else 0.0
            pos_scores.append(top1_score)
            ok_at = next((r for r, nm in enumerate(top_names)
                          if _norm(answer) in _norm(nm)), None)
            if ok_at == 0: hit1 += 1
            if ok_at is not None: hit3 += 1
            # candidate_articles 관찰: top-k 카드 중 정답 법령 카드의 후보 조문이 기대 조문을 덮는가
            exp_arts = it.get("expected_articles", [])
            if cards is not None and exp_arts:
                cand_total += 1
                hit_card = next((cards[i] for i, _ in ranked
                                 if _norm(answer) in _norm(names[i])), None)
                if hit_card:
                    ca = {_norm(a) for a in hit_card.get("candidate_articles", [])}
                    if any(_norm(e) in ca for e in exp_arts):
                        cand_hit += 1
            mark = "✅ 1위" if ok_at == 0 else (f"🔶 {ok_at+1}위" if ok_at is not None else "❌ 실패")
            top1_name = top_names[0][:28] if top_names else "(후보 없음)"
            print(f"{query[:34]:<36} {top1_name:<30} {mark:<16} {top1_score:.3f}")

        n_pos = len(positives)
        print("─" * 90)
        tag = f"+rerank({reranker.MODEL.split('/')[-1]})" if reranker else ""
        print(f"[{backend.name}{tag}] hit@1 = {hit1}/{n_pos} ({hit1/n_pos:.0%})   "
              f"hit@3 = {hit3}/{n_pos} ({hit3/n_pos:.0%})")
        if cand_total:
            print(f"[관찰] candidate_articles 적중(정답 카드가 상위 후보이고 기대 조문 포함) "
                  f"= {cand_hit}/{cand_total} ({cand_hit/cand_total:.0%})")

        if negatives:
            neg_scores = []
            print(f"\n[negative 문항 — 점수 분포만 기록, hit 채점 제외]")
            print(f"{'질문':<36} {'1위 결과':<30} top1점수")
            print("─" * 78)
            for it in negatives:
                query  = it["query"]
                ranked = _rank(query)
                top1_score = ranked[0][1] if ranked else 0.0
                neg_scores.append(top1_score)
                top1_name = names[ranked[0][0]] if ranked else "(없음)"
                print(f"{query[:34]:<36} {top1_name[:28]:<30} {top1_score:.3f}")
            print("─" * 78)
            print(f"[negative top1 점수] min={min(neg_scores):.3f}  "
                  f"max={max(neg_scores):.3f}  avg={sum(neg_scores)/len(neg_scores):.3f}")
            if pos_scores:
                print(f"[positive top1 점수] min={min(pos_scores):.3f}  "
                      f"max={max(pos_scores):.3f}  avg={sum(pos_scores)/len(pos_scores):.3f}")
                print("→ 두 분포의 avg 차이가 클수록 임계값 기반 '후보 없음' 판정 정확도 향상 가능")

    if latencies_ms:
        avg_ms = sum(latencies_ms) / len(latencies_ms)
        print(f"\n[리랭커 지연시간] 질의당 avg={avg_ms:.1f}ms  "
              f"min={min(latencies_ms):.1f}ms  max={max(latencies_ms):.1f}ms  "
              f"(n={len(latencies_ms)}, 1단계 top-{reranker._top_n} 재정렬 포함)")


def _load_passages_cache():
    """passages.json(mst→{name,jo1}) 로드 — answer 데모의 오프라인 폴백용."""
    p = os.path.join(DATA_DIR, "passages.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def answer(backend, laws, query, k=3, oc=None):
    """answer 데모 — "RAG로 찾고, API로 확정".
    1) RAG가 상위 후보 법령을 찾고, 2) 1위 법령의 mst로 법제처 API에서 제1조를
    live 조회해 원문을 확정한다. API 불가(키 없음/네트워크) 시 passages.json 캐시로 폴백."""
    ranked = backend.rank(query, k)
    if not ranked:
        print("후보 없음 — RAG가 관련 법령을 찾지 못했습니다.")
        return
    print(f"\nQ: {query}")
    print("─" * 60)
    print("[1단계] RAG 후보 (법령명 임베딩 검색)")
    for rank_n, (i, score) in enumerate(ranked, 1):
        law = laws[i]
        extra = f"  mst={law['mst']}" if law.get("mst") else "  mst=(없음)"
        print(f"  {rank_n}. [{score:.3f}] {law['name']}{extra}")

    top = laws[ranked[0][0]]
    mst = str(top.get("mst", ""))
    print("\n[2단계] API로 확정 (법제처 lawService — 1위 법령 제1조 원문)")
    if not mst:
        print("  → 1위 후보에 mst가 없어 API 조회 불가 (--sample 모드는 mst 미포함).")
        return

    jo1, source = "", ""
    if oc:
        try:
            jo1 = _fetch_jo1(oc, mst)
            source = "법제처 API live 조회"
        except Exception as e:
            print(f"  [API 오류] {e} — 캐시로 폴백", file=sys.stderr)
    if not jo1:
        cache = _load_passages_cache()
        cached = cache.get(mst)
        if cached and cached.get("jo1"):
            jo1, source = cached["jo1"], "passages.json 캐시 (API 사전 수집분)"
    if jo1:
        print(f"  법령: {top['name']}  (mst={mst})")
        print(f"  출처: {source}")
        print(f"  {jo1}")
        print("\n→ RAG로 '어느 법'을 찾고, 원문(제1조)은 API가 보증한다.")
    else:
        print(f"  → 제1조를 확정하지 못함 (mst={mst}). LAW_OC 키 설정 후 재시도 "
              f"또는 collect_passages로 캐시 수집 필요.")


def query_securities_cards(backend, cards, query, k=5):
    """증권 카드 후보와 MCP 검색어를 출력한다."""
    ranked = backend.rank(query, k)
    print(f"\nQ: {query}")
    print("─" * 72)
    print("[증권 도메인 카드 후보]")
    for rank_n, (i, score) in enumerate(ranked, 1):
        card = cards[i]
        terms = ", ".join(card.get("official_terms", [])[:5])
        print(f"  {rank_n}. [{score:.3f}] {card['law_name']} {card['article']}")
        print(f"     공식 용어: {terms}")
        print(f"     추천 MCP 검색어: search_law({json.dumps(card['mcp_query'], ensure_ascii=False)})")
    print("\n→ 이 출력은 후보 법령과 검색어 추천입니다. 조문 원문 확정은 MCP/API 조회로 진행하세요.")


_QUERY_STOPWORDS = {
    "어떤", "무슨", "법이", "법을", "법령이", "법령을", "뭐야", "뭔가요", "인가요",
    "되나요", "돼", "되나", "해도", "쓰면", "이야", "인가", "봐야", "확인", "확인해줘",
    "알려줘", "관련", "소지가", "있어", "있나", "되는", "이유가", "때", "적용되는",
}


def _query_keywords(query, limit=4):
    """MCP 검색어 조립용 — 질의에서 불용어를 뺀 핵심어 상위 몇 개."""
    kws = []
    for tok in re.split(r'\s+', query.strip()):
        t = tok.strip(" ,.?!\"'“”")
        if len(t) >= 2 and t not in _QUERY_STOPWORDS and t not in kws:
            kws.append(t)
        if len(kws) >= limit:
            break
    return kws


def assemble_mcp_query(card, query):
    """실행 시점 MCP 검색어 자동 조립: {법령명} {candidate_articles 상위} {질문 핵심어}.
    (mcp_query는 카드에 저장하지 않고 여기서 만든다.)"""
    parts = [card.get("law_name", "")]
    parts += card.get("candidate_articles", [])[:2]
    parts += _query_keywords(query)
    return " ".join(p for p in parts if p).strip()


@traceable(name="query_cards")
def query_cards(backend, cards, query, k=5, reranker=None, names=None):
    """카드 후보 + matched fields + score + source_refs + 자동 MCP 검색어 출력.

    reranker: None이면 1단계(backend.rank) 결과 그대로. Reranker면 1단계 top-N을
      CrossEncoder로 재정렬(query --rerank-auto). names는 리랭커 폴백용(카드는 text_fn
      사용해 실제로 안 쓰나 시그니처 호환 위해 전달)."""
    if reranker is not None:
        ranked, _ms = reranker.rerank(query, names or [], k)
    else:
        ranked = backend.rank(query, k)
    print(f"\nQ: {query}")
    print("─" * 72)
    if not ranked:
        print("후보 없음 — 저신뢰 컷(점수 임계값·1·2위 격차)으로 확정하지 않습니다.")
        print("→ compliance-check 0단계 인터뷰로 되묻거나 MCP search_law로 폴백하세요.")
        return
    print("[법령 카드 후보]")
    debug = getattr(backend, "_debug", {})
    for rank_n, (i, score) in enumerate(ranked, 1):
        card = cards[i]
        dbg = debug.get(i, {})
        fields = ", ".join(dbg.get("matched") or dbg.get("fields", [])[:2]) or "-"
        print(f"  {rank_n}. [{score:.3f}] {card['law_name']}")
        print(f"     matched fields: {fields}   (base={dbg.get('base', 0):.3f}, "
              f"bonus=+{dbg.get('bonus', 0):.3f})")
        if card.get("candidate_articles"):
            print(f"     후보 조문: {', '.join(card['candidate_articles'])}")
        if card.get("source_refs"):
            print(f"     출처: {', '.join(card['source_refs'][:3])}")
        if card.get("card_source") == "admrul":
            # 감독규정 원문 확정은 법령용 get_law_text(mst)가 아니라 법제처 admrul 직접 경로.
            # 편입 상태는 카드 실측(selection_note) — 11.4 full 편입 후엔 선별 문구가 부정확.
            note = card.get("selection_note", "선별 편입(쟁점 조문 우선, 전 조문 아님)")
            tail = ("→ 원문 확정은 admrul 직접 경로" if "full 편입" in note
                    else "→ 미편입 조문은 MCP search_law 폴백")
            print(f"     행정규칙(감독규정) — 법제처 원문 확정: "
                  f"lawService.do?target=admrul&ID={card.get('lid', '')} "
                  f"· {note} {tail}")
        print(f"     추천 MCP 검색어: search_law("
              f"{json.dumps(assemble_mcp_query(card, query), ensure_ascii=False)})")
    print("\n→ 이 출력은 후보 법령·조문·검색어 추천입니다. "
          "조문 원문 확정과 준법 판단은 MCP/API·compliance-check가 맡습니다.")

# ──────────────────────────────────────────────────────────────────────
# 4. CLI
# ──────────────────────────────────────────────────────────────────────

_OC_BACKENDS = [
    "tfidf", "e5", "e5_passage", "hybrid", "bge_m3", "ko_sroberta",
    "securities_cards", "cards",
]


def _find_env_path():
    """.env 탐색 — 스크립트 폴더 → cwd → cwd 상위(최대 5단계) 순으로 첫 파일.

    Codex 플러그인 캐시처럼 스크립트가 .env 없는 위치로 복제돼 실행되는 경우를
    위해 cwd(보통 프로젝트 루트) 쪽도 본다. 값은 어디에도 출력하지 않는다.
    """
    cands = [os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")]
    d = os.getcwd()
    for _ in range(6):
        cands.append(os.path.join(d, ".env"))
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    for p in cands:
        if os.path.isfile(p):
            return p
    return None


def _load_oc_from_env():
    """LAW_OC 값을 .env에서 읽어 반환 (표준 라이브러리만 사용)."""
    env_path = _find_env_path()
    if env_path:
        with open(env_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("LAW_OC="):
                    return line[len("LAW_OC="):].strip()
    return None


def _load_langsmith_env():
    """.env의 LANGSMITH_* 값을 환경변수로 올린다 (값이 비면 skip, 값 미출력)."""
    env_path = _find_env_path()
    if not env_path:
        return
    with open(env_path, encoding="utf-8") as ef:
        for el in ef:
            el = el.strip()
            for key in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT"):
                if el.startswith(key + "="):
                    val = el[len(key) + 1:].strip()
                    if key == "LANGSMITH_TRACING":
                        val = val.lower()
                    if val:
                        os.environ.setdefault(key, val)
    if (os.environ.get("LANGSMITH_TRACING") == "true"
            and os.environ.get("LANGSMITH_API_KEY")):
        print(f"  LangSmith 트레이싱 활성 (project="
              f"{os.environ.get('LANGSMITH_PROJECT', 'default')})", file=sys.stderr)


def main():
    _load_langsmith_env()

    ap = argparse.ArgumentParser(description="일상어 → 법령 라우팅 RAG 실험")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # collect: 법령 목록 수집
    c = sub.add_parser("collect", help="법제처에서 현행 법령 목록 수집")
    c.add_argument("--oc", required=False, default=None,
                   help="법제처 OC 키 (이메일 아이디). 미지정 시 .env의 LAW_OC= 값을 사용")

    # collect_passages: 제1조 목적조문 수집 (실험 A)
    cp = sub.add_parser("collect_passages",
                        help="실험 A: laws.json의 각 법령에서 제1조 목적조문 수집 (중단 재개 가능)")
    cp.add_argument("--oc", default=None,
                    help="법제처 OC 키. 미지정 시 .env의 LAW_OC= 값을 사용")
    cp.add_argument("--mst-list", default=None, metavar="MST1,MST2,...",
                    help="수집 대상 MST를 쉼표로 지정 (미지정 시 전체 수집)")

    # collect_cards: 법령 카드 생성 (Phase 7) — 제1조 재사용 + 제2조 수집·청킹
    cc = sub.add_parser("collect_cards",
                        help="Phase 7: 전 법령 카드 생성 (제1조 재사용·제2조 수집/청킹·자동 보강)")
    cc.add_argument("--oc", default=None,
                    help="법제처 OC 키. 미지정 시 .env의 LAW_OC 사용. "
                         "없으면 제2조는 캐시(definitions.json)만 쓰고 나머지는 폴백")
    cc.add_argument("--mst-list", default=None, metavar="MST1,MST2,...",
                    help="수집 대상 MST를 쉼표로 지정 (미지정 시 전체)")
    cc.add_argument("--deep", action="store_true",
                    help="Phase 8.2: 증권 딥 대상(data/securities_deep_laws.json) 법령에 "
                         "전 조문 청크 경로 적용 (fetch_deep으로 사전 수집 권장)")

    # fetch_deep: Phase 8.1 증권 딥 대상 법령 전 조문 수집
    fd = sub.add_parser("fetch_deep",
                        help="Phase 8.1: 증권 딥 대상 법령 전 조문 수집 (중단 재개 가능)")
    fd.add_argument("--oc", default=None,
                    help="법제처 OC 키. 미지정 시 .env의 LAW_OC 사용")

    # add_laws: Phase 10.5 신규 법령 증분 반영 (신규 카드만 로컬 인코딩·append)
    al = sub.add_parser("add_laws",
                        help="Phase 10.5: 신규 법령을 증분 반영 (신규 카드만 로컬 인코딩·"
                             ".npy append·cache_key 재계산). 50건 초과 시 중단(대량은 Colab)")
    al.add_argument("--mst-list", required=True, metavar="MST1,MST2,...",
                    help="추가할 법령 MST(법령일련번호)를 쉼표로 지정. "
                         "이미 수록된 mst는 스킵(멱등)")
    al.add_argument("--oc", default=None,
                    help="법제처 OC 키. 미지정 시 .env의 LAW_OC 사용")
    al.add_argument("--max-new", type=int, default=50, metavar="N",
                    help="증분 상한(기본 50). 신규 카드가 이보다 많으면 인코딩 전 중단")

    # add_admrul: Phase 10.12 감독규정(행정규칙) 쟁점 선별 딥 편입
    aa = sub.add_parser("add_admrul",
                        help="Phase 10.12: 감독규정(행정규칙) 6건을 쟁점 선별 딥 카드로 증분 편입 "
                             "(admrul API·신규 카드만 로컬 인코딩·cache_key 재계산). "
                             "총 청크 3,000 초과 시 중단(대량은 Colab)")
    aa.add_argument("--regs", default=None, metavar="PATH",
                    help="편입 대상 목록 JSON. 미지정 시 data/admrul_deep_regs.json")
    aa.add_argument("--oc", default=None,
                    help="법제처 OC 키. 미지정 시 .env의 LAW_OC 사용")
    aa.add_argument("--max-chunks", type=int, default=3000, metavar="N",
                    help="증분 청크 상한(기본 3000). 총 신규 청크가 이보다 많으면 인코딩 전 중단")

    # collect_admrul_full: Phase 11.1 감독규정 6건 full 수집 → Colab 인코딩 입력 파일 생성
    caf = sub.add_parser("collect_admrul_full",
                         help="Phase 11.1: 감독규정 6건 전 조문 full 수집(cap 없음) → "
                              "기편입 청크를 제외한 신규 청크를 JSON 출력(인코딩 없음). "
                              "출력: law-router/data/admrul_full_chunks.json")
    caf.add_argument("--regs", default=None, metavar="PATH",
                     help="편입 대상 목록 JSON. 미지정 시 data/admrul_deep_regs.json")
    caf.add_argument("--oc", default=None,
                     help="법제처 OC 키. 미지정 시 .env의 LAW_OC 사용")
    caf.add_argument("--out", default=None, metavar="PATH",
                     help="출력 JSON 경로. 미지정 시 law-router/data/admrul_full_chunks.json")

    # collect_adjacent_full: Phase 11.2 인접법 딥 승격 — 일반 법률 전 조문 full 수집
    cjf = sub.add_parser("collect_adjacent_full",
                         help="Phase 11.2: 인접법(data/adjacent_deep_laws.json adopted) "
                              "전 조문 full 수집 → 신규 청크 JSON 출력(인코딩 없음). "
                              "출력: law-router/data/adjacent_full_chunks.json")
    cjf.add_argument("--adjacent", default=None, metavar="PATH",
                     help="대상 목록 JSON. 미지정 시 data/adjacent_deep_laws.json")
    cjf.add_argument("--oc", default=None,
                     help="법제처 OC 키. 미지정 시 .env의 LAW_OC 사용")
    cjf.add_argument("--out", default=None, metavar="PATH",
                     help="출력 JSON 경로. 미지정 시 law-router/data/adjacent_full_chunks.json")

    # integrate_phase11: Phase 11.4 Colab 인코딩 산출물 통합 (재임베딩 없음 — 배열 수술만)
    ip = sub.add_parser("integrate_phase11",
                        help="Phase 11.4: Colab 인코딩 산출물(phase11_encode_input.json + "
                             "emb_phase11_new_chunks_f16.npy)을 기존 카드에 통합 "
                             "(배열 수술만 — 모델 로드·재인코딩 없음, cache_key 재계산)")
    ip.add_argument("--input", default=None, metavar="PATH",
                    help="인코딩 입력 JSON. 미지정 시 law-router/data/phase11_encode_input.json")
    ip.add_argument("--emb", default=None, metavar="PATH",
                    help="Colab 산출 .npy. 미지정 시 "
                         "law-router/data/emb_phase11_new_chunks_f16.npy")

    # remove_laws: Phase 11.5 편입 제거 (배열 수술만 — 모델 로드·재인코딩·네트워크 없음)
    rl = sub.add_parser("remove_laws",
                        help="Phase 11.5: 편입 제거(폐지·개정 대응) — 카드 삭제 + 임베딩 "
                             ".npy 행 삭제 + a2 index·cache_key 재계산(배열 수술만 — "
                             "모델 로드·재인코딩·네트워크 없음). 갱신(개정 반영)은 "
                             "remove_laws + add_laws/add_admrul 재수집 조합")
    rl.add_argument("--mst-list", required=True, metavar="ID1,ID2,...",
                    help="제거할 카드 식별자(법령 MST, 행정규칙ID/LID, 또는 카드 id)를 "
                         "쉼표로 지정. 미수록 식별자는 경고 후 스킵(멱등)")

    # fetch_reranker: Phase 10.1 리랭커 온디맨드 (캐시 감지·1회 다운로드, 멱등)
    fr = sub.add_parser("fetch_reranker",
                        help="Phase 10.1: 리랭커(BAAI/bge-reranker-v2-m3) HF 캐시 확인/다운로드")
    fr.add_argument("--check", action="store_true",
                    help="캐시 존재·완전성만 검사(다운로드·모델 로드 없음, 즉시 반환). "
                         "설치됨 exit 0 / 미설치 exit 1")

    # query / answer / eval
    for cmd, hlp in [("query", "질문 하나 검색"),
                     ("answer", "answer 데모 — RAG로 찾고 API로 제1조 확정"),
                     ("eval", "정답셋 채점")]:
        p = sub.add_parser(cmd, help=hlp)
        if cmd in ("query", "answer"):
            p.add_argument("text", help="일상어 질문")
            p.add_argument("-k", type=int, default=5)
        if cmd == "query":
            p.add_argument("--rerank-auto", action="store_true",
                           help="10.1 리랭커 온디맨드: HF 캐시에 리랭커가 있으면 "
                                "--rerank+--rerank-fusion을 켠 것과 동일하게 정밀 재정렬. "
                                "없으면 stderr 안내 후 기본 앵커 모드로 정상 진행")
        if cmd == "answer":
            p.add_argument("--oc", default=None,
                           help="법제처 OC 키. 미지정 시 .env의 LAW_OC 사용, "
                                "그래도 없으면 passages.json 캐시로 폴백")
        if cmd == "eval":
            p.add_argument("--testset", default=None, metavar="PATH",
                           help="외부 JSON 테스트셋 파일. 미지정 시 내장 18문항 사용")
            p.add_argument("--alpha", type=float, default=0.5,
                           help="hybrid 백엔드 alpha (0=tfidf만, 1=e5만). 기본값 0.5")
            p.add_argument("--rerank", action="store_true",
                           help="실험 E: 1단계 top-10을 BAAI/bge-reranker-v2-m3 CrossEncoder로 재정렬. "
                                "지연시간(질의당 ms) 포함 출력")
            p.add_argument("--rerank-fusion", action="store_true",
                           help="9.2 리랭크 융합(옵트인, --rerank와 함께): 1단계 점수와 "
                                "CrossEncoder 점수를 각각 min-max 정규화 후 가중합(w=0.5)으로 정렬")
            p.add_argument("--rerank-gate", action="store_true",
                           help="9.2 리랭크 게이트(옵트인, --rerank와 함께): 1단계 top1-top2 "
                                "격차가 0.05 이상이면 리랭크 생략하고 1단계 top-k 반환")
        p.add_argument("--type-filter", action="store_true",
                       help="실험 A′ 변형1(하드 필터): type=='법률'인 법령만 인덱싱/랭킹. "
                            "시행령·시행규칙·특수법령 노이즈를 코퍼스에서 제외")
        p.add_argument("--type-weight", nargs="?", type=float,
                       const=_DEFAULT_TYPE_W, default=None, metavar="W",
                       help="실험 A′ 변형2(소프트 가중치): 전체 인덱싱하되 최종 점수에 "
                            f"유형별 가중을 곱함. W=기타 법령 하한 가중(기본 {_DEFAULT_TYPE_W}, "
                            "법률=1.0, 대통령령=(1+W)/2). --type-filter와 배타적")
        # 기본값은 cards — 동봉 임베딩(emb_cards_*.npy float16)과 짝. e5 등 다른
        # 백엔드는 동봉 임베딩이 없어 5,602건을 처음부터 재인코딩(수 분 행)한다.
        # e5/hybrid 등은 실험용(EXPERIMENTS.md)이며 반드시 명시적으로 --backend 지정.
        p.add_argument("--backend", default="cards", choices=_OC_BACKENDS)
        p.add_argument("--model", default=_DEFAULT_MODEL, metavar="MODEL_HF_ID",
                       help=(f"임베딩 모델 HF ID. e5/e5_passage 백엔드에서만 적용. "
                             f"미지정 시 기본값={_DEFAULT_MODEL}. "
                             f"예) BAAI/bge-m3  jhgan/ko-sroberta-multitask"))
        p.add_argument("--fold-legal", action="store_true",
                       help="cards 백엔드: legal_vector(용어 필드)를 접어 단순화 "
                            "(제2조 청크와 중복 시 접기 A/B 비교용, 7.4)")
        p.add_argument("--anchor", action="store_true",
                       help="9.1 cards 백엔드: 도메인 앵커 부스트 옵트인. 콜로퀄 트리거"
                            "(광고·손실보전·부당권유·약관 등) 매칭 시 정답 법령 카드에 "
                            "가산. 미지정 시 무변화")
        p.add_argument("--sample", action="store_true", help="내장 80개 법령으로 실행")

    args = ap.parse_args()

    # ── collect ──
    if args.cmd == "collect":
        oc = args.oc or _load_oc_from_env()
        if not oc:
            sys.exit("[오류] OC 키가 필요합니다. --oc 또는 .env의 LAW_OC= 에 입력하세요.")
        collect(oc, os.path.join(DATA_DIR, "laws.json"))
        return

    # ── collect_passages ──
    if args.cmd == "collect_passages":
        oc = args.oc or _load_oc_from_env()
        if not oc:
            sys.exit("[오류] OC 키가 필요합니다. --oc 또는 .env의 LAW_OC= 에 입력하세요.")
        mst_wl = None
        if args.mst_list:
            mst_wl = set(m.strip() for m in args.mst_list.split(",") if m.strip())
            print(f"  수집 대상: {len(mst_wl)}개 MST (whitelist 모드)")
        collect_passages(
            oc=oc,
            laws_path=os.path.join(DATA_DIR, "laws.json"),
            out_path=os.path.join(DATA_DIR, "passages.json"),
            mst_whitelist=mst_wl,
        )
        return

    # ── collect_cards ──
    if args.cmd == "collect_cards":
        oc = args.oc or _load_oc_from_env()  # 없으면 제2조는 캐시/폴백 (키 없이도 조립)
        mst_wl = None
        if args.mst_list:
            mst_wl = set(m.strip() for m in args.mst_list.split(",") if m.strip())
            print(f"  수집 대상: {len(mst_wl)}개 MST (whitelist 모드)")
        if not oc:
            print("  [주의] OC 키 없음 — 제2조 신규 조회 없이 캐시/폴백으로 카드 조립")
        # --deep: securities_deep_laws.json의 MST 집합을 딥 경로로 처리
        deep_wl = None
        if getattr(args, "deep", False):
            if not os.path.exists(DEEP_LAWS_PATH):
                sys.exit(f"[오류] {DEEP_LAWS_PATH} 없음. "
                         "먼저 data/securities_deep_laws.json이 필요합니다.")
            with open(DEEP_LAWS_PATH, encoding="utf-8") as _df:
                deep_wl = {str(l["mst"]) for l in json.load(_df) if l.get("mst")}
            print(f"  딥 경로: {len(deep_wl)}개 MST (securities_deep_laws.json)")
        collect_cards(
            oc=oc,
            laws_path=os.path.join(DATA_DIR, "laws.json"),
            passages_path=os.path.join(DATA_DIR, "passages.json"),
            definitions_path=os.path.join(DATA_DIR, "definitions.json"),
            out_path=CARDS_PATH,
            mst_whitelist=mst_wl,
            deep_whitelist=deep_wl,
        )
        return

    # ── fetch_deep ──
    if args.cmd == "fetch_deep":
        oc = args.oc or _load_oc_from_env()
        if not oc:
            sys.exit("[오류] OC 키가 필요합니다. --oc 또는 .env의 LAW_OC= 에 입력하세요.")
        fetch_deep_articles(
            oc=oc,
            deep_laws_path=DEEP_LAWS_PATH,
            cache_path=os.path.join(DATA_DIR, "definitions.json"),
        )
        return

    # ── add_laws (Phase 10.5) ──
    if args.cmd == "add_laws":
        oc = args.oc or _load_oc_from_env()
        if not oc:
            sys.exit("[오류] OC 키가 필요합니다. --oc 또는 .env의 LAW_OC= 에 입력하세요.")
        mst_list = [m for m in (args.mst_list or "").split(",")]
        add_laws(oc=oc, mst_list=mst_list, cards_path=CARDS_PATH,
                 max_new=getattr(args, "max_new", 50))
        return

    if args.cmd == "add_admrul":
        oc = args.oc or _load_oc_from_env()
        if not oc:
            sys.exit("[오류] OC 키가 필요합니다. --oc 또는 .env의 LAW_OC= 에 입력하세요.")
        add_admrul(oc=oc, regs_path=(args.regs or ADMRUL_REGS_PATH),
                   cards_path=CARDS_PATH, max_chunks=getattr(args, "max_chunks", 3000))
        return

    # ── collect_admrul_full (Phase 11.1) ──
    if args.cmd == "collect_admrul_full":
        oc = args.oc or _load_oc_from_env()
        if not oc:
            sys.exit("[오류] OC 키가 필요합니다. --oc 또는 .env의 LAW_OC= 에 입력하세요.")
        add_admrul_full(oc=oc, regs_path=(args.regs or ADMRUL_REGS_PATH),
                        cards_path=CARDS_PATH, out_path=getattr(args, "out", None))
        return

    # ── collect_adjacent_full (Phase 11.2) ──
    if args.cmd == "collect_adjacent_full":
        oc = args.oc or _load_oc_from_env()
        if not oc:
            sys.exit("[오류] OC 키가 필요합니다. --oc 또는 .env의 LAW_OC= 에 입력하세요.")
        add_adjacent_full(oc=oc, adjacent_path=(getattr(args, "adjacent", None)
                                                or ADJACENT_DEEP_PATH),
                          cards_path=CARDS_PATH, out_path=getattr(args, "out", None))
        return

    # ── integrate_phase11 (Phase 11.4) ──
    if args.cmd == "integrate_phase11":
        integrate_phase11(input_path=getattr(args, "input", None),
                          emb_path=getattr(args, "emb", None), cards_path=CARDS_PATH)
        return

    # ── remove_laws (Phase 11.5) — OC 키·모델 불필요(배열 수술만) ──
    if args.cmd == "remove_laws":
        ids = [m for m in (args.mst_list or "").split(",")]
        remove_laws(id_list=ids, cards_path=CARDS_PATH)
        return

    # ── fetch_reranker (Phase 10.1) ──
    if args.cmd == "fetch_reranker":
        if getattr(args, "check", False):
            # 순수 파일시스템 검사 — 모델 import/로드 없이 즉시 반환
            if _reranker_cache_ok():
                print(f"리랭커 설치됨: {Reranker.MODEL} (HF 캐시 존재)")
                return
            print(f"리랭커 미설치: {Reranker.MODEL} — "
                  f"'python law_router.py fetch_reranker'로 1회 다운로드하세요")
            sys.exit(1)
        # 플래그 없음: CrossEncoder 인스턴스화로 1회 다운로드(이미 있으면 캐시, 멱등)
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            sys.exit("[오류] pip install sentence-transformers")
        already = _reranker_cache_ok()
        print(f"리랭커 {'캐시 확인' if already else '다운로드'} 중: {Reranker.MODEL} ...",
              file=sys.stderr)
        CrossEncoder(Reranker.MODEL)  # 다운로드/캐시 로드
        print(f"리랭커 준비 완료: {Reranker.MODEL} "
              f"({'캐시 사용' if already else '다운로드 완료'})")
        return

    # ── query / eval ──
    cards = None

    # 실험 A′: 유형 필터/가중치 (배타적)
    type_filter = getattr(args, "type_filter", False)
    type_weight = getattr(args, "type_weight", None)
    if type_filter and type_weight is not None:
        sys.exit("[오류] --type-filter 와 --type-weight 는 동시에 사용할 수 없습니다.")

    fold_legal = getattr(args, "fold_legal", False)

    if args.backend == "securities_cards":
        if type_filter or type_weight is not None:
            sys.exit("[오류] securities_cards 백엔드는 --type-filter/--type-weight 대상이 아닙니다.")
        cards = load_securities_cards()
        laws = [
            {
                "name": c["law_name"],
                "type": "domain_card",
                "mst": "",
                "lawId": "",
                "article": c["article"],
            }
            for c in cards
        ]
        names = [c["law_name"] for c in cards]
        cache_key = hashlib.md5("".join(securities_card_text(c) for c in cards).encode()).hexdigest()[:8]
    elif args.backend == "cards":
        if type_filter or type_weight is not None:
            sys.exit("[오류] cards 백엔드는 --type-filter/--type-weight 대상이 아닙니다.")
        cards = load_cards()
        laws = [
            {"name": c["law_name"], "type": c.get("law_type", ""),
             "mst": c.get("mst", ""), "lawId": c.get("law_id", "")}
            for c in cards
        ]
        names = [c["law_name"] for c in cards]
        cache_key = cards_cache_key(cards, fold_legal=fold_legal)
    else:
        laws = load_laws(args.sample)
        if type_filter:
            _before = len(laws)
            laws = [l for l in laws if l.get("type") == "법률"]
            if not laws:
                sys.exit("[오류] --type-filter: type=='법률' 법령이 0건입니다.")
            print(f"  → --type-filter: type=='법률' {len(laws)}/{_before}건만 인덱싱 "
                  f"(하드 필터, cache_key 자연 변경)")

        names = [l["name"] for l in laws]
        cache_key = ("sample" if args.sample else
                     hashlib.md5("".join(names).encode()).hexdigest()[:8])
    alpha = getattr(args, "alpha", 0.5)
    model = getattr(args, "model", _DEFAULT_MODEL)
    if args.backend == "securities_cards" and model == _DEFAULT_MODEL:
        model = SECURITIES_CARDS_MODEL
    model_tag = f", model={model}" if model != _DEFAULT_MODEL else ""
    corpus_label = ("증권 카드" if args.backend == "securities_cards"
                    else "법령 카드" if args.backend == "cards" else "법령")
    print(f"{corpus_label} {len(names)}개 로드, backend={args.backend}"
          + (f", alpha={alpha}" if args.backend == "hybrid" else "")
          + (", fold_legal" if args.backend == "cards" and fold_legal else "")
          + model_tag)
    backend = build_backend(
        args.backend, names, cache_key, laws=laws, alpha=alpha, model=model,
        cards=cards, fold_legal=fold_legal, anchor=getattr(args, "anchor", False))

    # 실험 A′ 변형2: 소프트 가중치 래핑 (캐시 재사용, base 위에 재정렬만 추가)
    if type_weight is not None:
        types = [l.get("type", "") for l in laws]
        backend = TypeWeightBackend(backend, types, w_floor=type_weight)

    if args.cmd == "eval":
        testset_path = getattr(args, "testset", None)
        reranker = None
        if getattr(args, "rerank", False):
            # cards는 top-20 재정렬(7.3), 그 외 백엔드는 기존 top-10 유지
            top_n = 20 if args.backend == "cards" else 10
            # Phase 8.3: cards 백엔드는 카드 본문(~1500자)으로 리랭크 (법령명 오배선 수정)
            text_fn = None
            if args.backend == "cards" and cards is not None:
                _cards_ref = cards  # 클로저 캡처
                def text_fn(i):
                    card = _cards_ref[i]
                    parts = [
                        card.get("law_name", ""),
                        card.get("article1_text", ""),
                    ]
                    parts.extend(card.get("article2_chunks", [])[:3])  # 상위 3청크
                    return " ".join(p for p in parts if p)[:1500]
            reranker = Reranker(backend, top_n=top_n, text_fn=text_fn,
                                fusion=getattr(args, "rerank_fusion", False),
                                gate=getattr(args, "rerank_gate", False))
        run_eval(backend, names, testset_path=testset_path, reranker=reranker,
                 cards=cards if args.backend == "cards" else None)
    elif args.cmd == "answer":
        if args.backend in ("securities_cards", "cards"):
            sys.exit(f"[오류] {args.backend}는 answer 데모 대상이 아닙니다. query로 후보·MCP 검색어를 확인하세요.")
        oc = args.oc or _load_oc_from_env()
        answer(backend, laws, args.text, k=args.k, oc=oc)
    else:
        if args.backend == "securities_cards":
            query_securities_cards(backend, cards, args.text, k=args.k)
            return
        if args.backend == "cards":
            reranker = _reranker_for_query(args, backend, cards)
            query_cards(backend, cards, args.text, k=args.k,
                        reranker=reranker, names=names)
            return
        print(f"\nQ: {args.text}")
        reranker = _reranker_for_query(args, backend, None)
        ranked = (reranker.rerank(args.text, names, args.k)[0]
                  if reranker is not None else backend.rank(args.text, args.k))
        for rank_n, (i, score) in enumerate(ranked, 1):
            law = laws[i]
            extra = f"  (mst={law['mst']})" if law.get("mst") else ""
            print(f"  {rank_n}. [{score:.3f}] {law['name']}{extra}")
        print("\n→ 다음 단계: 이 법령명/mst로 korean-law-mcp의 get_law_text 호출 (원문은 API가 보증)")

if __name__ == "__main__":
    main()
