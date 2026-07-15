#!/usr/bin/env python3
"""SessionStart 훅: 빠른 상태 점검 (--full 플래그로 전수검증 겸용).

불변식:
  - stdout 일반 텍스트 금지 — Codex command hook 출력은 사용자 화면이나
    모델 입력으로 안정적으로 전달되지 않음
  - 항상 exit 0 — 어떤 예외 상황에서도 세션을 차단하지 않음
  - 모든 진단·경고는 stderr로만 출력

사용:
  python3 session_start.py                       # 기본 점검
  python3 session_start.py --full                # 전수검증 (health-check 스킬이 호출)

플랫폼 참고:
  hooks.json 의 인터프리터 탐색 루프(for i in python3 python py)는 bash 전용이다.
  Windows cmd 환경에서는 동작하지 않으며, Windows 지원은 Phase 3 실증 예정이다.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request

# ─────────────────────────────────────────────
# 상수
# ─────────────────────────────────────────────

# 법제처 API 규약: 브라우저 User-Agent (law-router 규약과 통일)
_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36"
)

# 법제처 열린 API 기본 URL
_LAW_API = "https://www.law.go.kr/DRF/lawService.do"

# LAW_OC 플레이스홀더 값
_PLACEHOLDER = "YOUR_LAW_OC_KEY"

# 참조 법령 맵 — SKILL.md의 법령 맵과 동일하게 유지
# (SKILL.md 변경 시 이 목록도 함께 갱신)
LAW_MAP = [
    {
        "name": "금융소비자 보호에 관한 법률",
        "mst": "277247",
        "jo": "22",
        "desc": "광고 관련 준수사항 (이익보장·손실보전 오인 광고 금지)",
    },
    {
        "name": "금융소비자 보호에 관한 법률",
        "mst": "277247",
        "jo": "19",
        "desc": "적합성 원칙 및 설명의무",
    },
    {
        "name": "금융소비자 보호에 관한 법률",
        "mst": "277247",
        "jo": "21",
        "desc": "부당권유 금지",
    },
    {
        "name": "자본시장과 금융투자업에 관한 법률",
        "mst": "273695",
        "jo": "55",
        "desc": "손실보전 등의 금지",
    },
    {
        "name": "자본시장과 금융투자업에 관한 법률",
        "mst": "273695",
        "jo": "49",
        "desc": "부당권유 행위 금지",
    },
]


# ─────────────────────────────────────────────
# 내부 헬퍼
# ─────────────────────────────────────────────

def _warn(msg: str) -> None:
    """stderr 전용 출력. stdout에는 절대 쓰지 않는다."""
    print(f"[session_start] {msg}", file=sys.stderr, flush=True)


def _mcp_json_path() -> str:
    """src/.mcp.json 경로를 반환한다.

    이 스크립트는 src/hooks/session_start.py 에 위치하므로
    ../.mcp.json 이 src/.mcp.json 에 해당한다.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "..", ".mcp.json")


def _read_law_oc() -> "str | None":
    """src/.mcp.json 에서 LAW_OC 값을 읽는다. 실패 시 None 반환."""
    path = _mcp_json_path()
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data.get("korean-law", {}).get("env", {}).get("LAW_OC")
    except Exception as exc:
        _warn(f".mcp.json 읽기 실패: {exc}")
        return None


def _http_get(url: str, timeout: int = 3) -> "tuple[bool, str]":
    """HTTP GET 요청. (성공여부, 메시지) 반환."""
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            _ = resp.read(512)  # 첫 512바이트만 소비 (대용량 응답 방지)
        return True, "ok"
    except urllib.error.HTTPError as exc:
        return False, f"HTTP {exc.code}"
    except urllib.error.URLError as exc:
        return False, str(exc.reason)
    except Exception as exc:
        return False, str(exc)


def _ping_api(oc_key: str, timeout: int = 3) -> bool:
    """법제처 API에 1회 핑 (금소법 법령 메타데이터 조회)."""
    url = f"{_LAW_API}?OC={oc_key}&target=law&MST=277247&type=JSON"
    ok, msg = _http_get(url, timeout=timeout)
    if ok:
        _warn("법제처 API 핑 성공.")
    else:
        _warn(f"법제처 API 핑 실패: {msg}")
    return ok


def _check_article(oc_key: str, mst: str, jo: str, timeout: int = 5) -> bool:
    """특정 법령 조문이 API로 접근 가능한지 확인한다."""
    # 조문 번호는 조번호 4자리 + 가지번호 2자리 = 총 6자리 (법제처 API 형식, 제22조 → 002200)
    jo_padded = jo.zfill(4) + "00"
    url = f"{_LAW_API}?OC={oc_key}&target=law&MST={mst}&JO={jo_padded}&type=JSON"
    ok, _msg = _http_get(url, timeout=timeout)
    return ok


# ─────────────────────────────────────────────
# 점검 루틴
# ─────────────────────────────────────────────

def run_basic_check() -> dict:
    """기본 모드: 플레이스홀더 감지·API 핑·npx 확인."""
    checks: dict = {}

    # 1. LAW_OC 상태 확인
    law_oc = _read_law_oc()
    if law_oc is None:
        _warn(
            "경고: .mcp.json 에서 LAW_OC 를 읽지 못했습니다. "
            "`python3 src/scripts/setup_wizard.py` 로 키를 설정하세요."
        )
        checks["law_oc"] = "missing"
    elif law_oc.strip() in (_PLACEHOLDER, ""):
        _warn(
            "경고: LAW_OC 가 플레이스홀더 상태입니다. "
            "`python3 src/scripts/setup_wizard.py` 로 실제 API 키를 입력하세요."
        )
        checks["law_oc"] = "placeholder"
    else:
        checks["law_oc"] = "set"
        # 2. 법제처 API 핑 (키가 설정된 경우만)
        ping_ok = _ping_api(law_oc, timeout=3)
        checks["api_ping"] = "ok" if ping_ok else "failed"
        if not ping_ok:
            _warn(
                "경고: 법제처 API 에 접근할 수 없습니다. "
                "네트워크 연결 또는 API 키를 확인하세요. 세션은 정상 진행됩니다."
            )

    # 3. npx 존재 확인 (MCP 서버 실행에 필요)
    npx_ok = shutil.which("npx") is not None
    checks["npx"] = "ok" if npx_ok else "missing"
    if npx_ok:
        _warn("npx 확인 완료.")
    else:
        _warn(
            "경고: npx 를 찾을 수 없습니다. "
            "Node.js 및 npx 가 설치되어 있는지 확인하세요 (MCP 서버 실행 불가)."
        )

    return {"mode": "basic", "checks": checks}


def run_full_check(law_oc: "str | None") -> dict:
    """전수검증 모드: LAW_MAP 의 모든 조문에 대해 API 접근을 확인한다."""
    law_map_results = []

    if not law_oc or law_oc.strip() in (_PLACEHOLDER, ""):
        _warn("전수검증: LAW_OC 미설정 — 법령 조회를 건너뜁니다.")
        return {"mode": "full", "law_map_skipped": True, "law_map": []}

    _warn(f"전수검증: LAW_MAP {len(LAW_MAP)} 건 조회 시작 (요청 간 0.2 초 대기)...")

    for entry in LAW_MAP:
        name = entry["name"]
        mst = entry["mst"]
        jo = entry["jo"]
        desc = entry["desc"]

        _warn(f"  조회: {name} 제{jo}조 ({desc})...")
        ok = _check_article(law_oc, mst, jo, timeout=5)
        status = "ok" if ok else "failed"
        _warn(f"  → {status}")

        law_map_results.append(
            {
                "name": name,
                "mst": mst,
                "jo": jo,
                "desc": desc,
                "status": status,
            }
        )
        time.sleep(0.2)  # 법제처 API 규약: 요청 간 0.2 초 대기

    ok_count = sum(1 for r in law_map_results if r["status"] == "ok")
    _warn(f"전수검증 완료: {ok_count}/{len(LAW_MAP)} 조문 접근 가능.")

    return {"mode": "full", "law_map": law_map_results}


def _save_health_json(data: dict) -> None:
    """${PLUGIN_DATA}/health.json 에 결과를 기록한다. 실패는 무시."""
    plugin_data = os.environ.get("PLUGIN_DATA")
    if not plugin_data:
        return
    try:
        os.makedirs(plugin_data, exist_ok=True)
        path = os.path.join(plugin_data, "health.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
    except Exception as exc:
        _warn(f"health.json 저장 실패 (무시): {exc}")


def _label(status: str) -> str:
    """사용자에게 보여줄 짧은 상태 라벨."""
    return {
        "ok": "정상",
        "set": "설정됨",
        "failed": "실패",
        "missing": "없음",
        "placeholder": "미설정",
    }.get(status, status)


def _emit_health_summary(health: dict) -> None:
    """세션 시작 훅에서 현재 상황을 한눈에 읽을 수 있게 요약한다."""
    for line in _format_health_summary_lines(health):
        _warn(line)


def _format_health_summary_lines(health: dict) -> list[str]:
    """사용자에게 보여줄 짧은 상태 요약 라인."""
    checks = health.get("checks", {})
    law_oc = checks.get("law_oc", "missing")
    api_ping = checks.get("api_ping")
    npx = checks.get("npx", "missing")

    problems = []
    if law_oc != "set":
        problems.append("LAW_OC 미설정")
    if api_ping == "failed":
        problems.append("법제처 API 연결 실패")
    if npx != "ok":
        problems.append("npx 없음")
    if health.get("law_map_skipped"):
        problems.append("조문 전수검증 건너뜀")
    failed_articles = [
        r for r in health.get("law_map", [])
        if r.get("status") not in ("ok", None)
    ]
    if failed_articles:
        problems.append(f"조문 {len(failed_articles)}건 실패")

    lines = []
    if problems:
        lines.append("현재 상황: " + ", ".join(problems) + " — 세션은 계속 사용할 수 있습니다.")
    else:
        lines.append("현재 상황: 기본 점검 통과 — 세션을 사용할 수 있습니다.")

    lines.append(f"  - LAW_OC: {_label(law_oc)}")
    if api_ping is not None:
        lines.append(f"  - 법제처 API: {_label(api_ping)}")
    lines.append(f"  - npx: {_label(npx)}")

    if health.get("mode") == "full":
        law_map = health.get("law_map", [])
        if health.get("law_map_skipped"):
            lines.append("  - LAW_MAP: 건너뜀")
        elif law_map:
            ok_count = sum(1 for r in law_map if r.get("status") == "ok")
            lines.append(f"  - LAW_MAP: {ok_count}/{len(law_map)}건 접근 가능")

    return lines


# ─────────────────────────────────────────────
# 진입점
# ─────────────────────────────────────────────

def main() -> int:
    """항상 0 을 반환한다. 세션을 절대 차단하지 않는다."""
    try:
        # argparse 미사용: --help 가 stdout 에 출력하고 SystemExit(0) 를 던져
        # stdout 금지·exit 0 불변식을 깰 수 있다. sys.argv 직접 검사로 대체.
        full_mode = "--full" in sys.argv[1:]
        if full_mode:
            _warn("=== 전수검증 모드 (--full) ===")
            basic = run_basic_check()
            law_oc = _read_law_oc()
            full = run_full_check(law_oc)
            health: dict = {
                "mode": "full",
                "checks": basic.get("checks", {}),
                **{k: v for k, v in full.items() if k != "mode"},
            }
        else:
            _warn("=== 기본 상태 점검 ===")
            health = run_basic_check()

        _save_health_json(health)
        _emit_health_summary(health)
        _warn("=== 상태 점검 완료 ===")

    except (Exception, SystemExit) as exc:
        # top-level 안전망 — Exception 및 SystemExit 모두 포착해 세션을 막지 않는다
        _warn(f"상태 점검 중 예기치 않은 오류 발생 (무시, 세션 계속): {type(exc).__name__}")

    return 0  # 항상 exit 0


if __name__ == "__main__":
    sys.exit(main())
