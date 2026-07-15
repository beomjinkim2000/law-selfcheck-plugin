#!/usr/bin/env python3
"""
설치 마법사 — 카카오페이증권 증권법 준법 점검 플러그인

실행 방법:
  python3 src/scripts/setup_wizard.py
  py -3 src/scripts/setup_wizard.py   (Windows)
"""

import getpass
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import urllib.error

# ── 경로 상수 ──────────────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.dirname(_SCRIPT_DIR)
_MCP_JSON_PATH = os.path.join(_SRC_DIR, ".mcp.json")
_ROUTER_DATA_DIR = os.path.join(_SRC_DIR, "router", "data")

# 법제처 API 핑 엔드포인트 (법령 검색 — 결과 없어도 200이면 키 유효)
_LAW_API_PING_URL = (
    "https://www.law.go.kr/DRF/lawSearch.do"
    "?OC={oc}&target=law&type=JSON&query=test&display=1"
)
_BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
_API_TIMEOUT = 3  # 초

# 플레이스홀더 값 (마법사가 교체 대상으로 인식하는 값)
_PLACEHOLDER = "YOUR_LAW_OC_KEY"


# ── 출력 헬퍼 ──────────────────────────────────────────────────────────────

def _print_header() -> None:
    print()
    print("=" * 60)
    print("  카카오페이증권 증권법 준법 점검 플러그인 — 설치 마법사")
    print("=" * 60)
    print()


def _print_section(title: str) -> None:
    print()
    print(f"[{title}]")
    print("-" * 40)


def _ok(msg: str) -> None:
    print(f"  ✓ {msg}")


def _warn(msg: str) -> None:
    print(f"  ⚠  {msg}")


def _err(msg: str) -> None:
    print(f"  ✗ {msg}")


# ── 1단계: API 키 입력 ─────────────────────────────────────────────────────

def step_input_api_key() -> str:
    _print_section("법제처 API 키 입력")

    print()
    print("  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    print("  !  경고: API 키를 AI 채팅에 붙여넣지 마세요.  !")
    print("  !  이 터미널 프롬프트에만 직접 입력하세요.    !")
    print("  !  채팅 입력 시 logs/ 에 키가 그대로 남아     !")
    print("  !  제출물에 포함될 수 있습니다.               !")
    print("  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    print()
    print("  법제처 Open API 신청 주소:")
    print("  https://www.law.go.kr/LSW/openApiInfo.do")
    print()

    print("  ※ 보안을 위해 입력하는 키는 화면에 표시되지 않습니다.")
    print("    (아무것도 안 쳐지는 것처럼 보여도 정상 — 입력 후 Enter)")
    print()

    while True:
        try:
            key = getpass.getpass("  법제처 API 키(OC 값)를 입력하세요: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            print("  취소되었습니다.")
            sys.exit(0)

        if not key:
            _warn("빈 값입니다. 다시 입력해 주세요.")
            continue

        if key == _PLACEHOLDER:
            _warn("플레이스홀더 값은 사용할 수 없습니다. 실제 키를 입력하세요.")
            continue

        return key


# ── 2단계: .mcp.json 에 키 저장 ───────────────────────────────────────────

def step_write_mcp_json(oc_key: str) -> None:
    _print_section(".mcp.json 업데이트")

    if not os.path.isfile(_MCP_JSON_PATH):
        _err(f".mcp.json 파일을 찾을 수 없습니다: {_MCP_JSON_PATH}")
        sys.exit(1)

    # JSON 파싱으로 읽기
    with open(_MCP_JSON_PATH, "r", encoding="utf-8") as fh:
        try:
            config = json.load(fh)
        except json.JSONDecodeError as exc:
            _err(f".mcp.json 파싱 실패: {exc}")
            sys.exit(1)

    # LAW_OC 키 찾아서 교체 (구조 보존)
    updated = False
    for _server_name, server_cfg in config.items():
        env = server_cfg.get("env", {})
        if "LAW_OC" in env:
            env["LAW_OC"] = oc_key
            updated = True

    if not updated:
        _warn(".mcp.json 에서 LAW_OC 항목을 찾지 못했습니다. 수동으로 확인하세요.")
    else:
        # 들여쓰기 2칸, 마지막 개행 유지
        new_content = json.dumps(config, ensure_ascii=False, indent=2) + "\n"
        with open(_MCP_JSON_PATH, "w", encoding="utf-8") as fh:
            fh.write(new_content)
        _ok(f".mcp.json 에 키를 저장했습니다: {_MCP_JSON_PATH}")


# ── 3단계: 법제처 API 핑 ──────────────────────────────────────────────────

def step_ping_api(oc_key: str) -> bool:
    _print_section("법제처 API 키 유효성 확인")

    url = _LAW_API_PING_URL.format(oc=oc_key)
    req = urllib.request.Request(url, headers={"User-Agent": _BROWSER_UA})

    try:
        with urllib.request.urlopen(req, timeout=_API_TIMEOUT) as resp:
            status = resp.getcode()
            resp.read()  # 응답 본문 소비
    except urllib.error.HTTPError as exc:
        _err(f"API 핑 실패 — HTTP {exc.code}: {exc.reason}")
        _warn("키를 확인하거나 네트워크 연결 상태를 점검하세요.")
        return False
    except urllib.error.URLError as exc:
        _err(f"API 핑 실패 — 네트워크 오류: {exc.reason}")
        _warn("인터넷 연결을 확인하세요. 키는 .mcp.json 에 저장되었습니다.")
        return False
    except Exception as exc:  # noqa: BLE001
        # 예외 메시지에 키 포함 URL이 섞일 수 있으므로 타입명만 출력한다
        _err(f"API 핑 중 예외 발생: {type(exc).__name__}")
        return False

    if status == 200:
        _ok("API 정상 응답 (HTTP 200)")
        return True
    else:
        _warn(f"API 응답 코드 {status} — 키를 재확인하세요.")
        return False


# ── 4단계: npx 존재 확인 ──────────────────────────────────────────────────

def step_check_npx() -> None:
    _print_section("npx 설치 확인")

    npx_path = shutil.which("npx")
    if npx_path:
        _ok(f"npx 발견: {npx_path}")
        try:
            result = subprocess.run(
                ["npx", "--version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            version = result.stdout.strip()
            if version:
                _ok(f"npx 버전: {version}")
        except Exception:  # noqa: BLE001
            pass
    else:
        _err("npx 를 찾을 수 없습니다.")
        print()
        print("  npx 는 MCP 서버(korean-law-mcp) 구동에 필요합니다.")
        print("  Node.js 를 설치하면 npx 가 함께 제공됩니다:")
        print("  https://nodejs.org/")
        print()
        _warn("npx 설치 후 마법사를 다시 실행하거나, MCP 서버를 수동으로 설정하세요.")


# ── 5단계: 법령 라우터(RAG) 자동 설치 ─────────────────────────────────────

def _find_interpreter():
    """설치에 쓸 파이썬 인터프리터를 찾는다(크로스플랫폼, 윈도우 포함).

    마법사를 실행 중인 바로 그 파이썬(`sys.executable`)을 최우선으로 쓴다 —
    윈도우에서 `py`와 `python`이 서로 다른 버전을 가리켜 설치 대상과 실행
    파이썬이 갈리는 문제를 원천 차단한다. 그다음 python3 → python → py 폴백.

    반환: 인터프리터 경로/이름(str) 또는 없으면 None.
    """
    if sys.executable:
        return sys.executable
    for interp in ("python3", "python", "py"):
        if shutil.which(interp):
            return interp
    return None


def _sentence_transformers_installed(interp: str) -> bool:
    """주어진 인터프리터로 sentence_transformers 임포트 가능 여부를 확인한다."""
    try:
        result = subprocess.run(
            [interp, "-c", "import sentence_transformers"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception:  # noqa: BLE001
        return False
    return result.returncode == 0


def _pip_install(interp: str, user: bool) -> bool:
    """`<interp> -m pip install [--user] sentence-transformers` 를 실행한다.

    성공(returncode 0)하면 True. 다운로드가 크므로 timeout 900초.
    예외/실패는 False 로 흡수한다(마법사를 죽이지 않는다).
    """
    cmd = [interp, "-m", "pip", "install"]
    if user:
        cmd.append("--user")
    cmd.append("sentence-transformers")
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=900,
        )
    except Exception as exc:  # noqa: BLE001
        _warn(f"설치 실행 중 예외: {type(exc).__name__}")
        return False
    return result.returncode == 0


def step_setup_rag() -> None:
    """법령 라우터(RAG) 자동 설치 단계.

    왜 자동 설치인가: 감독규정은 MCP 원문 조회 불가(행정규칙) → RAG 딥 카드가
    유일 소스라 기본 설치. (기존엔 '점검만' 했으나, 감독규정 판정 근거 확보를
    위해 sentence-transformers 를 자동으로 설치한다. 실패해도 MCP 폴백으로
    법률 점검은 정상 동작하므로 마법사는 계속 진행한다.)
    """
    _print_section("법령 라우터(RAG) 설치")

    # 0) 인터프리터 탐색 (python3 → python → py, 크로스플랫폼)
    interp = _find_interpreter()
    if interp is None:
        _err("python 인터프리터(python3/python/py)를 찾을 수 없습니다.")
        _warn("RAG 를 사용하려면 Python 설치 후 마법사를 다시 실행하세요 (MCP 폴백은 정상).")
        return

    # 1) 동봉 임베딩(.npy) 존재 여부
    emb_files = glob.glob(os.path.join(_ROUTER_DATA_DIR, "emb_cards_*.npy"))
    emb_ok = bool(emb_files)

    # 2) sentence-transformers 이미 설치되어 있으면 재설치하지 않음
    if _sentence_transformers_installed(interp):
        if emb_ok:
            _ok("RAG 준비됨 — 동봉 임베딩 재사용 (첫 실행 시 모델 가중치만 자동 다운로드)")
        else:
            _warn("모델 라이브러리는 있으나 동봉 임베딩(.npy)이 없습니다")
            print()
            print("  첫 query 시 대량 재인코딩이 발생할 수 있습니다.")
            print(f"  {_ROUTER_DATA_DIR} 에 emb_cards_*.npy 포함 여부를 확인하세요.")
    else:
        # 3) 미설치 → 자동 설치 시도
        print()
        print("  sentence-transformers 설치 중… (수백 MB, 수 분 걸릴 수 있습니다)")
        print("  감독규정(행정규칙)은 MCP 원문 조회가 불가해 RAG 딥 카드가 유일한")
        print("  판정 근거입니다 — 그래서 기본 설치합니다.")
        print()

        installed = _pip_install(interp, user=False)
        if not installed:
            # 권한 오류 등 → --user 로 1회 재시도
            _warn("기본 설치 실패 — --user 옵션으로 재시도합니다…")
            installed = _pip_install(interp, user=True)

        if installed and _sentence_transformers_installed(interp):
            _ok("RAG 설치 완료 — 동봉 임베딩 재사용, 모델 가중치는 첫 실행 시 자동 다운로드")
            if not emb_ok:
                print()
                _warn("다만 동봉 임베딩(.npy)이 없어 첫 query 시 대량 재인코딩이 발생할 수 있습니다.")
                print(f"  {_ROUTER_DATA_DIR} 에 emb_cards_*.npy 포함 여부를 확인하세요.")
        else:
            # 4) 둘 다 실패 → 안내 후 계속 진행 (폴백 유지)
            _warn("RAG 자동 설치 실패 — 수동으로 설치할 수 있습니다:")
            print()
            print(f"    {interp} -m pip install sentence-transformers")
            print(f"    # 권한 오류 시: {interp} -m pip install --user sentence-transformers")
            print("    (macOS 시스템 python3에서는 --user 가 필요할 수 있습니다)")
            print()
            print("  설치에 실패해도 법률 점검은 MCP(search_law)로 정상 동작합니다.")
            print("  다만 감독규정(행정규칙) 커버는 RAG 딥 카드가 유일 소스라 RAG 가 필요합니다.")

    print()
    print("  ※ 모델 가중치는 제출물에 포함되지 않습니다(첫 실행 시 자동 다운로드).")
    print("    서버는 없습니다 — 점검 시 query 1회만 서브프로세스로 실행됩니다.")


# ── 6단계: 훅 신뢰 승인 예고 ──────────────────────────────────────────────

def step_hook_notice() -> None:
    _print_section("Codex 훅 신뢰 승인 안내")

    print()
    print("  Codex CLI 를 처음 실행하면 훅(hooks/session_start.py) 신뢰 여부를")
    print("  묻는 프롬프트가 표시됩니다.")
    print()
    print("  [Trust hook] 또는 [허용] 을 선택해야 세션 시작 시 자동 상태 점검이")
    print("  활성화됩니다. 거부해도 플러그인 기본 기능은 동작하지만, 세션 시작 시")
    print("  법제처 API 연결 상태 자동 확인이 비활성화됩니다.")
    print()
    _ok("안내 완료")


# ── 완료 메시지 ───────────────────────────────────────────────────────────

def step_done(api_ok: bool) -> None:
    print()
    print("=" * 60)
    if api_ok:
        print("  설치 완료 ✓")
        print()
        print("  이제 Codex CLI 에서 플러그인을 로드하면 법령 준법 점검을")
        print("  바로 사용할 수 있습니다.")
    else:
        print("  설치 완료 (API 핑 미확인)")
        print()
        print("  .mcp.json 에 키는 저장되었습니다.")
        print("  API 연결 문제는 네트워크 또는 키를 확인 후 재시도하세요.")
    print()
    print("  주의: API 키는 이 플러그인 전용으로 관리하세요.")
    print("        AI 채팅 창에는 절대 붙여넣지 마세요.")
    print("=" * 60)
    print()


# ── 메인 ─────────────────────────────────────────────────────────────────

def main() -> None:
    _print_header()

    oc_key = step_input_api_key()
    step_write_mcp_json(oc_key)
    api_ok = step_ping_api(oc_key)
    step_check_npx()
    step_setup_rag()
    step_hook_notice()
    step_done(api_ok)


if __name__ == "__main__":
    main()
