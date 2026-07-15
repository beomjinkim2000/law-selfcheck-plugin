#!/bin/bash
# 설치 마법사 더블클릭 실행용 (macOS)
# Finder에서 이 파일을 더블클릭하면 터미널 창이 열리고 마법사가 시작됩니다.
# 처음 실행 시 macOS가 차단하면: 파일 우클릭 → "열기" 를 한 번 선택해 주세요.

cd "$(dirname "$0")" || exit 1

for py in python3 python; do
  if command -v "$py" >/dev/null 2>&1; then
    "$py" setup_wizard.py
    code=$?
    echo
    read -r -p "창을 닫으려면 Enter 키를 누르세요..."
    exit "$code"
  fi
done

echo "python 을 찾을 수 없습니다. https://www.python.org/ 에서 설치 후 다시 실행하세요."
read -r -p "창을 닫으려면 Enter 키를 누르세요..."
exit 1
