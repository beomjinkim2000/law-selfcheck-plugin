---
name: law-embed-manage
description: 법령 라우터(RAG)의 편입 목록을 관리한다 — 신규 법령·감독규정 추가 임베딩, 폐지 법령 제거, 개정 법령 갱신 절차 안내. "새 법령 추가해줘", "이 규정 라우터에 편입해줘", "폐지된 법령 빼줘", "법령이 개정됐는데 갱신해줘", "임베딩 관리 어떻게 해" 같은 요청에서 호출된다. 설치 진단·복구는 health-check/doctor가 맡고, 이 스킬은 편입 관리 절차를 전담한다.
---

# law-embed-manage — 법령 편입 추가·제거·갱신 관리

## 목적

라우터(`src/router/`, 이 스킬 기준 상대경로 `../../router`)에 편입된 법령 코퍼스를
운영자(내부 직원)가 관리하는 절차를 안내한다: **추가 임베딩 / 편입 제거 / 갱신**.

`health-check`/`doctor` 와의 구분: 그쪽은 설치·구성의 진단과 복구,
이 스킬은 **무엇을 편입하고 뺄지 관리하는 절차** 전담이다.

## 원칙 (모든 절차에 공통)

- **로컬 재임베딩 금지** — 무거운 인코딩은 전부 Colab(사용자 GPU 분담)에서 한다.
  각 명령의 상한 가드(소량 50건·청크 3,000)를 넘으면 인코딩 전에 스스로 중단된다.
  전량 재인코딩을 로컬에서 시도하지 말 것.
- 검색 확인은 반드시 `query "<질문>" --backend cards --anchor --rerank-auto` 로 한다
  — 다른 backend(실험용 e5 등)를 명시 지정하면 미동봉 캐시를 찾아 전량 재인코딩이
  시작된다(`--backend` 생략은 기본값이 cards라 안전하지만, 위 전체 옵션을 붙이는 게 표준).
- **LAW_OC 키는 채팅에 입력 금지** — `src/scripts/setup_wizard.py` 또는 `.env` 로만.
  `--oc` 옵션에 키 값을 직접 쓰면 대화 로그에 영구 기록되므로 쓰지 않는다
  (키가 `.env` 에 있으면 명령이 자동으로 읽는다).
- 추가 임베딩 명령은 `sentence-transformers` 설치가 필요하다(미설치면 doctor 3번 항목 참고).
  제거(`remove_laws`)와 통합(`integrate_phase11`)은 numpy만 있으면 된다.

---

## 1. 신규 법령 소량 추가 (50건 이하 — 로컬 증분)

법제처 법령 MST(법령일련번호)를 알아낸 뒤:

```
python3 ../../router/law_router.py add_laws --mst-list MST1,MST2,...
```

- 신규 카드만 로컬 인코딩해 기존 `.npy` 에 붙이고 cache_key(파일 해시명)를 갱신한다.
- 이미 수록된 mst는 건너뛴다(여러 번 실행해도 안전). 신규가 50건을 넘으면
  인코딩 전에 중단된다 — 그때는 3번(대량 편입) 경로로 간다.

## 2. 감독규정(행정규칙) 딥 편입

```
python3 ../../router/law_router.py add_admrul
```

- 기본 대상 목록은 `../../router/data/admrul_deep_regs.json`. 새 규정을 넣으려면
  이 형식(규정명 + 행정규칙ID)의 JSON을 만들어 `--regs <경로>` 로 지정한다.
- 총 신규 청크가 3,000을 넘으면 인코딩 전에 중단된다(대량은 3번 경로).

## 3. 대량·전 조문 편입 (Colab 분담 — 11.4 방식)

로컬은 수집·청킹까지만 하고, 인코딩은 사용자가 Colab GPU에서 돌린다.

1. 수집(로컬, 인코딩 없음):
   ```
   python3 ../../router/law_router.py collect_admrul_full        # 감독규정 전 조문
   python3 ../../router/law_router.py collect_adjacent_full      # 인접법 전 조문
   ```
   두 번째 명령이 산출물을 `phase11_encode_input.json` 으로 자동 병합한다.
   출력 위치는 개발 영역 `law-router/data/` (없으면 `../../router/data/`).
2. Colab 인코딩(사용자 실행): 노트북 `law-router/notebooks/phase11_encode.ipynb` 를
   Colab에 올려 GPU 런타임으로 모두 실행 — 절차 상세는 같은 폴더의
   `phase11_encode_README.md` 참고. 산출물 `emb_phase11_new_chunks_f16.npy` 를
   내려받아 `law-router/data/` 에 둔다. (노트북은 청크 텍스트만 다룬다 — 키 불필요.)
3. 통합(로컬, 배열 수술만 — 모델 로드·재인코딩 없음):
   ```
   python3 ../../router/law_router.py integrate_phase11
   ```
   기본 경로를 자동으로 찾으며, 필요하면 `--input <json> --emb <npy>` 로 지정한다.

## 4. 편입 제거 (폐지 대응)

```
python3 ../../router/law_router.py remove_laws --mst-list <식별자1,식별자2,...>
```

- 식별자: 법령 MST, 행정규칙ID 또는 LID, 카드 id — 어느 것이든 완전일치로 찾는다.
- 카드 삭제 + 임베딩 행 삭제 + cache_key 갱신을 **배열 수술로만** 처리한다
  — 모델 로드·재인코딩·네트워크 없음, GPU 불요, 초 단위 완료.
- 미수록 식별자는 경고 후 건너뛴다(멱등). 전체 카드 제거 요청은 거부된다.
- 실수 대비: 제거 전 `../../router/data/` 를 백업해 두면 즉시 원복할 수 있고,
  백업이 없어도 `add_laws`/`add_admrul` 재수집으로 언제든 복구 가능하다.

## 5. 갱신 (개정 대응) = 제거 + 재수집 조합

전용 명령은 없다. **제거 후 같은 법령을 다시 편입**하면 최신 원문으로 갱신된다:

```
python3 ../../router/law_router.py remove_laws --mst-list <옛 MST>
python3 ../../router/law_router.py add_laws --mst-list <현행 MST>   # 규정이면 add_admrul
```

개정으로 MST가 바뀌었으면 새 MST로 추가한다. 판정의 안전장치는 어차피
실시간 원문 확정(법제처 API·MCP 폴백)이 담당하므로, 갱신이 늦어도 판정이 틀어지진 않는다.

---

## 변경 후 확인

1. 스모크 검색 1회 — 편입한(또는 제거한) 법령 관련 질문으로:
   ```
   python3 ../../router/law_router.py query "<관련 질문>" -k 3 --backend cards --anchor --rerank-auto
   ```
   추가면 후보에 보이는지, 제거면 안 보이는지 확인한다.
2. (선택) 회귀 확인:
   ```
   python3 ../../router/law_router.py eval --backend cards --anchor --testset ../../router/testsets/testset_securities.json
   ```
3. cache_key가 바뀌면 `.npy`·index 파일명이 함께 바뀌고 옛 키 파일은 자동 제거된다.
   낡은 캐시가 여럿 남아 있으면 `remove_laws` 가 정리를 요구하며 중단으로 알려준다.
