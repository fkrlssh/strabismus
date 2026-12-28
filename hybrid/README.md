# hybrid: 팀원(jongmin) 앞단 + 우리 뒷단 (개인 실험 폴더)

> **코드 분리 (2026-12-28)** — 누가 만든 코드인지 폴더로 나눈다.
>
> | 폴더 | 내용 | git |
> |---|---|---|
> | `scripts/` | **기본 코드** (내 코드, main과 같음). hybrid는 불러 쓰기만 하고 고치지 않는다 | 올림 |
> | `hybrid/` | **하이브리드 코드** (내 병합 실험 코드·문서·결과) | 올림 (`work/` 제외) |
> | `teammates/jongmin/` | **종민 코드** 사본 (origin/jongmin 787e498, 수정 없음) + 가중치 | 제외 |
> | `teammates/seyoung/` | **세영 코드** 사본 (origin/sylee 6cca44b, 수정 없음) + 가중치 `models/periseg_synth_*.pth` 15개 | 제외 |
>
> 세영 코드는 `scripts/`의 같은 이름 파일(auto_label 등)을 덮지 않도록 hybrid에서 다른 이름으로 불러 쓴다(`importlib`).
> `work/`(환자 사진에서 만든 합성 영상·라벨·측정값)와 `teammates/`는 `.gitignore`로 빠져 있다.
>
> **재현할 때 팀원 코드 받기** (저장소 루트에서, 각 커밋의 파일을 그대로 꺼낸다):
> ```bash
> mkdir -p teammates/jongmin && echo 787e498 > teammates/jongmin/COMMIT
> git archive 787e498 eye_training/limbus.py eye_training/strabismus.py eye_training/distance.py \
>   runs/pipeline_20261224_152519/stage2.h5 runs/pipeline_20261224_161209/metrics.json | tar -x -C teammates/jongmin
> mkdir -p teammates/seyoung/models && echo 6cca44b > teammates/seyoung/COMMIT
> git archive 6cca44b scripts/periseg.py scripts/train_periseg.py scripts/eval_periseg.py scripts/synth_bank.py \
>   scripts/limbus.py scripts/test_fit_limbus_roi.py scripts/auto_label.py scripts/phantom_check.py scripts/detect_strabismus.py \
>   | tar -x -C teammates/seyoung
> ```
> 세영 가중치(환자 사진으로 학습, 저장소에 없음)는 팀원에게 받아 `teammates/seyoung/models/`에 둔다.
> 환자 사진·라벨(`data/`)이 있어야 `work/`를 다시 만들 수 있다. 1·2차 결론은 아래 '채택 기준'과 `결과.md`·`결과2.md`에 있다(둘 다 채택하지 않음).

## 무엇을 바꾸나
우리 측정(`scripts/deviation.py`)은 라벨의 **홍채 원(중심·반지름)** 과 **안쪽 눈구석**만 쓴다.
이 실험은 라벨의 홍채 원만 팀원 방식으로 바꾼다.

- 팀원 방식: 경량 U-Net 분할(Stage 2, AI Hub + EED로만 학습) → 가린 윤부 복원(RANSAC 원 → 가중 타원 → 두 눈 함께) → 6가지 시점 중앙값
- 눈을 자르는 위치: 우리 라벨의 안쪽·바깥 눈구석 (팀원 눈구석 검출기는 쓰지 않음)
- 그 밖(안쪽 눈구석, 판정 모형, 반사, 보정·검증 절차)은 그대로. 보정은 바뀐 측정값으로 같은 절차를 다시 돈다.
- 대체 규칙: 팀원 측정이 실패(status ≠ ok)한 사진은 기존 SAM 홍채를 그대로 쓴다.
- 팀원 코드: `teammates/jongmin/` (origin/jongmin `COMMIT` 의 파일 그대로 복사, 수정 없음)

## 채택 기준 (결과를 보기 전에 정함, 2026-12-27)
모두 만족해야 데모에 반영을 검토한다. 기준·임계값·상수는 결과를 보고 바꾸지 않는다.

1. **팬텀 자동 경로** (합성 사진을 빠른 자동 라벨로 다시 분할, 수평 고정 모드, mixture 규칙): 12·20·30Δ 유형 일치 합계가 기존 78/156 (18+26+34) 보다 높다.
2. **팬텀 바탕 사진 특이도**가 기존 10/13 보다 낮지 않다.
3. **실제 사진 16장 판정** (처음 보는 환자 조건): 기존 16/16 에서 새로 틀리는 사진이 없다.
4. **편위량 24장** (기하만, 그 환자를 뺀 보정): 평균 절대오차가 기존 4.4Δ 보다 0.5Δ 넘게 나빠지지 않는다.

참고로만 본다: 처리 속도, 팀원 측정 성공률, 정확한 윤곽(oracle) 경로.

## 실행 순서
```bat
:: 1) 우리 환경: 실제 사진·팬텀 합성 사진과 눈구석 목록 → work\
D:\conda\envs\strabismus\python.exe hybrid\prepare.py
:: 2) TensorFlow 환경: 팀원 U-Net + 윤부 복원 → work\jm_iris.json
D:\conda\envs\tf_compare\python.exe -I hybrid\tf_iris.py
:: 3) 우리 환경: 홍채 원 교체 → 보정·판정·팬텀 평가 → work\result.json, 결과.md
D:\conda\envs\strabismus\python.exe hybrid\evaluate.py
```

---

# 2차: 상황별 선택 규칙 (사전 등록 2026-12-27, 설계 전에 적음)

1차 결과: 팀원 홍채는 SAM이 크게 빗나가는 사진(꼬리)에서 2–3배 정확하고, 평소에는 SAM보다 덜 정밀했다(살림 12 · 잃음 13).
2차는 **특정 상황에서만** 팀원 값을 쓴다.

## 바꾸는 단위
- **눈별로, 홍채 중심만** 바꾼다. 반지름(→ 양안 공통 척도)은 SAM 그대로 둔다. 한 눈만 바꿀 때 척도가 두 방법으로 섞이지 않게 하려는 것이다.
- 팀원 측정이 실패(status ≠ ok)한 사진은 두 눈 모두 SAM.

## 규칙 후보 (추론 때 알 수 있는 값만 씀, 정답 안 씀)
| 계열 | 특징 (눈별) | 팀원 값을 쓰는 조건 | 문턱 격자 |
|---|---|---|---|
| A 어긋남 | SAM 중심과 팀원 중심의 수평(얼굴 x축) 거리, mm (SAM 양안 척도) | 거리 > t | 0.2, 0.3, …, 1.2 mm (11개) |
| B 가림 | SAM 홍채 원의 코쪽·귀쪽 호(수평 ±35°) 중 안검열 안에 보이는 비율의 작은 값 | 비율 < t | 0.1, 0.2, …, 0.9 (9개) |
| C SAM 맞춤 점수 | 자동 라벨의 iris_fit_iou (없으면 0) | 점수 < t | 0.80, 0.82, …, 0.96 (9개) |

## 고르는 방법 (설계 세트에서만)
- **설계 세트** = 1차와 같은 팬텀 고정 모드 (수평 ±12·20·30Δ, 양쪽 눈, 156건) + 바탕 사진 13장. 실제 사진은 규칙을 똑같이 적용하고 보정을 다시 한다.
- 29개 후보 각각의 고정 모드 유형 일치 합계를 센다. 조건: 바탕 특이도 ≥ 10/13.
- 합계가 가장 큰 후보 하나를 고른다. 같으면 바꾼 눈 수가 적은 쪽, 그래도 같으면 A → B → C 순서.
- 어떤 후보도 기존 78/156을 넘지 못하면 여기서 멈춘다(검증하지 않음).
- 고른 규칙은 `work/rule.json`과 이 README에 적고, 그다음에만 검증 세트를 돌린다.

## 검증 세트 (설계에 한 번도 안 씀)
- **무작위 모드** 수평 156건 (같은 바탕 13장 × 두 눈 × ±12·20·30Δ, 합성 물리 상수 HR·L_i를 문헌 분포에서 뽑음). 합성 영상과 SAM·팀원 측정이 모두 설계 세트와 다르다.
- **시선 이동(version)** 52건 (두 눈이 같은 쪽으로 20Δ, 정답 = 정상).
- 한계: 바탕 사진은 설계 세트와 같다(같은 얼굴·눈꺼풀·조명). 다른 얼굴로의 일반화는 이것으로 보장되지 않는다.

## 채택 기준 (모두 만족해야 데모 반영을 검토)
1. 무작위 모드 유형 일치 합계가 같은 156건의 기존(SAM)보다 높다. (참고: 살린/잃은 건수와 McNemar 정확 검정 p)
2. 특이도: 바탕 13장이 10/13보다 낮지 않고, 시선 이동 52건의 '정상' 판정 수가 기존보다 적지 않다.
3. 실제 16장 판정(처음 보는 환자 조건)에서 새로 틀리는 사진이 없다.
4. 편위량(정렬 상태를 아는 사진, 기하만) 평균 절대오차가 기존보다 0.5Δ 넘게 나빠지지 않는다.

참고로만: 설계 세트(고정 모드) 결과(규칙을 여기서 골랐으므로 낙관적), 바꾼 눈 수, 속도.

## 실행 순서 (2차)
```bat
D:\conda\envs\strabismus\python.exe hybrid\prepare2.py                 :: 무작위·시선 이동 합성 → work\tasks2.json
D:\conda\envs\tf_compare\python.exe -I hybrid\tf_iris.py tasks2.json jm_iris2.json
D:\conda\envs\strabismus\python.exe hybrid\select_rule.py --design     :: 설계 → work\rule.json
D:\conda\envs\strabismus\python.exe hybrid\select_rule.py --test       :: 검증 → 결과2.md
```

## 고른 규칙 (설계 끝, 검증 전에 고정 · 2026-12-27 01:51)
- **A 어긋남, t = 0.8mm**: 눈별로 SAM 중심과 팀원 중심의 수평 거리가 0.8mm를 넘으면 그 눈의 홍채 중심만 팀원 값.
- 설계 세트: 고정 모드 86/156 (기존 78), 바탕 특이도 10/13, 바꾼 눈 팬텀 24개 · 실제 1개. A 0.6·0.7도 86이었으나 바꾼 눈이 더 많아 사전 규칙대로 0.8.
- 설계 표 전체: `work/design_table.csv`. 이 줄을 적은 뒤에 검증 세트를 처음 돌린다.

## 결과와 그 뒤 (2026-12-27)
- **검증 결과:** 무작위 모드 77 → 79/156 (살림 7 · 잃음 5, p 0.77). 시선 이동 '정상' 판정 22 → 20/52 (기준 2 불통과) → **채택하지 않음**. 자세한 내용은 `결과2.md`.
- **진단:** `diagnose3.py`. 규칙이 바꾼 눈은 검증에서도 팀원 중심이 88% 더 가까웠다(SAM 1.85mm, 팀원 0.28mm). 다만 규칙에 걸리는 사진이 적고, 나머지 오답은 모형 한계다.
- **병합 지표 한 표:** `merged_metrics.py` (기존 / 병합 1 / 병합 2를 같은 세트로) → `work/merged_metrics.json`.
  엑셀 `병합_지표.xlsx`는 이 json과 팀원 단독 비교값으로 만들었다(수식 포함, Excel에서 재계산).

# 업체용 비교 자료 · 비교 데모 (2026-12-28)
기존 · 병합1 · 병합2를 같이 보여 주기 위한 것. **기본 코드는 기존 방식**이고, 병합은 실험 결과로만 보여 준다(PDF·데모 표시는 '기본 코드').

- `make_compare_pdf.py` → `업체용_비교자료.pdf` (1쪽). 숫자는 `work/merged_metrics.json`, `work/result.json`,
  `work/switch_diag.csv`, `outputs/hackathon/speed.csv` 에서 읽는다. HTML → Edge 헤드리스 인쇄.
  합성 사진 비교는 규칙을 고를 때 안 쓴 검증 세트(무작위 156 · 시선 이동 52)만 쓴다(설계 세트 86/156은 낙관적이라 뺌).
- `demo_compare.py` → http://127.0.0.1:7861. 사진을 올리면 세 방식 판정·편위량·측정 그림을 나란히 보여 준다.
  '비교 자료' 탭에서 위 PDF를 보여 주고 내려받게 한다. 외부 링크 없음, gradio 임시 파일 1시간마다 삭제.
  - 팀원 모델은 `tf_iris.py --serve` 를 tf_compare 환경에서 한 번 띄워 쓴다(적재 약 6초, 사진당 약 0.3초). 로그 `work/tf_worker.log`.
  - 병합1 = `evaluate.replace_iris`, 병합2 = `select_rule.features/use_mask/apply` 와 고정 규칙 (A, 0.8mm). 실험 코드를 그대로 쓴다.
  - 세 방식은 같은 자동 라벨 한 번을 나눠 쓴다. 자동 라벨(GPU)은 실행마다 ±0.5Δ쯤 흔들리므로 `scripts/demo_app.py` 와 소수점까지 같지는 않다.
  - 팀원 모델이 없거나 실패하면(다시 찍기 등) 병합1·2는 기존 홍채를 그대로 쓰고 화면에 그렇게 적는다.

```bat
D:\conda\envs\strabismus\python.exe hybrid\make_compare_pdf.py
D:\conda\envs\strabismus\python.exe hybrid\demo_compare.py [--examples 폴더]
```

# 3차: sylee 눈 분할 모델(periseg) 결합 (사전 등록 2026-12-28, fold 모델 결과를 보기 전에 적음)
출처: `origin/sylee` 6cca44b (`teammates/seyoung`, git-ignore). 가중치는 팀원이 준 파일을 `teammates/seyoung/models/`에 둔다.
평가에는 **환자를 뺀 fold 모델** `periseg_synth_fold{0–3}_s{0,1,2}.pth`만 쓴다. `foldall_s0–2`는 53장을 전부 학습해서
평가에 쓰지 않는다(동작 확인 `sylee_check.py`만, 데모용).

## 공통 경로 (데모와 같게)
- 빠른 자동 라벨(`fast_detect=True`) → `raw_measure` → mixture 판정. 보정은 검수 라벨(`data/labelme`)로, 그 환자를 뺀 LOPO.
- periseg: 사진마다 그 환자의 fold(`labels.csv`)를 학습에서 뺀 모델, 시드 3개 확률 평균(sylee 채택 설정, TTA·윤부 복원 없음).
- jongmin 홍채는 후보마다 그 라벨의 눈구석으로 다시 잰다(`tf_iris.py`).
- 실제 사진 '편위량': 정렬 상태를 아는 사진에서 진값 = 검수 라벨의 반사(또는 정렬 상태 기록 0), 추정 = 자동 라벨의 기하만(LOPO).

## 후보 (조정할 값 없음, 미리 고정)
- **C0** SAM ViT-B 자동 라벨 (지금 데모)
- **C1** periseg 자동 라벨 (sylee 채택 설정)
- **C2** C1 + jongmin 골라 쓰기 (2차 규칙 A 0.8mm 그대로, 어긋남은 periseg 중심 기준, 중심만)
- **C3** C1 라벨 + 눈마다 홍채 중심 = SAM·periseg·jongmin 세 중심의 가운뎃값 (jongmin 실패면 SAM·periseg 평균), 반지름은 periseg

## 세트
- 실제: 자동 경로 16장 판정(환자 6명) + 편위량 / 라벨 오차(검수 라벨 대비 홍채 중심·수평 성분, 53장)
- 팬텀 설계: 고정 모드 156 + 바탕 13 / 팬텀 검증: 무작위 156 + 시선 이동 52 (2차와 같은 영상)
- ⚠ periseg는 팬텀과 같은 합성기 핵심(반사 층·섞기)으로 만든 합성 눈으로 학습했다(sylee README §16.2) →
  **periseg 후보(C1–C3)의 팬텀 점수는 상한**이다. 실제 사진을 먼저 본다.

## 채택 기준 (C0 대비, 모두 만족)
1. 실제 자동 경로 16장: 새 오류 없음 (틀린 사진이 C0에서 틀린 사진의 부분집합)
2. 실제 자동 경로 편위량 MAE가 0.5Δ 넘게 나빠지지 않음
3. 팬텀 검증 무작위 156: C0 이상
4. 팬텀 시선 이동 '정상' 52: C0 이상
5. 팬텀 바탕 특이도 13: C0 이상

여러 후보가 통과하면 검증 무작위 합계가 큰 것, 같으면 단순한 것(C1 < C2 < C3). 통과해도 팬텀 향상은 상한이라고 적는다.
- 세부(결과 전에 정함): 실제 16장에서 자동 라벨·측정에 실패한 사진은 틀린 것으로 센다. 기준 2의 MAE는 C0과 그 후보가
  둘 다 잰 사진끼리 비교한다(각자 전체 MAE도 함께 적는다).
- 점검: C0 팬텀은 2차 기존 값(설계 78/156·바탕 10/13, 검증 77/156·시선 이동 22/52)과 같아야 하고, 같은 평가 함수에 검수 라벨을
  넣으면 실제 16/16·MAE 4.38Δ(24장)가 나와야 한다. 다르면 평가 코드를 먼저 고친다.
보고만(기준 아님): 설계 세트, 라벨 오차, McNemar, 사진당 시간.

```bat
D:\conda\envs\strabismus\python.exe hybrid\sylee_label.py          :: fold 모델 자동 라벨 (실제 53 + 팬텀) + SAM 실제 자동 라벨 → work\labels_*
D:\conda\envs\tf_compare\python.exe -I hybrid\tf_iris.py tasks3.json jm_iris3.json
D:\conda\envs\strabismus\python.exe hybrid\eval3.py                :: → work\result3.json, 결과3.md
```

## 결과와 그 뒤 (2026-12-28)
- **사전 기준 판정: 채택하지 않음.** C1–C3 모두 기준 1(실제 16장 새 오류 없음)에서 1장(02_01, 10Δ 경계)에 걸렸다. 나머지 기준 2–5는 모두 통과.
- C1(세영 모델 단독)이 가장 낫다: 실제 자동 경로 14/16 → 15/16(2장 고치고 경계 1장 잃음), 편위량 MAE 5.75 → 5.32Δ,
  팬텀 검증 무작위 77 → 89/156·시선 이동 22 → 33/52·바탕 10 → 13/13 (팬텀은 상한). 자세한 표는 `결과3.md`.
- 종민 홍채를 더 붙인 C2·C3는 C1보다 나아지지 않았다.
- 지금 데모(빠른 자동 경로)는 실제 16장에서 14/16이다(발표 자료 16/16은 검수 라벨 경로).

# 비교 자료 4방식 · 웹 데모 결과 보고서 (2026-12-28)
## 비교 자료(PDF)를 4방식 · 자동 경로로
- 세영은 검수 라벨 경로가 없으므로 **네 방식 모두 자동 경로**(검수 없이 자동 표시, 웹 데모와 같음) 숫자로 바꿨다. 보정은 LOPO 그대로.
- `eval4.py` → `work/auto4_metrics.json`: 기존(=C0) · 병합1(SAM 자동 + 종민 전부 교체) · 병합2(SAM 자동 + 규칙 A) · 세영(=C1).
  종민 홍채는 SAM 자동 라벨의 눈구석으로 새로 잼(`tasks4.json` → `jm_iris4.json`: ok 49, 다시 찍기 4).
- 실제 16장: 기존 14 · **병합1 16** · 병합2 14 · 세영 15. MAE 5.75 / 5.33 / 6.37 / 5.32Δ (24장).
  **병합1 자동 경로는 사전 등록한 시험이 아니다**(설명용 숫자). 2장 차이(McNemar 2/0)이고 합성 사진에서는 나아지지 않아(73 vs 77) 채택 근거로 쓰지 않는다.
- 합성 사진 숫자는 그대로(기존·병합 = 2차 `merged_metrics.json`, 세영 = 3차 C1). 3차 C0 = 2차 기존을 208장 모두 같음으로 확인.
- 고침: 예전 PDF의 '편위량 평균 오차 (프리즘 가림검사 값 대비)'는 틀린 설명이었다. 기준값은 각막 반사로 잰 편위량(정위 확인 사진은 0Δ)이다.

## 웹 데모에 데이터셋 사진을 한 장씩
- `web_run.py`: demo_compare.py 를 127.0.0.1 에 띄우고 gradio_client 로 53장을 한 장씩(나이·안경 여부 = labels.csv) 넣어
  화면 결과(판정·편위량·카드)를 `work/web_run.json` 에 모은다. 결과 그림은 내려받지 않고, 서버 임시 폴더는 끝나면 지운다.
- `make_web_report.py` → `웹데모_결과보고서.pdf` (사진 없음). 채점은 TRUTH 6명 16장, 나머지 37장(01 · 간헐성 외사시 04–08)은 참고.
- 웹 데모의 보정값(`data/deviation_calibration.json`)은 이 아이들 사진까지 써서 맞춘 것이라, 교차검증 숫자(PDF)와 경계 사진에서 갈릴 수 있다. 보고서 4쪽에 비교.

```bat
D:\conda\envs\tf_compare\python.exe -I hybrid\tf_iris.py tasks4.json jm_iris4.json
D:\conda\envs\strabismus\python.exe hybrid\eval4.py
D:\conda\envs\strabismus\python.exe hybrid\make_compare_pdf.py
D:\conda\envs\strabismus\python.exe hybrid\web_run.py
D:\conda\envs\strabismus\python.exe hybrid\make_web_report.py
```

## 제출 기준: 데이터셋 실제 사진 (사용자 결정 2026-12-28)
- 사용자가 "합성사진보단 이미 있는 데이터셋 사진을 기준으로 보고 제출하자"로 정했다. **제출 방식 = 병합1** (기존 계산 + 종민 홍채 전부 교체).
- 근거(데이터셋 사진): 자동 경로 LOPO 16/16 (기존 14), MAE 5.33Δ (기존 5.75), ±10Δ 22/24 (기존 20), 웹 데모 한 장씩 16/16,
  검수 라벨 16/16 · MAE 4.14Δ (23장). 기존이 틀린 09_03·12_02를 바로잡고 새 오류 없음.
- 이 기준은 결과를 본 뒤 정한 것이고 차이는 2장(6명 16장)이다. 합성 사진에서는 병합1과 기존의 차이가 우연 범위(73 vs 77, p=0.60) → PDF 각주에 적음.
- `make_compare_pdf.py`(제출용, 병합1 강조) · `make_web_report.py`(SUBMIT = 병합1) · `demo_compare.py`(병합1 태그 '제출 방식')에 반영.
