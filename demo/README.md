# Strategy-LM Demo

## 개요

파인튜닝된 LLM에 전장 상황 + 성향 프롬프트를 입력하면, 3가지 성향(공격적/균형/방어적)별 유닛 편성을 출력하고 최적해와 비교하는 인터랙티브 데모.

## 실행

```bash
conda activate unsloth_env
python demo/app.py
# http://localhost:7860 접속
```

모델 로딩에 약 1분 소요. "Running on local URL" 메시지가 나오면 접속 가능.

### 옵션

```bash
python demo/app.py --model models/exp_012/adapter  # 모델 경로 (기본: exp_012)
python demo/app.py --port 8080                      # 포트 변경
python demo/app.py --share                          # Gradio 외부 공유 링크 생성
```

## 구조

### 파일

- `demo/app.py` — 단일 파일. Gradio UI + 모델 추론 + 시뮬레이션 전부 포함.

### 의존성

- `src/datagen/engine.py` — 전투 시뮬레이션 (`score_combat_detailed`, `enumerate_compositions`, `_build_side_state`)
- `src/datagen/rules.py` — 게임 규칙 로딩 (`load_rules`)
- `configs/rules/unit_rules.yaml` — 유닛/상성/지형/시너지 정의
- `models/exp_012/adapter/` — 학습된 LoRA 어댑터 (Gemma 3 1B, 10 epoch)

### 동작 흐름

1. **시작 시**: 모델 + 토크나이저 로딩 (Unsloth `FastLanguageModel.from_pretrained`), 규칙 YAML 로딩
2. **버튼 클릭 시**:
   - 프리셋 또는 랜덤으로 시나리오 결정 (적 편성, 예산, 지형)
   - `compute_optimal()`: 예산 내 모든 편성을 brute-force 열거 → 각각 전투 시뮬레이션 → 최고 score 편성 선택
   - 3성향 각각에 대해:
     - `build_prompt()`: 학습 데이터와 동일한 포맷의 시스템/유저 프롬프트 생성
     - `generate_one()`: 모델 추론 (greedy, max_new_tokens=64)
     - `parse_response()`: `produce_units(...)` 파싱
     - 파싱된 편성으로 전투 시뮬레이션 → score, rounds, hp_remaining 계산
   - HTML 테이블 생성: 최적해 + 3성향 비교

### 프롬프트 생성 (`build_prompt`)

학습 데이터(`src/datagen/generator.py`)와 **정확히 동일한 포맷**이어야 한다. 차이가 있으면 모델 출력이 망가진다. 핵심 포맷 규칙:

- **유닛 순서**: 알파벳순 (archer, assassin, cavalry, golem, healer, mage, warrior). 시스템 프롬프트의 `produce_units()` 파라미터 순서, 유저 프롬프트의 unit costs 순서 모두 동일.
- **지형 포맷**: `mountain (golem ATK x1.3, warrior ATK x1.2)` 형태. `+20%` 같은 퍼센트 표기가 아님.
- **카운터 포맷**: `archer beats cavalry, archer beats mage, ...` — 공격자 알파벳순, 각 공격자 내 대상 알파벳순.
- **시너지 포맷**: `2+ cavalry: cavalry ATK +15%, 2+ mage: mage ATK +20%, 3+ warrior: warrior HP +20%`

### 프리셋 시나리오

`PRESETS` 리스트에 정의. 성향 차이가 잘 드러나는 시나리오 위주로 선별. 현재 5개:

1. 혼합 적군 (mountain, hard) — 4종 혼합, 높은 예산
2. 마법사 중심 (mountain, medium) — mage 다수, 지형 보너스 상호작용
3. 혼합 적군 (forest, hard) — forest 지형에서 archer/assassin 보너스
4. 암살자+기병 (plains, medium) — 상성이 명확한 2종 조합
5. 궁수+전사 대군 (plains, medium) — 대규모 적, Shield Wall 시너지 활용

### 표시 항목

| 항목 | 설명 |
|------|------|
| Score | 전투 점수 [0, 2]. 1.0 이상이면 승리. `1 + (잔여HP / 초기HP)` |
| R (Rounds) | 전투 소요 라운드. 낮을수록 빠른 킬 |
| 생존 | 아군 잔여 HP / 초기 HP 비율. score와 직접 연동 |
| Gap | 최적해 score 대비 모델 편성의 손실률. 0%가 최적, 20% 이하가 허용 기준 |
| 차이 표시 | 최적해와 다른 유닛 수를 괄호로 표시 (예: `warrior +4, cavalry -3`) |

## 알려진 문제 및 해결

### 버튼 클릭 시 오류

**원인 1: 이전 서버가 포트를 점유**

```bash
# 기존 프로세스 확인 및 종료
ps aux | grep "demo/app" | grep -v grep
kill -9 <PID>
# 재시작
python demo/app.py
```

**원인 2: RULES가 None**

`main()`에서 `load_rules()`가 호출되지 않으면 발생. `app.py`를 직접 실행하지 않고 import해서 쓸 경우:

```python
import demo.app as m
m.RULES = load_rules("configs/rules/unit_rules.yaml")
```

### 모델 출력이 이상함 (Gap 90%+, healer 1마리만 생산 등)

**원인: 프롬프트 포맷 불일치**

모델은 학습 데이터의 정확한 텍스트 패턴에 의존한다. `build_prompt()`가 생성하는 프롬프트가 학습 데이터(`data/generated/train.jsonl`)와 다르면 출력이 망가진다. 확인 방법:

```python
# 데모 프롬프트 출력
msgs = build_prompt(enemy, budget, mana, terrain, "balanced")
print(msgs[1]["content"])

# 학습 데이터 프롬프트 출력
import json
with open("data/generated/train.jsonl") as f:
    d = json.loads(f.readline())
    print(d["messages"][1]["content"])
```

두 출력을 비교해서 다른 부분이 있으면 `build_prompt()`를 수정해야 한다.

과거 발생한 포맷 차이:
- 유닛 순서가 알파벳순이 아닌 커스텀 순서였음 → 알파벳순으로 수정
- 지형 보너스가 `warrior +20%` 형태였는데 학습 데이터는 `warrior ATK x1.2` → 형태 일치시킴

### 랜덤 시나리오에서 Gap이 매우 높음

적이 압도적으로 강한 시나리오가 생성될 수 있다. 최적해 score가 1.3 이하면 어떤 편성을 해도 간신히 이기는 수준이라, 모델이 최적에서 벗어나면 gap이 크게 올라간다.

개선 방안: `on_random_click()`에서 최적해 score가 일정 이하면 재생성하도록 필터링 추가.

```python
# 예시: score 1.4 이상인 시나리오만 사용
while True:
    # ... 랜덤 생성 ...
    opt_comp, opt_score, _, _ = compute_optimal(enemy, budget, b_mana, terrain)
    if opt_score >= 1.4:
        break
```

### Gradio 버전 호환

현재 Gradio 6.11.0 사용. `theme`과 `css` 파라미터는 `gr.Blocks()` 생성자가 아닌 `app.launch()`에서 전달해야 할 수 있음. 버전에 따라 다르니 경고 메시지 확인.

### WSL에서 접속 안 됨

WSL2에서 `localhost:7860`이 Windows 브라우저에서 안 열리는 경우:

```bash
# WSL IP 확인
hostname -I | awk '{print $1}'
# 해당 IP로 접속: http://172.x.x.x:7860
```

### 추론 시간이 느림

3성향 순차 추론이라 RTX 4090에서도 18~30초 소요. 개선 방안:
- 배치 추론: 3개 프롬프트를 한 번에 추론 (현재는 순차)
- 모델 최적화: ONNX 변환, vLLM 서빙 등

## 스크린샷 찍기

데모 실행 후 프리셋 버튼 클릭 → 결과가 나오면 캡처. `docs/demo_screenshot.png`에 저장하면 README에 자동 표시.

성향 차이가 잘 드러나는 프리셋 추천:
- "혼합 적군 (mountain, hard)" — 3성향 모두 다른 편성, gap 2% 이내
- "암살자+기병 (plains, medium)" — balanced가 최적해 정확 일치 (gap 0%)
