# Strategy-LM

소형 오픈소스 LLM(270M~1B)을 파인튜닝하여 턴제 전략 게임의 유닛 생산 결정을 자연어 프롬프트로 제어하는 실험 프로젝트.

## 프로젝트 소개

게임 AI에 LLM을 쓰면 뭐가 달라질까?

- **게임과 함께 배포 가능한 소형 로컬 모델.** 클라우드 API 호출 없이, 1B 파라미터 모델이 로컬에서 유닛 편성을 결정한다. 실시간 게임에서 API 지연이나 비용은 쓸 수 없다.
- **행동 트리 대체가 아닌, 미래 적용 가능성 탐색.** 현재 행동 트리가 더 빠르고 예측 가능하다. 하지만 LLM 기술이 발전하면 전략 레이어에 적용할 수 있을지를 지금 검증한다.
- **프롬프트 한 줄로 AI 성격 변경.** 공격적↔방어적 성향 전환에 행동 트리는 분기 전체를 재작성해야 하지만, LLM은 시스템 프롬프트만 바꾸면 된다.

## 작동 방식

1. **규칙 엔진**이 턴제 전투를 시뮬레이션하여 정답 데이터를 생성한다 (7유닛, 2자원, 4지형, 3시너지).
2. 이 데이터로 **소형 LLM을 파인튜닝**한다 (QLoRA 4-bit).
3. 전장 상황 + 성향 프롬프트를 입력하면 → **유닛 편성을 JSON 함수 호출로 출력**한다.
4. 성향(aggressive/balanced/defensive)에 따라 같은 전장에서도 **다른 편성을 선택**한다.

### 프롬프트 예시: 같은 전장, 세 가지 성향

> **적 편성**: archer ×5, warrior ×4  
> **예산**: 22 gold / 9 mana  
> **지형**: Plains

| 성향 | 시스템 프롬프트 (요약) | 출력 편성 | 결과 |
|------|----------------------|----------|------|
| **Aggressive** | "Prioritize high damage output." | cavalry x1, mage x3, warrior x3 | 2라운드 섬멸 |
| **Balanced** | "Find the optimal balance." | archer x1, assassin x1, healer x1, warrior x5 | 최고 점수 |
| **Defensive** | "Prioritize survivability." | archer x1, healer x1, warrior x6 | 아군 HP 최대 보존 |

동일한 전장 상황에서 프롬프트만 바꾸면 편성 전략이 달라진다.

## 핵심 결과

- **프롬프트 기반 성향 제어가 통계적으로 유의미하게 작동한다.** 3쌍 비교 모두 p < 0.0001 (Bonferroni 보정 후).
- **단순 신경망(MLP) 대비 성향 분리도와 합리성 모두 우위.** LLM이 성향을 더 뚜렷하게 분리하면서도 전투력 손실이 2~4배 적다.
- **프롬프트 다양성이 unseen prompt 일반화의 핵심이다.** 학습 프롬프트를 3개 고정 → 30개 변형으로 바꾸는 것만으로, 같은 270M 모델에서 unseen 동일 출력률이 76% → 42%로 감소. 모델 크기가 아닌 데이터 다양성이 원인이었음.
- **학습 분포 내 허용 가능한 전략(acceptable) 비율 93~94%.** 모델이 다른 답을 내더라도 합리적 수준의 전투력을 유지한다.

## 한계

- 학습 데이터의 패턴 재조합이지 전략적 "사고"가 아니다. 규칙 엔진을 넘어서는 창발적 전략 발견은 거의 없음.
- unseen prompt 동일 출력률 42%는 개선되었지만 완전하지 않다. 프롬프트 변형을 50~100개로 늘리면 추가 개선 가능성이 있으나 미검증.
- 단일 턴 의사결정만 검증했다. 멀티턴, 불완전 정보 상황은 미검증.

## 데모

```bash
# 모델 로딩에 약 1분 소요
python demo/app.py
# 브라우저에서 http://localhost:7860 접속
```

![데모 스크린샷](docs/demo_screenshot.png)

**사용법:**
- 프리셋 버튼을 클릭하면 미리 설계된 시나리오에서 3성향 추론을 실행한다
- "랜덤 시나리오 생성"은 적 편성/예산/지형을 무작위로 생성한다
- 각 성향의 편성, 전투 점수(Score), 소요 라운드(R), 아군 생존율이 표시된다
- 최적해 대비 차이(Gap)가 낮을수록 좋고, 최적해와 다른 유닛 수는 괄호로 표시된다
- 추론 시간은 3성향 합산 (RTX 4090 기준 약 9~15초)

**옵션:**
```bash
python demo/app.py --model models/exp_012/adapter  # 다른 모델 사용
python demo/app.py --port 8080                      # 포트 변경
python demo/app.py --share                          # 외부 공유 링크 생성
```

## 실험 이력

| 단계 | 모델 | 핵심 변경 | 주요 결과 |
|------|------|----------|----------|
| Phase 1 | FunctionGemma 270M | 3유닛, 단일 자원 | 파이프라인 검증 완료 |
| Phase 2 | FunctionGemma 270M | 7유닛, 2자원, 지형/시너지 | 포맷 95.4%, 허용 95.0% |
| Phase 2.5 | FunctionGemma 270M | 성향 제어 + MLP 비교 | 성향 분리 성공, unseen 미달 |
| 1B 스케일업 | Gemma 3 1B | 모델 크기 변경 (10 epoch) | 전 지표 동등↑, 일반화 부분 개선 |
| 프롬프트 다양성 | FunctionGemma 270M | 3개→30개 프롬프트 변형 | **unseen 76%→42%, 원인=데이터** |

## 기술 스택

- **Base models**: FunctionGemma 270M (`google/functiongemma-270m-it`), Gemma 3 1B (`unsloth/gemma-3-1b-it-bnb-4bit`)
- **Fine-tuning**: Unsloth + TRL, QLoRA 4-bit, LoRA r16/alpha32
- **Evaluation**: 시뮬레이션 기반 턴제 전투 엔진, paired t-test + Bonferroni 보정
- **Data**: 규칙 엔진 기반 자동 생성 (시드 고정, 완전 재현 가능)
- **Hardware**: RTX 4090 24GB VRAM

## 실행 방법

### 환경 설정

```bash
conda create -n unsloth_env python=3.11
conda activate unsloth_env
# install dependencies...
```

### 데이터 생성

```bash
python -m src.datagen.generator \
  --rules configs/rules/unit_rules.yaml \
  --seed 42 \
  --train-size 12000 \
  --eval-size 3000
```

### 학습

```bash
python -m src.training.train \
  --config configs/training/train_config_1b_full_v2.yaml
```

### 평가

```bash
python -m src.eval.evaluate \
  --model models/exp_012/adapter \
  --eval-data data/generated/eval.jsonl \
  --rules configs/rules/unit_rules.yaml \
  --output results.json \
  --eval-mode standard
```

## 프로젝트 구조

```
src/
  datagen/     - 데이터 생성 (규칙 엔진 + 시나리오 생성기)
  training/    - 학습 파이프라인 (LoRA 파인튜닝)
  eval/        - 평가 (표준/성향/unseen prompt)
configs/
  rules/       - 게임 규칙 YAML (single source of truth)
  training/    - 학습 설정 파일
  data/        - 데이터 생성 설정
  experiment/  - 실험 통합 설정
experiments/   - canonical 실험 아티팩트 (manifest 기반)
legacy/        - pre-canonical 아티팩트 (참조용, 재현 불가)
scripts/       - 유틸리티 (모델 비교, 분석)
demo/          - 인터랙티브 데모
docs/          - 실험 보고서
```

## 향후 방향

- 프롬프트 변형 50~100개로 확장하여 unseen 동일 출력률 추가 감소 검증
- 멀티턴 의사결정, 불완전 정보 처리 (Phase 3)
- ONNX 변환 + C++ 런타임으로 게임 엔진 통합

## 상세 보고서

- [실험 보고서](docs/experiment_report.md) — 전체 실험 방법론과 결과
- [시나리오별 출력 비교](docs/scenario_report_exp012.html) — 50개 시나리오 정성 검증
