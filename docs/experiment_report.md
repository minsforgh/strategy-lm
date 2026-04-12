# 실험 보고서: 소형 LLM 기반 전략 게임 AI

## 1. 배경과 목적

### 1.1 문제: 전략 게임 AI는 왜 어려운가

전략 게임의 AI는 주로 행동 트리(behavior tree, 조건-행동 규칙의 트리 구조)나 유한 상태 머신(FSM, 상태 전이 기반 의사결정)으로 구현된다. 이 방식은 예측 가능하고 디버깅이 쉽지만, 근본적인 한계가 있다:

- **경직성**: 새로운 행동 패턴을 추가하려면 트리를 직접 수정해야 한다
- **조합 폭발**: 유닛 종류, 지형, 자원이 늘어나면 분기 수가 기하급수적으로 증가한다
- **다양성 부족**: 같은 상황에서 항상 같은 결정을 내린다. 플레이어는 패턴을 금방 파악한다

이 프로젝트는 다른 접근을 시도한다: **게임과 함께 배포할 수 있는 소형 LLM(Large Language Model, 대규모 언어 모델)을 파인튜닝(fine-tuning, 사전 학습된 모델을 특정 태스크에 맞게 추가 학습)하여 전략 게임 AI를 만든다.**

### 1.2 목표: "생각하는 느낌"의 AI

이 프로젝트의 목적은 최적 판단이 아니다. 게임 AI에게 중요한 것은:

1. **명백한 실수를 피하면서** 합리적 범위 안에서 다양한 판단을 내리는 것
2. **프롬프트(prompt, 모델에 주는 지시문)만 바꿔서 행동 스타일을 변경**할 수 있는 것
3. 플레이어에게 "이 AI가 생각하고 있다"는 느낌을 주는 것

행동 트리로는 (2)가 특히 어렵다. 공격적 AI와 방어적 AI를 만들려면 별도의 트리를 설계해야 한다. LLM 기반이라면 시스템 프롬프트 한 줄만 바꾸면 된다.

### 1.3 검증 대상: 유닛 생산 결정

첫 번째 테스트 케이스로 **유닛 생산 결정**을 선택했다. 주어진 예산과 적 편성을 보고 아군 유닛 조합을 결정하는 태스크다. 이 태스크는:

- 입출력이 명확하다 (JSON 형태의 구조화된 출력)
- 정답을 시뮬레이션으로 검증할 수 있다
- 게임 복잡도를 점진적으로 높일 수 있다

장기적으로는 역할별 특화 모델을 게임 시스템의 부품으로 조합하고, 행동 트리 상위의 전략 레이어로 게임 엔진에 통합하는 것을 목표로 한다.

### 1.4 점진적 검증 전략

한 번에 복잡한 문제를 풀지 않고, 단계적으로 게임 복잡도를 높이며 검증했다:

| Phase | 게임 규모 | 검증 목표 |
|-------|----------|----------|
| Phase 1 | 유닛 3종, 자원 1종 | 파이프라인이 동작하는가 |
| Phase 2 | 유닛 7종, 자원 2종, 지형, 시너지 | 복잡한 규칙도 학습 가능한가 |
| Phase 2.5 | + 성향 제어 + MLP 대조군 | 프롬프트로 행동 스타일을 바꿀 수 있는가 |
| 1B 스케일업 | 모델 크기 270M → 1B | 모델이 커지면 일반화가 개선되는가 |

---

## 2. 게임 규칙

### 2.1 유닛 정의 (7종)

| 유닛 | 골드 | 마나 | HP (체력) | ATK (공격력) | 역할 |
|------|------|------|-----------|-------------|------|
| Warrior | 3 | 0 | 10 | 4 | melee (근접) |
| Archer | 2 | 0 | 6 | 3 | ranged (원거리) |
| Cavalry | 4 | 0 | 8 | 5 | charge (돌격) |
| Mage | 3 | 3 | 5 | 5 | magic (마법) |
| Assassin | 3 | 2 | 5 | 6 | stealth (은신) |
| Golem | 5 | 2 | 16 | 3 | tank (방어) |
| Healer | 2 | 3 | 4 | 1 | support (지원) |

Phase 1에서는 Warrior/Archer/Cavalry 3종만 사용했고, Phase 2부터 7종 전체를 사용한다.

### 2.2 상성 관계 (counter, 1.5배 공격 배율)

유닛 간 상성이 있으며, 강점 대상을 공격할 때 공격력이 1.5배가 된다.

| 공격자 | 강점 대상 |
|--------|----------|
| Warrior | Archer, Assassin |
| Archer | Cavalry, Mage |
| Cavalry | Warrior, Healer |
| Mage | Warrior, Golem |
| Assassin | Mage, Archer |
| Golem | Cavalry, Assassin |
| Healer | (없음) |

Phase 1에서는 2.0배 배율의 순수 가위바위보(RPS, Rock-Paper-Scissors) 구조를 사용했다.

### 2.3 지형 (terrain, 4종)

전투 지형에 따라 특정 유닛의 공격력이 증감한다.

| 지형 | 효과 |
|------|------|
| Plains (평원) | 보너스 없음 |
| Forest (숲) | Archer +30%, Assassin +20% |
| Mountain (산) | Warrior +20%, Golem +30% |
| River (강) | Mage +30%, Cavalry x0.8 |

### 2.4 시너지 (synergy, 같은 유닛 다수 배치 시 보너스)

| 이름 | 발동 조건 | 효과 |
|------|----------|------|
| Cavalry Charge | Cavalry 2마리 이상 | Cavalry ATK +15% |
| Arcane Resonance | Mage 2마리 이상 | Mage ATK +20% |
| Shield Wall | Warrior 3마리 이상 | Warrior HP +20% |

### 2.5 자원

- **골드 (gold)**: 15~25 (시나리오마다 랜덤)
- **마나 (mana)**: 5~10 (시나리오마다 랜덤)

Phase 1에서는 골드만 사용했다.

---

## 3. 데이터 생성 방법

### 3.1 왜 시뮬레이션 기반 데이터인가

LLM을 파인튜닝하려면 "이 상황에서 이런 편성이 좋다"는 학습 데이터가 필요하다. 두 가지 접근이 가능하다:

1. **사람이 라벨링**: 비용이 높고, 일관성 확보가 어렵다
2. **시뮬레이션으로 자동 생성**: 규칙 엔진이 모든 가능한 편성을 열거하고, 전투 시뮬레이션으로 최적 편성을 결정한다

이 프로젝트는 (2)를 선택했다. 규칙과 시뮬레이션이 명확하므로 **정답이 객관적이고, 시드(seed, 난수 초기값) 고정으로 완전 재현이 가능하다.**

### 3.2 전투 시뮬레이션

턴제 동시 공격 방식(simultaneous turn-based)의 전투 엔진으로 편성의 전투력을 측정한다.

**전투 루프 (매 턴):**
1. 생존 유닛 기준 시너지 배율 재계산 (동적 활성화/비활성화)
2. 양측 동시 공격: 각 공격자가 가장 효과적인 대상을 집중 공격 (greedy focus-fire, 탐욕적 집중 사격)
3. 유효 공격력 = `base_atk x terrain_bonus x counter_mult x synergy_mult`
4. 피해 적용 후 HP <= 0 유닛 제거
5. 한쪽 전멸 또는 100라운드까지 반복

**전투 점수 (Score):**

| 결과 | 공식 | 범위 |
|------|------|------|
| 아군 승리 | `1.0 + (생존 아군 HP / 초기 아군 HP)` | [1.0, 2.0] |
| 아군 패배 | `1.0 - (생존 적군 HP / 초기 적군 HP)` | [0.0, 1.0] |
| 양측 전멸 | `1.0` | 1.0 |
| 양측 생존 | `아군HP / (아군HP + 적군HP) x 2.0` | [0.0, 2.0] |

시뮬레이션은 score, rounds(소요 라운드), hp_remaining(아군 잔여 HP) 3가지를 반환한다.

### 3.3 시나리오 생성 과정

1. **난이도 샘플링**: easy/medium/hard를 3:4:3 비율로 추출
   - easy: 적군 1종 집중 (예산 70~100%)
   - medium: 적군 2종 분산
   - hard: 적군 4종 혼합
2. **예산 랜덤 할당**: 골드 15~25, 마나 5~10
3. **지형 랜덤 선택**: 4종 중 하나
4. **적군 편성 생성**: 난이도 기반 유닛 수/종류 결정
5. **후보 열거**: 예산 내 가능한 모든 아군 편성을 brute-force(전수 탐색)로 열거
6. **전체 시뮬레이션**: 모든 후보 편성 vs 적군 전투 수행
7. **성향별 최적 편성 선택** (아래 3.4)

### 3.4 성향 선택 기준 (Phase 2.5+)

score가 최적의 70% 이상인 후보 중에서:

| 성향 | 선택 기준 | 동점 처리 |
|------|----------|----------|
| **aggressive** (공격적) | 킬 라운드 수(rounds) 최소 | score 높은 쪽 |
| **balanced** (균형) | score 최대 (전체 최적) | - |
| **defensive** (방어적) | 아군 잔여 HP(hp_remaining) 최대 | score 높은 쪽 |

이 기준은 시뮬레이션 결과에 기반하므로, 성향 간 차이가 전투 역학에서 자연스럽게 도출된다.

### 3.5 프롬프트 포맷

**시스템 프롬프트:**
```
You are a strategy game AI advisor.
Play style: {disposition} -- {disposition_desc}

Available function:
produce_units(archer: int, assassin: int, cavalry: int, golem: int,
              healer: int, mage: int, warrior: int) -> Produces the
              specified number of each unit type.
```

**성향 설명 -- Training (학습에 사용):**
- aggressive: "Prioritize high damage output. Favor offensive units over tanks and healers."
- balanced: "Find the optimal balance between offense and defense."
- defensive: "Prioritize survivability. Favor tanks and healers to outlast the enemy."

**성향 설명 -- Unseen (평가에서만 사용, 학습에 미노출):**
- aggressive: "Maximize kills per round. End battles quickly."
- balanced: "Weigh all tactical factors equally before deciding."
- defensive: "Minimize casualties. Keep your army intact."

**유저 프롬프트 (예시):**
```
Enemy composition: assassin x2, warrior x3
Your budget: 15 gold, 10 mana
Unit costs: archer=2g, assassin=3g+2m, cavalry=4g, golem=5g+2m,
            healer=2g+3m, mage=3g+3m, warrior=3g
Terrain: plains (no bonuses)
Counters: warrior beats archer/assassin, archer beats cavalry/mage, ...
Synergies: 2+ cavalry → cavalry ATK+15%, 2+ mage → mage ATK+20%, ...
```

**모델 응답 (학습 정답):**
```
produce_units(archer=1, assassin=1, cavalry=1, golem=0, healer=0, mage=1, warrior=1)
```

### 3.6 데이터셋 규모

| Phase | Train | Eval | 비고 |
|-------|-------|------|------|
| Phase 1 | 5,000건 | 1,000건 | 고유 조합 26종 |
| Phase 2 | 15,000건 | 3,750건 (ID) + 500건 (OOD) | OOD: 학습 범위 밖 예산 |
| Phase 2.5+ | 36,000건 (12K x 3성향) | 9,000건 (3K x 3성향) | 시나리오 단위 분할 |

모든 데이터는 시드 42로 생성되어 완전 재현 가능하다.

---

## 4. 학습 설정

### 4.1 모델 선정

| 항목 | 270M (Phase 1~2.5) | 1B (스케일업) |
|------|--------------------|--------------| 
| 모델 | FunctionGemma 270M | Gemma 3 1B |
| HuggingFace ID | google/functiongemma-270m-it | unsloth/gemma-3-1b-it-bnb-4bit |
| 파라미터 수 | 270M | 1,003M |
| 양자화 (quantization) | 4-bit QLoRA | 4-bit QLoRA |
| 아키텍처 | Gemma 2 기반 | Gemma 3 |

FunctionGemma는 function calling(함수 호출 형태의 구조화된 출력)에 특화된 모델이다. `produce_units(...)` 형태의 출력을 안정적으로 생성하는 데 유리하다. 1B 스케일업 시에도 동일 계열(Gemma)을 사용하여 아키텍처 차이를 통제했다.

### 4.2 LoRA 설정 (전 실험 공통)

LoRA(Low-Rank Adaptation, 저랭크 적응)는 모델 전체를 학습하지 않고, 소수의 파라미터만 추가하여 효율적으로 파인튜닝하는 기법이다.

| 항목 | 값 |
|------|-----|
| Rank (r, 랭크) | 16 |
| Alpha (스케일링 팩터) | 32 |
| Dropout | 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj |

### 4.3 학습 하이퍼파라미터

| 항목 | exp_004 (Phase 2) | exp_007 (Phase 2.5, 270M) | exp_011 (1B, 4ep) | exp_012 (1B, 10ep) |
|------|-------------------|--------------------------|-------------------|-------------------|
| Epochs | 6 | 4 | 4 | **10** |
| Batch size | 8 | 16 | 8 | 8 |
| Gradient accumulation (기울기 누적) | 2 | 2 | 4 | 4 |
| Effective batch (실효 배치) | 16 | 32 | 32 | 32 |
| Learning rate (학습률) | 2e-4 | 2e-4 | 1e-4 | 1e-4 |
| Warmup ratio (워밍업 비율) | 0.1 | 0.1 | 0.1 | 0.1 |
| Weight decay (가중치 감쇠) | 0.01 | 0.01 | 0.01 | 0.01 |
| Early stopping patience | 없음 | 없음 | 3 | 3 |
| Instruction masking | Off (Phase 1~2 초기) | On | On | On |
| Seed | 42 | 42 | 42 | 42 |

Instruction masking(명령어 마스킹)은 학습 시 모델 응답 부분에만 loss(손실 함수)를 계산하고, 시스템/유저 프롬프트에는 계산하지 않는 기법이다. Phase 2부터 적용.

### 4.4 학습 인프라

- GPU: NVIDIA GeForce RTX 4090 (24GB VRAM)
- Framework: Unsloth + TRL(Transformer Reinforcement Learning), Transformers
- CUDA 12.8, PyTorch, BFloat16
- 소요 시간: 270M 약 2시간, 1B 약 9~11시간

---

## 5. 평가 방법론

### 5.1 포맷 준수율 (Format Compliance)

모델 출력이 `produce_units(unit1=N, ...)` 형태로 파싱(parsing, 구문 분석) 가능한지 검사한다. 정규식으로 추출 후 7개 유닛 타입 모두에 정수 값이 존재하는지, 예산을 초과하지 않는지 확인한다.

```
format_rate = 파싱 성공 건수 / 전체 건수
```

### 5.2 전략 허용 일치 (Strategic Acceptable)

모델 편성의 전투 점수가 최적의 80% 이상인 비율. **"명백한 실수를 하지 않는가"**의 기준이다.

```
acceptable = (model_score >= optimal_score x 0.8)
```

### 5.3 Optimality Gap (최적 대비 성능 손실률)

최적 편성 대비 모델 편성의 상대적 점수 손실. 0에 가까울수록 좋다.

```
gap = max((optimal_score - model_score) / optimal_score, 0.0)
```

### 5.4 일관성 (Consistency)

동일 입력에 대해 5회 추론(1회 greedy + 4회 sampling, 온도 t=0.5)한 결과의 다수결(majority vote) 일치 비율. 100개 시나리오에서 측정한다.

```
consistency = sum(majority_count[i]) / (scenarios x runs)
```

### 5.5 성향 분리도 (Disposition Separation)

동일 전장에서 성향만 바꿔 추론한 결과를 paired t-test(대응 표본 t-검정)로 비교한다. 2,854개 고유 시나리오 x 3성향.

| 비교 | 축 | 기대 방향 |
|------|-----|----------|
| aggressive vs balanced | rounds | t < 0 (aggressive가 더 빠른 킬) |
| defensive vs balanced | hp_remaining | t > 0 (defensive가 더 높은 생존) |
| aggressive vs defensive | rounds | t < 0 (aggressive가 더 빠름) |

Bonferroni 보정(다중 비교 보정): alpha = 0.05 / 3 = 0.0167. 3쌍 모두 p < 0.0167이면 유의미.

### 5.6 성향 적합도 (Disposition Fitness)

성향이 balanced보다 자기 축에서 실제로 우위인 시나리오 비율.

```
agg_fitness = mean(agg_rounds < bal_rounds)  -- aggressive가 더 빨리 킬
def_fitness = mean(def_hp_remaining > bal_hp_remaining)  -- defensive가 HP 더 보존
```

### 5.7 성향 합리성 (Disposition Rationality)

성향을 따르면서도 전투력을 유지하는지. 성향별 optimality gap으로 측정. 목표: gap mean < 0.2.

### 5.8 Unseen Prompt 동일 출력률

학습에 사용하지 않은 새로운 성향 프롬프트로 테스트했을 때, 성향 간 동일 출력을 내는 비율. **이 값이 낮을수록 모델이 프롬프트를 의미적으로 이해한 것**이고, 높을수록 패턴 암기에 의존한 것.

```
identical_rate = count(agg_output == bal_output) / total_scenarios
```

---

## 6. 실험 결과

### 6.1 Phase 1: 파이프라인 검증 (exp_001~002)

**게임 설정**: 유닛 3종(Warrior/Archer/Cavalry), 자원 1종(골드), 순수 가위바위보 상성(2.0배 배율).

Phase 1의 목적은 "파이프라인이 동작하는가"를 확인하는 것이었다.

**exp_001: merged 모델 손상**

학습 후 모델 가중치를 병합(merge)하여 저장했더니 출력이 깨졌다. Unsloth의 `save_pretrained_merged()`가 FunctionGemma 270M에서 가중치를 올바르게 병합하지 못하는 문제였다.

| 지표 | 결과 | 목표 |
|------|------|------|
| 포맷 준수율 | 17.4% | >= 95% |
| 전략 (허용) | 11.5% | >= 90% |
| 일관성 | 90.3% | >= 85% |

**exp_002: adapter 추론으로 전환 -- 전 지표 달성**

병합 대신 adapter(추가 학습된 소규모 가중치)를 직접 로드하여 추론하는 방식으로 변경했다.

| 지표 | 결과 | 목표 |
|------|------|------|
| 포맷 준수율 | **100%** | >= 95% |
| 전략 (정확) | **99.9%** | >= 70% |
| 전략 (허용) | **100%** | >= 90% |
| 일관성 | **100%** | >= 85% |

**Phase 1 교훈:**

파이프라인은 동작하지만, 이 결과로 AI의 전략 능력이 증명된 것은 아니다. 고유 정답은 26종뿐이었고, 정답당 평균 190회 반복 학습했으므로 사실상 **룩업 테이블(lookup table, 정답 표) 암기**에 가까웠다. 또한 eval 데이터가 train과 동일 분포여서 OOD(Out-of-Distribution, 학습 분포 밖) 테스트도 없었다.

기술적으로는 세 가지 교훈을 얻었다:
1. merged 모델 비호환 → adapter 기반 추론을 기본으로
2. 스코어링 모델이 세 차례 변경됨 → Phase 2에서 전투 시뮬레이션으로 교체
3. instruction masking 미적용 → Phase 2부터 적용

### 6.2 Phase 2: 게임 복잡도 확장 (exp_003~004)

**게임 설정**: 유닛 7종, 자원 2종(gold/mana), 지형 4종, 시너지 3종, 상성 1.5배.

Phase 2의 목적은 "복잡한 규칙도 학습 가능한가"를 확인하는 것이었다.

**exp_003: 데이터 부족으로 미달**

4,000건의 학습 데이터와 2 epoch으로는 복잡해진 규칙을 충분히 학습하지 못했다.

| 지표 | 결과 | 목표 |
|------|------|------|
| 포맷 준수율 | 87.2% | >= 95% |
| 전략 (허용) | 85.0% | >= 90% |
| 일관성 | 60.8% | >= 85% |

**exp_004: 데이터 증량 + epoch 증가 -- 목표 달성**

학습 데이터를 15,000건으로 3.75배 늘리고, epoch을 6으로 증가시켰다.

| 지표 | exp_003 | exp_004 | 목표 |
|------|---------|---------|------|
| 포맷 준수율 | 87.2% | **95.4%** | >= 95% |
| 전략 (허용) | 85.0% | **95.0%** | >= 90% |
| 일관성 | 60.8% | **87.0%** | >= 85% |
| Gap mean | - | 0.009 | < 0.2 |

**OOD 평가** (학습 범위 밖 예산: 골드 26~30, 마나 11~13):

| 지표 | 결과 | 비고 |
|------|------|------|
| 포맷 준수율 | 100% | |
| 전략 (정확) | 0.6% | 정확한 유닛 수는 학습 범위 내에서만 가능 |
| 전략 (허용) | **91.4%** | 학습 범위 밖에서도 합리적 선택 |

**핵심 발견: 상성 역행률 지표 폐기**

당초 "상성에 불리한 유닛을 생산하는 비율"을 측정하려 했으나, 1.5배 배율 환경에서는 최적 해 자체가 39.8% 역행하는 것으로 나타났다. 이유는 1.5배 상성 보너스보다 유닛의 비용 대비 기본 스탯(예: Assassin의 3골드에 ATK 6)이 편성 효율에 더 큰 영향을 미치기 때문이다. 상성을 무시하고 효율적인 유닛을 뽑는 것이 오히려 최적이 되므로, 이 지표의 전제 자체가 무효였다. 폐기 결정.

**Phase 2 교훈:**

데이터와 학습 시간을 충분히 주면 270M 모델도 복잡한 규칙을 학습한다. 그러나 현재 파이프라인은 본질적으로 knapsack 최적화(배낭 문제, 제한된 자원으로 최대 가치를 얻는 조합 문제)이며, LLM의 고유 가치(언어 이해, 맥락 파악)를 활용하지 못하고 있었다. 방향 전환이 필요했다.

### 6.3 Phase 2.5: 성향 제어 (exp_006~007)

**추가 설정**: 동일 시나리오에서 aggressive/balanced/defensive 3가지 성향 프롬프트로 데이터 생성. MLP(Multi-Layer Perceptron, 다층 퍼셉트론) 대조군 추가.

Phase 2.5의 목적은 "프롬프트만 바꿔서 행동 스타일을 변경할 수 있는가"를 검증하는 것이었다. 이것이 행동 트리 대비 LLM의 핵심 장점이다.

**exp_006: 고정 템플릿 문제 발견**

성향 선택 기준을 유닛의 base ATK 합(공격적) / base HP 합(방어적)으로 설정했더니, aggressive가 항상 같은 유닛 조합(ATK 높은 유닛)을 선택하는 고정 템플릿 문제가 발생했다. aggressive의 optimality gap이 0.211로 높아 합리성이 부족했다.

**exp_007: 시뮬레이션 기반 기준으로 변경 -- 3/4 달성**

성향 선택 기준을 시뮬레이션 결과(rounds, hp_remaining)로 변경하여 고정 템플릿 문제를 해결했다.

#### 기본 성능

| 지표 | 결과 | 목표 | 판정 |
|------|------|------|------|
| 포맷 준수율 | 94.0% | >= 95% | 근소 미달 |
| 전략 (허용) | **92.2%** | >= 90% | 달성 |
| 일관성 | **80.2%** | 80~90% | 달성 |

포맷 미달의 86%는 "올바른 형식이지만 골드 예산을 정확히 +1 초과"하는 산술 오류였다. 270M 모델의 산술 능력 한계이며, 추론 후 후처리(예산 초과 시 유닛 1개 감소)로 해결 가능하다.

#### 성향 분리: 달성

| 비교 | t-stat | p-value | 유의미 |
|------|--------|---------|--------|
| aggressive vs balanced (rounds) | -35.9 | < 0.0001 | **YES** |
| defensive vs balanced (hp_remaining) | +33.6 | < 0.0001 | **YES** |
| aggressive vs defensive (rounds) | -51.4 | < 0.0001 | **YES** |

동일 전장에서 프롬프트만 바꾸면 모델 출력이 통계적으로 유의미하게 달라진다. Bonferroni 보정 후에도 모두 유의미.

#### 합리성: 달성

| 성향 | gap mean | 해석 |
|------|----------|------|
| aggressive | 0.039 (3.9%) | 최적 대비 3.9% 손실 |
| balanced | 0.017 (1.7%) | 거의 최적 |
| defensive | 0.034 (3.4%) | 최적 대비 3.4% 손실 |

성향을 따르면서도 전투력 손실이 4% 이하로 미미하다.

#### LLM vs MLP: LLM 우위

MLP 대조군(16 -> 128 -> 128 -> 7, ReLU, MSE loss)과 동일 데이터로 비교했다.

**분리도 (t-stat 절대값, 클수록 분리가 뚜렷):**

| 비교 | LLM | MLP |
|------|-----|-----|
| agg vs bal (rounds) | **35.9** | 29.4 |
| def vs bal (hp_rem) | **33.6** | 23.1 |
| agg vs def (rounds) | **51.4** | 41.5 |

**합리성 (gap mean, 작을수록 좋음):**

| 성향 | LLM | MLP | LLM 우위 |
|------|-----|-----|---------|
| aggressive | **0.039** | 0.092 | 2.4배 |
| balanced | **0.017** | 0.065 | 3.8배 |
| defensive | **0.034** | 0.080 | 2.4배 |

LLM이 분리도와 합리성 모두에서 MLP를 상회했다.

#### Unseen Prompt: 미달 (270M 한계)

학습에 사용하지 않은 새로운 프롬프트로 테스트한 결과:

| 비교 | Training t-stat | Unseen t-stat | Unseen p-value |
|------|----------------|---------------|----------------|
| agg vs bal | -35.9 | **-4.0** | 0.00005 |
| def vs bal | +33.6 | **+6.1** | < 0.0001 |
| agg vs def | -51.4 | **-9.7** | < 0.0001 |

통계적 유의미성은 있으나 실질적 효과는 미미했다. **77%의 시나리오에서 세 성향 모두 동일한 출력을 생성**했다. t-stat 유의미는 나머지 23%의 작은 차이가 n=2,760의 큰 표본에서 검출된 것이다. 270M 모델은 학습 시 본 프롬프트 패턴을 암기한 것이지, 프롬프트를 의미적으로 이해한 것이 아니었다.

#### 암기 vs 일반화 분석

| 질문 | 값 | 해석 |
|------|-----|------|
| 학습 데이터에서 본 편성 조합 사용? | 98.0% | 편성 "어휘"는 학습 범위 내 |
| 같은 시나리오의 정답과 정확히 일치? | 25.6% | 시나리오별 암기는 아님 |
| 정답과 다를 때 acceptable? | 94.5% | 다른 답을 내도 합리적 |
| 정답보다 score가 높은 답? | 17.1% | 패턴 재조합의 증거 -- 단, 아래 주의 |

"정답보다 score가 높은 답" 17.1%를 성향 축으로 교차 검증한 결과, aggressive 80건 중 rounds도 같거나 빠른 건 7건(8.8%)에 불과했고, 나머지 73건은 balanced 방향으로 회귀한 것이었다. **score 상승은 "더 나은 전략 발견"이 아니라 "성향 제어 실패"의 부산물이었다.**

**결론: 270M 모델은 규칙 엔진의 단순 복사기는 아니다** (시나리오별 암기 25.6%, 다른 답의 94.5%가 acceptable). 그러나 규칙 엔진을 넘어서는 창발적 전략 발견은 거의 관찰되지 않았다 (1.0%).

#### Phase 2.5 최종 판정

| 기준 | 목표 | 결과 | 판정 |
|------|------|------|------|
| 성향 분리 | 3쌍 p < 0.017 | 모두 p < 0.0001 | **달성** |
| 합리성 | gap mean < 0.2 | 0.017~0.039 | **달성** |
| LLM >= MLP (학습 분포) | 분리도+합리성 우위 | 전 지표 LLM 우위 | **달성** |
| LLM > MLP (unseen prompt) | LLM만 unseen에서 분리 유지 | 77% 동일 출력, 실질적 효과 미미 | **미달** |

### 6.4 1B 스케일업 (exp_011~012)

**핵심 질문: "unseen prompt 미달이 270M의 한계인가, 접근법 자체의 한계인가?"**

동일 파이프라인, 동일 데이터에서 모델 크기만 270M -> 1B로 변경하여 실험을 재현했다. 추가로 epoch 수를 4 -> 10으로 늘려 학습량 효과도 검증했다.

#### 학습 결과

| 항목 | exp_007 (270M) | exp_011 (1B, 4ep) | exp_012 (1B, 10ep) |
|------|---------------|-------------------|-------------------|
| Train loss | 0.039 | 0.102 | 0.066 |
| Eval loss | 0.040 | 0.043 | **0.030** |
| 소요 시간 | ~2시간 | ~9시간 | ~10.7시간 |
| Early stopping | - | 미발동 | 미발동 |

exp_012는 10 epoch 동안 eval loss가 지속 감소(0.0995 -> 0.0304, 총 69.4% 감소)했고, early stopping(조기 종료, patience 3)이 발동하지 않았다.

#### Standard 평가 (9,000 시나리오)

| 지표 | 목표 | 270M | 1B 4ep | 1B 10ep |
|------|------|------|--------|---------|
| 포맷 준수율 | >= 95% | 94.0% | 96.6% | **96.7%** |
| 전략 최적 일치 | (참고) | 41.2% | 38.8% | **48.0%** |
| 전략 허용 일치 | >= 90% | 92.2% | 92.3% | **94.2%** |
| 일관성 | 80~90% | 80.2% | 77.6% | **88.8%** |
| Gap mean | < 0.2 | **0.030** | 0.046 | 0.033 |
| Gap median | - | 0.005 | 0.009 | **0.001** |

#### Training Prompt 성향 분리도

| 비교 | 270M | 1B 4ep | 1B 10ep |
|------|------|--------|---------|
| agg rounds vs bal | -35.9 | -30.9 | **-34.5** |
| def hp_rem vs bal | +33.6 | +29.7 | **+33.7** |
| agg rounds vs def | -51.4 | -44.3 | **-50.5** |
| 전체 유의미 | YES | YES | **YES** |

#### Training Prompt 합리성 (gap mean)

| 성향 | 270M | 1B 4ep | 1B 10ep |
|------|------|--------|---------|
| aggressive | **0.039** | 0.065 | 0.048 |
| balanced | **0.017** | 0.034 | 0.019 |
| defensive | **0.034** | 0.043 | **0.033** |

exp_012(10ep)의 training prompt 성능이 270M과 거의 동등한 수준으로 회복되었다. 4ep에서 보였던 gap 열세가 대부분 해소.

#### Unseen Prompt -- 핵심 결과

주목할 점은 동일 출력률이 59.1%(4ep) → 64.3%(10ep)로 **오히려 악화**되었다는 것이다. 추가 학습이 training prompt 패턴의 암기를 강화하면서, unseen prompt를 만났을 때 기본값(balanced)으로 회귀하는 경향이 심해진 것이다. 반면 분리도 t-stat은 강화되었는데, 이는 동일하지 않은 36%의 시나리오에서 차이 폭이 더 커졌기 때문이다.

**분리도:**

| 비교 | 270M | 1B 4ep | 1B 10ep | 개선 (270M 대비) |
|------|------|--------|---------|----------------|
| agg rounds vs bal | -4.0 | -9.1 | **-14.1** | **3.5배** |
| def hp_rem vs bal | +6.1 | +12.7 | **+24.2** | **4.0배** |
| agg rounds vs def | -9.7 | -19.0 | **-32.6** | **3.4배** |

**동일 출력률 (핵심 지표):**

| 지표 | 270M | 1B 4ep | 1B 10ep |
|------|------|--------|---------|
| agg==bal 동일 출력 | 76.2% | **59.1%** | 64.3% |
| Z-test vs 270M | - | z=13.81 | z=9.87 |
| 통계적 유의미 | - | **YES** | **YES** |

**적합도:**

| 지표 | 270M | 1B 4ep | 1B 10ep |
|------|------|--------|---------|
| agg 빠른 킬 | 6.5% | 14.2% | **15.6%** |
| def HP 보존 | 13.5% | 35.1% | **50.1%** |

**합리성 (Unseen):**

| 성향 | 270M | 1B 4ep | 1B 10ep |
|------|------|--------|---------|
| aggressive | 0.025 | 0.052 | **0.030** |
| balanced | 0.023 | 0.038 | **0.021** |
| defensive | 0.024 | 0.046 | **0.038** |

---

## 7. 종합 비교

| 카테고리 | 지표 | 270M | 1B 4ep | 1B 10ep | 최우위 |
|---------|------|------|--------|---------|--------|
| **Standard** | 포맷 | 94.0% | 96.6% | **96.7%** | 1B 10ep |
| | 허용 일치 | 92.2% | 92.3% | **94.2%** | 1B 10ep |
| | 일관성 | 80.2% | 77.6% | **88.8%** | 1B 10ep |
| | gap mean | **0.030** | 0.046 | 0.033 | 270M |
| **Training Disp.** | 분리도 t-stat | 35~51 | 30~44 | **34~50** | 270M ~ 1B 10ep |
| | gap mean (bal) | **0.017** | 0.034 | 0.019 | 270M ~ 1B 10ep |
| | def HP 보존 | 57.6% | 58.8% | **60.5%** | 1B 10ep |
| **Unseen** | **동일 출력률** | 76.2% | **59.1%** | 64.3% | **1B 4ep** |
| | **t-stat 절대값** | 4~10 | 9~19 | **14~33** | **1B 10ep** |
| | agg 적합도 | 6.5% | 14.2% | **15.6%** | 1B 10ep |
| | **def 적합도** | 13.5% | 35.1% | **50.1%** | **1B 10ep** |
| | gap mean (bal) | 0.023 | 0.038 | **0.021** | 1B 10ep |

이 표에서 핵심은 **1B 10ep이 training 지표에서 가장 우수하지만, unseen 동일 출력률에서는 1B 4ep(59.1%)이 더 낫다**는 점이다. 추가 학습은 training 성능을 올리지만 unseen 일반화를 악화시키는 트레이드오프가 있다. 단일 최적 모델은 없으며, 용도에 따라 선택이 달라진다: training prompt만 쓸 거면 10ep, unseen 일반화가 중요하면 4ep이 낫다.

---

## 8. 핵심 발견과 한계

### 8.1 핵심 발견

#### 1. 프롬프트 기반 성향 제어가 작동한다

동일 전장에서 시스템 프롬프트만 바꾸면 모델의 유닛 생산 결정이 통계적으로 유의미하게 달라진다. aggressive는 더 빠른 킬을, defensive는 더 높은 생존을 선택한다. 행동 트리에서는 별도의 트리를 설계해야 할 일을 프롬프트 한 줄로 달성할 수 있다.

#### 2. 단순 신경망(MLP) 대비 LLM이 우수하다

동일 데이터, 동일 태스크에서 LLM이 MLP보다 성향 분리도와 합리성 모두에서 우위를 보였다. MLP의 합리성 gap이 0.065~0.092인 반면 LLM은 0.017~0.039으로 2~4배 우수했다.

#### 3. 모델 크기를 키우면 일반화가 개선된다

270M에서 1B로 스케일업 시, unseen prompt 동일 출력률이 76.2%에서 59.1%로 감소하고 분리도 t-stat이 3~4배 강화되었다. **unseen prompt 미달은 접근법의 한계가 아니라 모델 크기의 한계였다.**

#### 4. 추가 학습은 일반화를 개선하지 않는다

1B 모델에서 epoch을 4에서 10으로 늘리면 training 분포 내 성능은 270M 수준으로 회복되지만, unseen 동일 출력률은 59.1%에서 64.3%로 오히려 악화되었다. **일반화는 학습량이 아니라 모델 용량의 함수다.**

#### 5. Unseen defensive 적합도 50.1%

1B 10ep 모델이 "Minimize casualties. Keep your army intact."라는 학습에 없던 프롬프트를 읽고, balanced보다 방어적인 편성을 선택하는 빈도가 50.1%였다. 다만 이는 동전 던지기 수준이며, 64.3%가 동일 출력인 상태에서 나머지 35.7%의 절반이 방어적인 것이므로 "의미 이해"보다는 **학습된 패턴이 부분적으로 전이**된 것에 가깝다. 270M의 13.5%에서 크게 개선된 것은 사실이지만, 이 수치만으로 프롬프트 이해를 주장하기는 어렵다.

### 8.2 한계

#### 1. 전략적 "사고"가 아닌 패턴 재조합

모델은 학습한 편성 어휘 안에서 시나리오에 맞는 합리적 선택을 하지만, 규칙 엔진을 넘어서는 창발적 전략 발견은 거의 없다 (1.0%). 학습 데이터에서 본 편성 조합 사용률 98.0%, 시나리오별 정확 일치율 25.6%로, "편성 어휘 암기 + 시나리오별 재조합"이 실체에 가깝다.

#### 2. Unseen prompt 일반화는 부분적

1B에서도 59~64%의 시나리오에서 동일 출력을 생성한다. 3B+ 모델에서 추가 개선 가능성이 높지만 미검증이다.

#### 3. 게임 복잡도가 낮다

현재 태스크는 single-turn knapsack(단일 턴 배낭 문제)이다. `score = 1 + HP비율` 공식에서 빠른 킬과 높은 score가 구조적으로 일치하여, optimal과 aggressive가 겹치는 시나리오가 54~64%에 달한다. 멀티턴(multi-turn, 여러 턴에 걸친 의사결정), 불완전 정보(fog of war), 경제 관리 등 실전에 가까운 복잡도에서 재검증이 필요하다.

#### 4. 포맷 산술 오류

270M 모델에서 포맷 실패의 86%가 "+1 골드 초과"로, 텍스트 생성 모델의 산술 능력 한계다. 1B에서 96.7%로 개선되었지만, 실전 배포 시 후처리 레이어(예산 초과 시 유닛 감소)는 어차피 필요하다.

---

## 9. 재현 방법

### 환경 설정

- Python 3.11, conda 환경
- GPU: NVIDIA RTX 4090 (24GB VRAM) 이상

### 데이터 생성

```bash
conda run -n unsloth_env python -m src.datagen.generator \
  --rules configs/rules/unit_rules.yaml --seed 42 \
  --train-size 12000 --eval-size 3000
```

### 270M 학습 (exp_007)

```bash
conda run -n unsloth_env python -m src.training.train \
  --config configs/training/train_config.yaml
```

### 1B 학습

```bash
# exp_011 (4 epoch)
conda run -n unsloth_env python -m src.training.train \
  --config configs/training/train_config_1b_full.yaml

# exp_012 (10 epoch)
conda run -n unsloth_env python -m src.training.train \
  --config configs/training/train_config_1b_full_v2.yaml
```

### 평가

```bash
# Standard 평가
conda run -n unsloth_env python -m src.eval.evaluate \
  --model models/exp_0XX/adapter \
  --eval-data data/generated/eval.jsonl \
  --rules configs/rules/unit_rules.yaml \
  --output models/exp_0XX/results/standard_eval.json \
  --eval-mode standard --consistency-runs 5

# Disposition 평가 (Training prompt)
conda run -n unsloth_env python -m src.eval.evaluate \
  --model models/exp_0XX/adapter \
  --eval-data data/generated/eval.jsonl \
  --rules configs/rules/unit_rules.yaml \
  --output models/exp_0XX/results/disposition_eval.json \
  --eval-mode disposition

# Unseen prompt 평가
conda run -n unsloth_env python -m src.eval.evaluate \
  --model models/exp_0XX/adapter \
  --eval-data data/generated/eval.jsonl \
  --rules configs/rules/unit_rules.yaml \
  --output models/exp_0XX/results/unseen_disposition_eval.json \
  --eval-mode disposition --unseen-prompt
```

### MLP 대조군

```bash
conda run -n unsloth_env python -m src.eval.mlp_baseline \
  --train data/generated/train.jsonl \
  --eval data/generated/eval.jsonl \
  --rules configs/rules/unit_rules.yaml \
  --seed 42 --output results/mlp_baseline/
```

### 270M vs 1B 비교

```bash
conda run -n unsloth_env python scripts/compare_models.py \
  --baseline models/exp_007/results/standard_eval.json \
  --target models/exp_0XX/results/standard_eval.json \
  --baseline-disp models/exp_007/results/disposition_eval.json \
  --target-disp models/exp_0XX/results/disposition_eval.json \
  --baseline-unseen models/exp_007/results/unseen_disposition_eval.json \
  --target-unseen models/exp_0XX/results/unseen_disposition_eval.json
```
