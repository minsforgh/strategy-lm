# Strategy-LM

**소형 LLM을 게임 AI의 "자연어 통제 레이어"로 통합한 end-to-end 프로젝트.**
자연어 명령 → 파인튜닝 LLM이 구조화된 game intent로 변환 → 시뮬레이터가 편성 결정 → 전투 엔진 → Unity 2D 시각화.

<!-- ▼▼▼ 데모 영상/GIF 여기에 (docs/images/demo.gif 로 저장) ▼▼▼ -->
![데모](docs/images/demo.gif)
<!-- ▲▲▲ 60~90초: 같은 전장에서 명령만 바꿔 편성·전투가 달라지는 장면 ▲▲▲ -->

---

## 한 줄 요약

> 자연어를 게임이 이해하는 **타입 있는 intent JSON**으로 변환하는 LLM 어댑터 + Unity 통합 시연.
> LLM은 *언어 이해*만, 결정론적 시뮬레이터가 *편성 최적화*를 담당한다 (관심사 분리).

## 왜 이 구조인가 (Option D)

```
자연어 명령  →  LLM (intent 추출만)  →  시뮬레이터 (intent→편성)  →  전투 엔진  →  Unity 재생
   "골렘 넣고      {favor:[golem],            golem+archer+...         라운드별 trace      2D 탑다운
    안정적으로"     preserve:0.8}                                                         도형/색/HP바
```

- **왜 LLM이 직접 편성을 안 짜나?** 소형 LLM은 최적화/전투추론에 불안정하다. 직접 편성을 뱉게 했더니 시뮬레이터 모방 → 순환 논리 + 라벨 leakage가 나와 폐기했다. 그래서 **LLM은 NL→intent만, 시뮬레이터가 게임 판단**을 한다.
- **왜 키워드 파서가 아닌가?** "골렘"처럼 명시적 유닛 이름은 키워드로 잡히지만, "단단하게 버티자", "기선제압" 같은 **추상·의역 언어**는 못 잡는다. 그 격차가 곧 LLM의 값 — 키워드 베이스라인 **16%** vs LLM **70%**.
- **intent = 인터페이스 경계.** 언어모델은 어댑터, 게임 로직은 결정론. 프로덕션에서도 권장되는 분리이며, 이 트레이드오프를 설명할 수 있는 것이 핵심.

## 통합 아키텍처 (server-first)

```
[Unity 클라이언트 (C#, Windows)]  ←—— HTTP / localhost ——→  [Python 서버 (WSL)]
   2D 탑다운 시각화                                            LLM + 시뮬레이터 + 전투 엔진
```
HTTP라 언어 무관(C# ↔ Python). Unity는 **시각화만**, 게임 로직은 검증된 Python 자산을 재사용한다.

## 핵심 결과

| 지표 | 값 |
|---|---|
| **Intent 추출 정확도 (overall)** | **70.0%** |
| Held-out (novel) | 67% |
| Multi-field composite | 75% |
| JSON parse 성공률 | 100% |
| 키워드 베이스라인 | 16% |

**스케일링 곡선 (동일 held-out 50)** — 무엇이 정확도를 끌어올렸나:

| 모델 | 정확도(held-out) |
|---|---|
| 270M (r16) | 27% |
| Gemma-1B | 43% |
| Qwen-3B (r16) | 53% |
| 3B + **MLP LoRA** | 60% |
| 3B + MLP + **데이터 보강** (8.6k) | **67%** |

→ 핵심 레버는 **MLP target LoRA (+7pp)** 와 **multi-field 데이터 보강 (+7pp)**. (상세: [docs/experiment_report.md](docs/experiment_report.md))

## 작동 예시 (같은 전장, 명령만 변경)

<!-- ▼ 스크린샷 2장: docs/images/cmd_aggressive.png / cmd_defensive.png ▼ -->
| 명령 | 추출된 intent | 편성 | 전투 |
|---|---|---|---|
| `공격적으로 빠르게 끝내자` | aggression↑ burst↑ | 화력형 | 짧게 섬멸 |
| `골렘 넣고 안정적으로` | favor:[golem] preserve↑ | 골렘 탱커형 | 전열이 버티는 장기전 |

명령의 자연어가 **편성을 실제로 steer**한다. (전열 우선 타겟팅으로 탱커가 앞에서 버티고 후열이 보호되는 과정이 재생에 보임)

## 한계 (정직하게)

- **70%는 프로덕션 신뢰도가 아니다.** 명령 3개 중 1개는 다르게 해석될 수 있다.
- **토이 게임이다.** 7유닛 오토배틀러 + 도형 시각화. 게임성이 아니라 *통합·판단*을 보여주는 테크 데모.
- **다중 favor 비중 불균형.** "A랑 B 위주"에서 효율 좋은 쪽이 우세 — 학습 데이터 다중 favor 편중(10%)에서 옴. 데이터 증강으로 개선 가능하나 통합 시연 우선순위로 보류(측정·진단 완료).
- **단일 턴 + 결정론적 전투.** 멀티턴/불완전 정보 미검증.

## 기술 스택

- **모델**: Qwen2.5-3B-Instruct, QLoRA 4-bit (r32, MLP target), Unsloth + TRL
- **서버**: FastAPI + uvicorn (NL→intent→편성→전투+trace)
- **클라이언트**: Unity 6 (URP), UnityWebRequest + Newtonsoft.Json, TextMeshPro
- **데이터/평가**: 규칙 엔진 자동 생성(시드 고정, 재현 가능), held-out SACRED 50, 4종 baseline 비교
- **하드웨어**: RTX 4090 24GB / WSL2

## 실행 방법

### 1. 서버 (WSL)
```bash
conda activate unsloth_env
python -m uvicorn server.app:app --host 0.0.0.0 --port 8000
# 모델 로딩 ~10초. http://localhost:8000/docs 에서 직접 테스트 가능
```

### 2. Unity 클라이언트 (Windows)
`unity/` 프로젝트를 Unity 6로 열고 → 씬 Play → 명령 입력 → 전송.
서버가 `localhost:8000`에서 돌고 있어야 한다. (`unity/Assets/Scripts/` 가 통합 코드)

### 3. 테스트 (서버측)
```bash
conda run -n unsloth_env python -m pytest tests/ -q   # 154 tests
```

## 프로젝트 구조

```
server/        - FastAPI 추론 서버 (NL→intent→편성→전투)
src/
  intent/      - intent schema, 시뮬레이터(intent→편성), 평가
  datagen/     - 규칙 엔진 + 전투 시뮬레이션 + 데이터 생성
configs/rules/ - 게임 규칙 YAML (7유닛/7시너지/4지형, single source of truth)
unity/         - Unity 2D 클라이언트 (시각화 + HTTP)
experiments/   - 실험 아티팩트 (intent_001~009)
docs/          - 실험 보고서
```

## 상세 보고서

- [실험 보고서](docs/experiment_report.md) — 방법론과 결과
