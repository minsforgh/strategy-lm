# Strategy-LM

자연어 명령을 파인튜닝한 소형 LLM이 게임이 사용할 수 있는 구조화된 형태로
변환하는 프로젝트. Unity까지 연결해 "명령 → 편성 → 전투"가 실제로 동작한다.

<!-- 데모 GIF 여기에 (docs/images/demo.gif 로 저장) — 60~90초, 같은 전장에서 명령만 바꿔 편성·전투가 달라지는 장면 -->
![데모](docs/images/demo.gif)

## 개요

"골렘 넣고 안정적으로" 같은 명령이 들어오면 다음 순서로 처리된다.

```mermaid
flowchart LR
    IN["자연어 명령<br/>골렘 넣고 안정적으로"]
    LLM["LLM<br/>intent 추출"]
    SIM["시뮬레이터<br/>편성 결정"]
    BAT["전투 엔진<br/>라운드별 기록"]
    VIZ["Unity 2D<br/>시각화·재생"]
    IN --> LLM --> SIM --> BAT --> VIZ
```

LLM의 출력은 편성이 아니라 **intent**다. 위 명령은
`{ favor_units: ["golem"], preserve_units: 0.8 }` 형태의 JSON이 된다.
편성은 시뮬레이터가 정하고, 전투는 기존 전투 엔진이 처리한다.

### 역할 분리 이유

초기에는 LLM이 편성을 직접 출력하게 했으나 두 가지 문제가 있었다.
소형 모델은 "이 적에게 무엇이 유리한가" 같은 판단이 불안정했고, 학습
데이터가 시뮬레이터를 모방하는 형태가 되어 평가가 순환 논리에 빠졌다.
그래서 LLM은 자연어 해석만 맡고, 편성 최적화는 결정론적 시뮬레이터가 한다.

키워드 매칭으로도 "골렘" 같은 단어는 잡히지만 "단단하게 버티자",
"기선제압" 같은 표현은 잡히지 않는다. 이 차이가 LLM을 쓰는 근거이며,
키워드 베이스라인 16% 대비 LLM 70%로 나타난다.

## 통합 구조

서버(Python)가 LLM·시뮬레이터·전투를 담당하고 Unity는 시각화만 한다.
둘은 HTTP로 통신하므로 언어가 달라도(C# ↔ Python) 연동된다.

```mermaid
flowchart LR
    subgraph win["Windows"]
        UC["Unity 클라이언트<br/>2D 시각화"]
    end
    subgraph wsl["WSL"]
        PS["Python 서버<br/>LLM · 시뮬 · 전투"]
    end
    UC <-->|"HTTP / localhost"| PS
```

게임 로직을 C#으로 재구현하지 않고, 이미 테스트된 Python 자산을 재사용한다.

## 편성 선택 방식

시뮬레이터는 가능한 편성을 모두 생성해 점수가 가장 높은 편성을 고른다.

```
점수 = 전투 효율 + intent 만족도 − 단일 유닛 쏠림 페널티
```

명령이 편성에 반영되도록 추가한 규칙은 다음과 같다.

- **favor 하드 플로어** — "골렘 넣고"는 포함 요청이므로 favored 유닛을
  반드시 1기 이상 포함한다. 예산이 부족하면 점수 가중으로만 우대한다.
- **단일 유닛 쏠림 페널티** — 별도 제약이 없으면 효율이 가장 높은 유닛(예:
  아처)만 다수 선택된다. 한 유닛의 비중이 일정선을 넘으면 페널티를 주어
  편성이 섞이게 한다.
- **전열 우선 타겟팅** — 근접·탱커가 살아 있는 동안 후열(원거리·마법)은
  보호된다. 탱커가 앞에서 버티고 후열이 딜하는 구조가 되며, 전투가 1라운드에
  끝나지 않고 여러 라운드 이어진다.

모두 시드로 통제되어 재현 가능하며 테스트 154개로 검증한다. 모델 정확도와
무관하게 시연의 설득력을 위해 추가한 부분이다.

## 결과

intent 추출 정확도 (동일 held-out 50개 기준).

| 지표 | 값 |
|---|---|
| 전체 정확도 | **70.0%** |
| Held-out (처음 보는 문장) | 67% |
| 여러 필드 동시(composite) | 75% |
| JSON 파싱 성공 | 100% |
| 키워드 매칭 베이스라인 | 16% |

모델 규모별로 정확도를 끌어올린 요인.

| 모델 | 정확도 |
|---|---|
| 270M | 27% |
| Gemma 1B | 43% |
| Qwen 3B | 53% |
| 3B + MLP LoRA | 60% |
| 3B + MLP + 데이터 보강 | 67% |

규모보다 MLP까지 LoRA를 적용한 것과 여러 필드가 섞인 데이터를 늘린 것의
기여가 컸다. 상세 내용은 [실험 보고서](docs/experiment_report.md) 참고.

## 데모

명령 입력 시 편성이 도형 토큰으로 표시되고 전투가 라운드별로 재생된다
(유닛별 HP바, 전열이 먼저 무너지는 과정). 전장 프리셋(적 조합·자원·지형)
9종을 선택해 적·지형에 따라 편성이 달라지는 것도 확인할 수 있다.

핵심은 같은 전장에서 명령만 바꾸면 편성과 전투가 달라진다는 점이다.

<!-- 스크린샷 자리: docs/images/cmd_aggressive.png, cmd_defensive.png -->
| 명령 | 추출된 intent | 편성 | 전투 |
|---|---|---|---|
| 공격적으로 빠르게 끝내자 | aggression↑ burst↑ | 화력형 | 짧게 종료 |
| 골렘 넣고 안정적으로 | favor golem, preserve↑ | 골렘 탱커형 | 전열이 버티는 장기전 |

유닛은 기본 도형+색으로 표시한다 (warrior 사각, cavalry 캡슐, golem 육각 …).
관련 코드는 [unity/Assets/Scripts/](unity/Assets/Scripts/)에 있다.

## 한계

- 70%는 실서비스 신뢰도에 못 미친다. 명령 셋 중 하나는 다르게 해석될 수 있다.
- 게임이라기보다 테크 데모다. 7유닛 자동전투 + 도형 시각화로, 게임성보다
  통합과 설계 판단을 보여주는 데 초점이 있다.
- "A와 B 위주"처럼 둘을 함께 강조하면 효율이 높은 쪽으로 쏠린다. 학습 데이터에
  해당 경우가 적어(10%) 생기는 한계로, 데이터 증강으로 개선 가능하나 보류했다.
- 단일 턴 결정만 다루었고 멀티턴·불완전 정보 상황은 검증하지 않았다.

## 기술 스택

- 모델: Qwen2.5-3B-Instruct, QLoRA 4-bit (r32, MLP 포함), Unsloth + TRL
- 서버: FastAPI + uvicorn
- 클라이언트: Unity 6 (URP), UnityWebRequest, Newtonsoft.Json, TextMeshPro
- 데이터/평가: 규칙 엔진 자동 생성(시드 고정), held-out 50개 별도 보관, baseline 4종 비교
- 하드웨어: RTX 4090 / WSL2

## 실행

서버 (WSL):
```bash
conda activate unsloth_env
python -m uvicorn server.app:app --host 0.0.0.0 --port 8000
# 모델 로딩 ~10초. http://localhost:8000/docs 에서 직접 테스트 가능
```

Unity (Windows): `unity/` 프로젝트를 Unity 6로 열고 씬 Play 후 명령 입력.
서버가 `localhost:8000`에서 실행 중이어야 한다.

테스트:
```bash
conda run -n unsloth_env python -m pytest tests/ -q
```

## 폴더 구조

```
server/        FastAPI 추론 서버
src/intent/    intent 정의, 시뮬레이터, 평가
src/datagen/   규칙 엔진 + 전투 시뮬 + 데이터 생성
configs/rules/ 게임 규칙 YAML (7유닛 / 7시너지 / 4지형)
unity/         Unity 2D 클라이언트
experiments/   실험 기록 (intent_001~009)
docs/          실험 보고서
```
