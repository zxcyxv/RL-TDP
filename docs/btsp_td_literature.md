# BTSP × 선형 TD 학습: 보상 place field 형성 — 문헌조사

작성: 2026-12-07. 실험 전 문헌조사만 정리한다. 원문을 직접 읽은 것과 초록·요약만 본 것을 구분해 적었다 (각 항목 끝의 [원문] / [초록] 표시).

## 0. 요약

**질문.** CA3→CA1 시냅스가 BTSP로 바뀌고, plateau(지시 신호)를 TD 오차 δ가 결정하며, CA1 place field를 선형 critic V = Σᵢ vᵢφᵢ의 특징으로 쓰면 보상 위치 쪽으로 place field가 모이는가?

**결론.**

1. **이 조합을 그대로 한 연구는 찾지 못했다.** 재료는 모두 문헌에 있지만 흩어져 있다.
   - TD 오차로 place field 모양을 학습하는 모델: Kumar et al. 2025. 다만 역전파 기울기를 쓴다.
   - BTSP를 오차 기반 학습 규칙으로 일반화한 이론: Cone, Clopath & Costa 2025. 다만 감독/비감독 학습만 다루고 RL은 없다.
   - BTSP와 보상으로 과대표상을 만드는 모델: Cho & McClelland 2025. 다만 plateau를 δ가 아니라 **보상의 존재**가 일으킨다.
2. 셋 중 가장 가까운 Kumar et al. (ICML 2025)은 한계 절에서 "TD 오차를 actor·critic을 거쳐 역전파해 field 파라미터를 바꾼다. 기계론적 모델로 보려면 생물학적으로 그럴듯한 학습 규칙으로 바꿔야 한다"고 적었다. **제안한 아이디어가 바로 이 빈칸을 채운다.**
3. 형식적으로도 맞물린다 (4절). CA1 입력 가중치에 대한 TD 반기울기(semi-gradient) 갱신은 ΔWᵢⱼ ∝ δ·vᵢ·eⱼ 꼴이다. Cone et al.의 gBTSP에서 "손실을 줄이는 plateau"를 푸는 식(P ∝ 오차)의 오차 자리에 δ·vᵢ를 넣은 것과 같다. 시냅스 전 활동을 몇 초 동안 적분하는 BTSP 커널은 TD(λ)의 적격 흔적(eligibility trace) 역할을 한다.
4. 실험 데이터와 맞는 점:
   - 보상 위치 과대표상: Gauthier & Tank 2018, Grienberger & Magee 2022 등
   - 학습이 진행되면 plateau 빈도가 준다: Priestley et al. 2022, Grienberger & Magee 2022
   - 보상 세포가 보상 앞의 특징 쪽으로 이동한다: Yaghoubi et al. 2026
   - 보상 기대가 사라지면 과대표상도 사라진다: Krishnan et al. 2022
5. 부딪히는 점:
   - EC3 지시 신호는 학습 중 줄지 않는다. 그래서 "전역 오차"보다 "목표(target)" 신호에 가깝다 (Grienberger & Magee 2022; Wilmerding et al. 2026 리뷰).
   - 도파민이 BTSP를 직접 조절한다는 증거는 아직 없다.
   - 따라서 δ는 "국소적으로 계산되는 오차"(목표 − 되먹임 억제)로 구현된다고 가정해야 하고, 이 가정을 명시해야 한다.

## 1. BTSP: 실험적 사실

| 문헌 | 내용 |
|---|---|
| Bittner et al. 2015, *Nat Neurosci* | CA1에서 EC3·CA3 입력이 겹칠 때 생기는 수상돌기 plateau가 place field를 만든다 |
| Bittner et al. 2017, *Science* | plateau 한 번으로 place field가 생긴다(one-shot). 가소성 창은 수 초이고 비대칭이어서 plateau **이전** 입력이 더 강해진다. 그래서 field가 plateau 위치보다 뒤쪽(이전 위치)에 생긴다 |
| Milstein et al. 2021, *eLife* [원문] | 양방향 규칙이다. 기존 field 근처 입력은 강화되고, 멀리 떨어진 입력은 약화된다. 크기는 현재 가중치에 따라 달라진다. 수식은 아래 |
| Priestley et al. 2022, *Neuron* | 새 환경에서 field가 BTSP 서명(갑작스러운 형성, 뒤쪽 이동)을 보이며 생긴다. plateau 비율은 경험이 쌓일수록 준다 |
| Madar, Jiang, Dong & Sheffield 2025, *Nat Neurosci* | 친숙화 중 field의 뒤쪽 이동은 STDP보다 BTSP로 더 잘 설명된다 (preprint 제목: "BTSP, not STDP, …") [초록] |
| Li, Briguglio, Romani & Magee 2024, *Cell* | CA3에도 BTSP가 있다. 커널이 대칭이어서 끌개(attractor) 형성에 맞는다 [리뷰 경유] |
| Qian, Li & Magee 2025, *Nat Neurosci* | 보상 위치만 옮겼을 때, 단서를 따르는 세포와 보상을 따라 재배치되는 세포 모두에서 BTSP 서명이 보였다 [리뷰 경유] |
| Bhatia, Adel & Grienberger 2026, *Cell Rep* | 해마 지각(subiculum)은 CA1보다 plateau 빈도가 훨씬 높고, 상당 부분이 보상 위치 근처에 몰린다 [리뷰 경유] |

**Milstein et al. 2021의 규칙** (실험 데이터에 맞춘 모델, 식 8–15):

- 적격 흔적: τ_ET · dETᵢ/dt = −ETᵢ + λ_ET · Rᵢ(t). 여기서 Rᵢ는 시냅스 전 발화율이다.
- 지시 신호: τ_IS · dIS/dt = −IS + λ_IS · P(t). P는 plateau 동안 1이다. 지시 신호는 모든 시냅스에 똑같이 전달된다.
- 가중치: dWᵢ/dt = k₊ · q₊(ETᵢ·IS) · (W_max − Wᵢ) − k₋ · q₋(ETᵢ·IS) · Wᵢ. q±는 시그모이드 함수다.
- 맞춘 값 (평균): τ_ET ≈ 0.86 s, τ_IS ≈ 0.54 s, k₊ ≈ 2.3/s, k₋ ≈ 0.33/s.
- 강화 구간의 비대칭: plateau 이전 지속시간 / 이후 지속시간 ≈ 2.2.
- 시간상수를 50–100 ms로 줄이면 데이터를 설명하지 못했다. 몇 초 단위 흔적이 필수다.

## 2. 보상 위치 과대표상: 실험

| 문헌 | 내용 |
|---|---|
| Hollup et al. 2001, *J Neurosci* | 환형 수중 미로에서 목표 위치에 place field가 몰린다 |
| Dupret et al. 2010, *Nat Neurosci* | 목표 학습 뒤 CA1 field가 목표 쪽으로 재배치된다 (CA3에서는 보이지 않음) [Kumar 2025 인용 경유] |
| Gauthier & Tank 2018, *Neuron* | 보상 위치를 따라다니는 전용 보상 세포 집단이 있다 [제목·인용 경유] |
| Lee, Briguglio, Cohen, Romani & Lee 2020, *Cell* | field를 가질 성향이 세포마다 다르고, 가치(보상)에 따라 field 분포가 달라진다 [기억 기반, 미확인] |
| Sosa, Plitt & Giocomo 2025, *Nature* | 보상을 기준으로 활동이 정렬되는 세포(reward-relative)가 있다 [기억 기반, 미확인] |
| **Grienberger & Magee 2022, *Nature*** | 선형 트레드밀에서 보상 위치 과대표상이 BTSP로 생긴다. 보상 근처에서 EC3를 광유전학으로 억제하면 과대표상이 대부분 사라진다. EC3 신호는 학습 중 비교적 일정하고, plateau 빈도는 준다 → "지시(목표) 신호" 해석 [초록 + 리뷰 경유] |
| Kaufman, Geiller & Losonczy 2020, *Neuron* | 청반(LC) 입력을 조작하면 보상 위치 과대표상이 바뀐다 |
| Mamad et al. 2017, *PLoS Biol* | VTA 자극이 place field를 자극 위치 쪽으로 모은다 [기억 기반, 미확인] |
| **Krishnan, Heer, Cherian & Sheffield 2022, *Nat Commun*** | 보상 기대를 소거하면 과대표상이 사라지고 재배치가 늘며 신뢰도가 떨어진다. CA1에 들어오는 VTA 도파민 축삭은 보상에 가까워질수록 커지는(ramp) 신호를 보인다. VTA를 억제하면 같은 효과가 재현된다 [초록] |
| Krishnan & Sheffield 2023, bioRxiv | 보상 기대가 표상 표류(drift)를 줄인다 [Kumar 2025 인용 경유] |
| **Yaghoubi et al. 2026, *Nature*** | 몇 주에 걸쳐 같은 세포를 추적했다. 보상 부호화 세포의 비율과 집단 수준의 보상 부호화가 줄고, 보상 **앞**의 과제 특징 표상이 는다. 개별 보상 세포의 활동이 앞쪽으로 이동한다(예: 10회기 동안 약 1 s). **TD 모델(Kumar et al.)이 이를 재현한다** [초록] |
| Duvelle et al. 2019, *J Neurosci* | 반대 증거. 두 갈래 선택 과제에서 place cell이 목표의 가치에 둔감했다 [기억 기반, 미확인] |

정리하면 과대표상은 흔하지만 늘 생기지는 않는다. 과대표상에는 EC3 입력과 카테콜아민(도파민·노르에피네프린)이 관여한다. 장기적으로는 보상 자체에서 보상을 **예측하는** 특징 쪽으로 옮겨 간다. 마지막 패턴은 TD에서 δ가 보상 예측 단서 쪽으로 이동하는 것과 같은 모양이다.

## 3. 지시 신호는 목표(target)인가 오차(error)인가

제안의 성패가 이 문제에 걸려 있다.

- **Wilmerding, Gourianova & Grienberger 2026, *Curr Res Neurobiol* (리뷰)** [원문]
  - MEC3 출력은 학습 중 비교적 안정적이고, BTSP로 field가 생기는 빈도는 준다.
  - 따라서 MEC3 신호는 "학습되면 줄어드는 전역 오차 신호"보다 **목표 신호**에 가깝다.
  - BTSP 빈도는 국소 회로가 조절할 수 있다. 되먹임 억제(Rolotti et al. 2022, *Neuron*)와 OLM 사이신경세포(Campbell et al. 2026, bioRxiv: 학습 초기에 OLM을 활성화하면 BTSP가 억제되고, 후기에 침묵시키면 field 형성이 는다)가 그 예다.
  - 따라서 오차는 "목표(EC3) − 현재 출력(되먹임 억제)"처럼 **국소적으로** 계산될 수 있다.
  - 신경조절물질: 도파민·노르에피네프린이 새로움이나 현저한 특징 근처에서 plateau 확률을 높일 수 있다고 제안한다. 다만 "신경조절과 BTSP의 직접 연결은 아직 확립되지 않았다"고 명시한다.
  - 리뷰는 BTSP가 만든 field가 plateau 위치를 앞서 예측하는 표상이라는 점을 강조한다. 또 CA1의 비대칭 커널이 후속 표상(successor-like representation)을 만들기에 충분하다고 본다 (Galloni et al. 2024 인용).
- **Cone, Clopath & Costa 2025, bioRxiv** [원문]
  - gBTSP에서 손실을 가장 빨리 줄이는 plateau 함수를 풀면 P(t) ∝ ε(t) (과제 오차)가 된다 (4절 식 2).
  - 예측: 감독 학습에서는 plateau 확률이 과제 오차에 비례하고, 학습이 진행되면 준다.
  - 이것은 "목표 신호 + 국소 비교 = 오차" 해석과 양립한다.
- **Molina et al. 2026, *J Neurosci* ("Spatiotemporally distinct dopamine domains in the hippocampus")** [검색 요약만]
  - 해마 도파민에서 보상 예측 오차(RPE)의 증거가 제한적이었다고 한다.
  - Krishnan et al. 2022의 ramp 신호도 RPE보다 "보상 근접도/가치"에 가깝게 보인다. 다만 연속 이동 중에는 ramp도 TD 오차로 해석할 수 있다는 주장이 있다 (Kim et al. 2020, *Cell*, 선조체 도파민).

**함의.** δ로 plateau를 구동한다고 할 때 생물학적 구현은 두 가지로 나눠 써야 한다.

- (a) **국소 오차형**: EC3 목표 ≈ r + γV(s′) 같은 부트스트랩 목표, CA1 되먹임 ≈ V(s). 이것은 추측이다.
- (b) **신경조절형**: 도파민 같은 δ 유사 신호가 plateau 확률을 조절한다. 직접 증거는 아직 없다.

모델 수준에서는 둘을 구분하지 않아도 된다. 다만 논문을 쓴다면 이 문제를 미리 짚어야 한다.

## 4. 이론: BTSP 학습 규칙과 TD의 형식적 연결

### 4.1 gBTSP (Cone, Clopath & Costa 2025) [원문]

- 식 1: ΔWᵢⱼ = ∫₀ᵀ Pᵢ(t) [ ∫_{t−Δt}^{t+Δt} K(t′−t) xⱼ(t′) dt′ − λWᵢⱼ ] dt
  - K는 서로 다른 시간상수를 가진 두 지수함수다.
  - 시냅스 후 활동 yᵢ가 아니라 plateau Pᵢ만 쓴다. 그래서 헤브 규칙과 다르다.
- 비감독 버전: 전체 활동 Σᵢyᵢ가 문턱 θ보다 낮으면 무작위 세포에 plateau를 준다. 이것이 경쟁 학습이 되어 field가 공간을 고르게 덮는다. 잡음 때문에 표류가 생기지만 집단의 순서 구조는 유지된다.
- 감독 버전 (식 2): delta 규칙과 같게 놓고 P를 풀면 Pᵢ(t) = εᵢ(t) · Σⱼ xⱼ(t) / (∫K·xⱼ − λWᵢⱼ), 여기서 εᵢ = ŷᵢ − yᵢ다. 층이 여럿이면 εᵢ 자리에 역전파된 오차가 들어간다.
- 한계: 깊거나 순환(CA3형)인 망에서는 one-shot BTSP가 불안정하다. 손실 곡률이 가중치 곱 (∏W)ᵀ∏W에 비례해서 폭발하거나 소실된다. **얕은 피드포워드 망(CA3→CA1 한 층)에서는 작지만 0이 아닌 곡률을 만들기 쉬워 빠른 학습이 안정적이다.**
- RL, TD, 보상, 가치는 다루지 않는다 (본문 검색으로 확인).

### 4.2 TD 반기울기 ↔ BTSP 대응 (이 문서의 정리)

설정:

- CA3 입력 xⱼ(t)는 고정된 공간 조율 입력이다.
- CA1: φᵢ(t) = f(Σⱼ Wᵢⱼ xⱼ(t))
- critic: V(t) = Σᵢ vᵢ φᵢ(t)
- TD 오차: δₜ = rₜ + γVₜ₊₁ − Vₜ

TD(λ) 반기울기로 특징 가중치 W를 학습하면 다음과 같다.

  ΔWᵢⱼ = η · δₜ · vᵢ · eᵢⱼ(t),  eᵢⱼ(t) = γλ · eᵢⱼ(t−1) + f′ᵢ · xⱼ(t)

이 식을 gBTSP와 비교한다.

- 커널 K가 plateau 이전 쪽으로 치우쳐 있으면 ∫K(t′−t)xⱼ(t′)dt′는 xⱼ를 지수 필터한 값이 된다. 이것이 eⱼ(t)다. 즉 **BTSP의 몇 초짜리 적격 흔적(τ_ET ≈ 0.9 s, 비대칭 2.2:1)이 TD(λ)의 흔적 역할을 한다** (γλ ≈ exp(−Δt/τ_ET)).
- 그러면 Pᵢ(t) ∝ δₜ · vᵢ다. 오차 ε의 자리에 "그 세포의 critic 가중치를 곱한 TD 오차"가 들어간다. Cone et al.의 식 2를 RL로 옮긴 것이다.
- plateau는 음수가 될 수 없고 드물게 생긴다. 그래서 현실적인 형태는 다음과 같다.

  Pᵢ ~ Bernoulli( p₀ + κ · [δₜ vᵢ]₊ )

  음의 δ는 Milstein 규칙의 가중치 의존 약화, 또는 별도의 억제 경로로 처리해야 한다.

이 구성이 예측하는 동역학:

1. 처음에는 V ≈ 0이므로 보상 시점에서 δ = r이다. plateau가 보상 근처에 몰리고, 비대칭 커널 때문에 field는 보상보다 약간 앞쪽에 생긴다. **이것이 과대표상이다.**
2. 보상 근처의 vᵢ가 커지면 보상 시점의 δ는 0으로 줄어든다. 그래서 plateau 빈도가 준다. 이는 Priestley 2022와 Grienberger & Magee 2022의 관찰과 맞다.
3. 양의 δ는 보상을 예측하는 앞쪽 위치로 옮겨 간다. 그래서 새 plateau와 field도 점점 앞쪽(시작점 쪽)에 생긴다. 이는 Yaghoubi 2026의 뒤쪽 이동과 맞고, Kumar 2025의 "보상 밀도가 먼저 늘고 시작점 밀도가 나중에 는다"와도 맞다.
4. δ → 0으로 수렴하면 가소성이 멈춘다. 학습 초기에 보상 근처에 쌓인 field가 그대로 남는다.
5. 규범적 근거: 할인된 가치 V(x) ≈ γ^{d(x)}·r은 보상 근처에서 가장 가파르다. 선형 근사의 기저를 가치가 빨리 변하는 곳에 몰아 두는 것은 기저 적응(Menache et al. 2005)의 결과와 같다.

대비되는 예측 (실험에서 가를 수 있는 것):

- **plateau ∝ r** (Cho & McClelland형): 보상에서의 plateau가 학습 뒤에도 줄지 않는다. 앞쪽으로의 이동도 보상 체류 시간과 리플레이에만 의존한다.
- **plateau ∝ 낮은 활동** (Cone 비감독형): 보상과 무관하게 공간을 고르게 덮는다. 단, 보상 위치에 오래 머물면 그만큼 밀도가 생긴다.
- **plateau ∝ δ·v** (제안): 보상 근처 밀도가 먼저 늘고, 이후 앞쪽으로 퍼진다. plateau 빈도는 학습이 진행되면 줄고, 보상을 옮기면 다시 는다. 보상 기대를 소거하면(δ < 0) 과대표상이 약해진다 (Krishnan 2022와 대응).

## 5. RL/TD와 place cell 모델

| 문헌 | 표상 학습 | 무엇이 가소성을 구동하나 | 보상 과대표상 |
|---|---|---|---|
| Foster, Morris & Dayan 2000, *Hippocampus* | 고정 place cell (RBF 특징) | actor·critic 가중치만 TD로 학습 | 없음 (특징 고정) |
| Arleo & Gerstner 2000; Frémaux, Sprekeler & Gerstner 2013, *PLoS CB* | 고정 place cell | TD-LTP, 스파이킹 actor-critic | 없음 |
| Brzosko et al. 2017, *eLife* | STDP | 탐색 중 아세틸콜린, 보상 시 도파민이 차례로 작용 (도파민이 STDP를 사후에 강화로 바꿈: Brzosko et al. 2015) | 보상 기반 항법 [세부 미확인] |
| Menache, Mannor & Shimkin 2005, *Ann Oper Res* | RBF 중심·폭 적응 | 벨만 오차 기반 기울기 | ML 쪽 원형 |
| **Kumar, Bordelon, Zavatone-Veth & Pehlevan 2025, ICML** [원문] | 가우시안 field의 진폭·중심·폭 θ = {α, λ, σ} | **TD 오차 역전파** (actor + critic) | 있음. 늘어남(elongation), 질량중심의 뒤쪽 이동, 표류도 재현 |
| Yaghoubi et al. 2026, *Nature* | 위 Kumar 모델 사용 | TD | 보상 → 앞선 특징으로의 이동 재현 |
| Cho & McClelland 2025 (CCN), 2025/26 bioRxiv [CCN 원문] | 스파이킹 CA3–CA1 **BTSP** (Milstein형 ET·IS) | plateau = 확률적 탈분극 + **보상의 존재** | 있음. 리플레이가 먼 위치로 확장. 보상이 옮겨지면 적응 |
| Yang, Stöckl & Maass 2025, bioRxiv | BTSP와 정합적인 서열 학습 | 비지도 (보상 없음) | 후속 관계(successor relation) RL로 계획 |

**Kumar et al. 2025 세부 [원문]**

- 모델:
  - φᵢ(x) = αᵢ² · exp(−‖x − λᵢ‖² / 2σᵢ²)
  - critic: v(x) = Σᵢ wᵢᵛ φᵢ(x)
  - actor: softmax(Wᵖ φ)
- 갱신: ∇_{θ,Wᵖ,wᵛ} J = E[Σₜ (∇ log π + ∇v) · δₜ]. field 파라미터도 같은 δ로 갱신한다.
- 섭동 근사 (식 7): 중심 이동 λᵢ(t) − λᵢ(0)은 (wᵢᵛ)²에 비례한다.
  - 즉 가치가 높은 곳의 field가 빨리 움직인다.
  - 보상 근처 field는 보상 쪽으로, 나머지는 시작점 쪽으로 움직인다.
  - 그래서 보상 밀도가 먼저 오르고 시작점 밀도가 나중에 오른다.
- 비교 실험: 후속 표상(SR) 에이전트와 거리 표상(MR) 에이전트도 field의 늘어남과 뒤쪽 이동을 재현한다. 하지만 시간 경과가 다르다. 학습 전 과정을 추적하면 셋을 구분할 수 있다고 주장한다.
- field가 많을수록 약한 특징 학습 영역에 들어가 과대표상이 약해진다. 보상 크기에 비례하고, 보상 폭에 반비례한다.
- 한계 (원문 요지): "field 파라미터를 TD 오차의 역전파로 최적화했다. 기계론적 모델로 보려면 생물학적으로 그럴듯한 학습 규칙으로 확장해야 한다."
- 코드: github.com/Pehlevan-Group/placefield_reorg_agent

**TD 학습 동역학 이론**: Bordelon et al. (NeurIPS 2023, arXiv 2307.04841)은 선형 TD의 손실 동역학을 다룬다. Kumar 2025의 섭동 해석이 이 틀을 쓴다. 특징 학습과 부트스트랩을 함께 쓰면 발산할 수 있다는 점(deadly triad 계열 문제)은 실험에서 점검해야 한다.

## 6. 예측 지도(SR) 계열: 보상과 무관한 대안 설명

- Mehta, Quirk & Wilson 2000, *Neuron*: 경험이 쌓이면 field가 진행 방향 반대로 비대칭해지고 뒤로 이동한다.
- Stachenfeld, Botvinick & Gershman 2017, *Nat Neurosci*: place field를 후속 표상(SR)으로 해석한다. SR은 TD로 학습된다. 보상과 무관하게 field의 뒤쪽 비대칭을 설명한다.
- 생물학적 SR 학습: George et al. 2023, *eLife* (STDP + 세타 위상 전진); Fang, Aronov, Abbott & Mackevicius 2023, *eLife*; Bono et al. 2023, *eLife* (스파이킹 망, 행동 + 리플레이).
- BTSP 기반 SR: Cho & McClelland 2025 (위), Wilmerding 2026 리뷰가 인용한 Galloni et al. 2024.

**함의.** 뒤쪽 이동과 늘어남은 보상이 없어도 SR이나 비대칭 커널만으로 생긴다. 그러므로 TD 결합의 고유한 증거는 다음과 같은 **보상 의존적** 현상에서 찾아야 한다.

- 보상 근처 밀도
- 보상을 옮겼을 때의 재배치
- 보상을 소거했을 때의 붕괴
- 보상 세포가 예측 단서로 옮겨 가는 현상

## 7. 위험 요소와 열린 문제

1. **생물학적 δ의 출처**: EC3는 목표형 신호이고, 해마 도파민의 RPE 증거는 약하다 (3절). 이 모델은 "국소 오차형 δ"라는 가정을 명시해야 한다.
2. **부호 문제**: plateau는 양수만 가능하다. 음의 δ(보상 생략)는 별도 기제가 필요하다. 후보는 Milstein 규칙의 가중치 의존 약화, 억제 회로, plateau 확률을 기저 이하로 낮추는 것이다.
3. **vᵢ의 국소성**: Pᵢ ∝ δ·vᵢ에서 vᵢ는 CA1 → 선조체/critic의 하류 가중치다. CA1 세포가 이 값을 알아야 한다는 가중치 수송 문제가 생긴다. 대안:
   - vᵢ ≥ 0이라 가정하고 Pᵢ ∝ [δ]₊ · (세포 활동 또는 상수)로 바꾼다. 피드백 정렬(feedback alignment)과 비슷하다.
   - Kumar 2025 한계 절이 언급한 대안 규칙들 (Murray 2019, Lillicrap 2016 등)을 쓴다.
4. **one-shot 크기와 안정성**: BTSP는 한 번에 크게 바뀐다. TD 목표는 계속 움직이는데(부트스트랩), 큰 고정 크기 단계는 과도하게 넘어설 수 있다. Cone 2025의 곡률 분석에 따르면 한 층 피드포워드 구조에서는 안정 조건을 만들기 쉽다.
5. **반대 증거**: Duvelle 2019처럼 과대표상이 없는 과제도 있다. 과제 구조(보상이 예측 가능한지, 1D인지 2D인지)에 따라 다르다는 설명이 필요하다.
6. **자료 확인 수준**: Grienberger & Magee 2022, Krishnan 2022, Yaghoubi 2026은 초록과 리뷰 경유로만 확인했다. 정량 비교에 쓸 수치는 원문에서 다시 확인해야 한다. bioRxiv 원문은 이 환경에서 접근이 막혀 Cho & McClelland 2025/26 전문과 Yang et al. 2025 전문은 읽지 못했다.

## 8. 다음 단계: 실험 설계 초안 (아직 실행하지 않음)

- **환경**: 1D 선형 트랙/트레드밀 (Bittner/Grienberger 실험과 같은 형식). 고정 보상 위치. 바퀴마다 일정 속도로 시작한다.
- **망**:
  - CA3: 고정 가우시안 입력 수백 개
  - CA1: N개 세포
  - CA3→CA1: Milstein 2021 규칙 (ET·IS, 가중치 의존 양방향)
  - critic: CA1 위의 선형 TD(λ)
- **plateau 규칙 비교 조건**:
  - (A) 제안: p₀ + κ[δ·vᵢ]₊
  - (A′) vᵢ 없이 p₀ + κ[δ]₊
  - (B) 보상형: p₀ + κ·r (Cho & McClelland형)
  - (C) 비감독형: Σy < θ (Cone형)
  - (D) 무작위 plateau
  - (E) Kumar형 기울기 학습 (기준선)
- **측정**: 바퀴별로 다음을 기록한다.
  - 보상 ±구간 field 밀도 / 균등 밀도
  - field 질량중심 이동과 폭
  - plateau 빈도
  - 가치 오차
  - 보상 세포 비율의 시간 경과 (Yaghoubi형)
- **조작 실험**: 보상 이동 (재배치 속도), 보상 소거 (Krishnan형 붕괴), 보상 크기와 폭 변경 (Kumar의 비례 관계 확인).

## 참고문헌

원문을 직접 읽은 것:

- Cone I, Clopath C, Costa RP (2025). Credit assignment via behavioral timescale synaptic plasticity: theoretical frameworks. bioRxiv 10.1101/2025.06.12.659336
- Kumar MG, Bordelon B, Zavatone-Veth JA, Pehlevan C (2025). A model of place field reorganization during reward maximization. ICML (PMLR 267:31892–31929)
- Milstein AD, Li Y, Bittner KC, Grienberger C, Soltesz I, Magee JC, Romani S (2021). Bidirectional synaptic plasticity rapidly modifies hippocampal representations. eLife 10:e73046
- Wilmerding LK, Gourianova F, Grienberger C (2026). Instructive signals drive learning through behavioral timescale synaptic plasticity in the hippocampus and beyond. Curr Res Neurobiol. 10.1016/j.crneur.2026.100167
- Cho S, McClelland JL (2025). Behavioral timescale synaptic plasticity, replay, and emergent behavioral choice. CCN 2025 초록

초록·리뷰 경유로 확인한 것:

- Bittner KC et al. (2015) Nat Neurosci; Bittner KC, Milstein AD, Grienberger C, Romani S, Magee JC (2017) Science 357:1033
- Grienberger C, Magee JC (2022). Entorhinal cortex directs learning-related changes in CA1 representations. Nature 611. 10.1038/s41586-022-05378-6
- Krishnan S, Heer C, Cherian C, Sheffield MEJ (2022). Reward expectation extinction restructures and degrades CA1 spatial maps through loss of a dopaminergic reward proximity signal. Nat Commun 13:6662
- Yaghoubi M, Kumar MG, … Pehlevan C, Williams S, Brandon MP (2026). Predictive coding of reward in the hippocampus. Nature 651:414–420. 10.1038/s41586-025-09958-0
- Madar AD, Jiang A, Dong C, Sheffield MEJ (2025). Synaptic plasticity rules driving representational shifting in the hippocampus. Nat Neurosci
- Cho S, McClelland JL (2025/26). Capturing rapid learning in an extended successor representation theory of the cognitive map. bioRxiv 10.64898/2025.12.25.696522
- Yang Y, Stöckl C, Maass W (2025). A surprising link between cognitive maps, successor-relation based reinforcement learning, and BTSP. bioRxiv 10.1101/2025.04.22.650046
- Priestley JB, Bowler JC, Rolotti SV, Fusi S, Losonczy A (2022). Signatures of rapid plasticity in hippocampal CA1 representations during novel experiences. Neuron
- Qian FK, Li Y, Magee JC (2025). Mechanisms of experience-dependent place-cell referencing in hippocampal area CA1. Nat Neurosci
- Li Y, Briguglio JJ, Romani S, Magee JC (2024). Mechanisms of memory-supporting neuronal dynamics in hippocampal area CA3. Cell 187:6804
- Campbell EP, Martin L, Magee JC, Grienberger C (2026). Learning-dependent feedback by OLM interneurons shapes CA1 representations. bioRxiv 10.64898/2025.12.21.695825
- Bhatia A, Adel M, Grienberger C (2026). Subicular plateaus signal reward locations during goal-directed behavior. Cell Rep. 10.1016/j.celrep.2026.117794
- Kaufman AM, Geiller T, Losonczy A (2020). A role for the locus coeruleus in hippocampal CA1 place cell reorganization during spatial reward learning. Neuron 105:1018
- Brzosko Z, Schultz W, Paulsen O (2015) eLife 4:e09685; Brzosko Z, Zannone S, Schultz W, Clopath C, Paulsen O (2017) eLife 6:e27756
- Wu Y, Maass W (2025). A simple model for BTSP provides content addressable memory with binary synapses and one-shot learning. Nat Commun. 10.1038/s41467-024-55563-6
- Galloni AR et al. (2024). Neuromorphic one-shot learning utilizing a phase-transition material. PNAS. 10.1073/pnas.2318362121
- Cone I, Shouval HZ (2021). Behavioral time scale plasticity of place fields: mathematical analysis. Front Comput Neurosci 15:640235
- Menache I, Mannor S, Shimkin N (2005). Basis function adaptation in temporal difference reinforcement learning. Ann Oper Res 134:215
- Bordelon B et al. (2023). Loss dynamics of temporal difference reinforcement learning. arXiv 2307.04841

고전 및 배경 (Europe PMC 또는 리뷰 참고문헌 목록으로 서지 확인):

- Foster DJ, Morris RG, Dayan P (2000). A model of hippocampally dependent navigation, using the temporal difference learning rule. Hippocampus 10:1
- Frémaux N, Sprekeler H, Gerstner W (2013). Reinforcement learning using a continuous time actor-critic framework with spiking neurons. PLoS Comput Biol 9:e1003024
- Gerstner W, Lehmann M, Liakoni V, Corneil D, Brea J (2018). Eligibility traces and plasticity on behavioral time scales: experimental support of neoHebbian three-factor learning rules. Front Neural Circuits 12:53
- Cone I, Clopath C, Shouval HZ (2024). Learning to express reward prediction error-like dopaminergic activity requires plastic representations of time. Nat Commun. 10.1038/s41467-024-50205-3
- Stachenfeld KL, Botvinick MM, Gershman SJ (2017). The hippocampus as a predictive map. Nat Neurosci 20:1643
- Mehta MR, Quirk MC, Wilson MA (2000). Experience-dependent asymmetric shape of hippocampal receptive fields. Neuron. 10.1016/s0896-6273(00)81072-7
- George TM, de Cothi W, Stachenfeld KL, Barry C (2023). Rapid learning of predictive maps with STDP and theta phase precession. eLife 12:e80663
- Fang C, Aronov D, Abbott LF, Mackevicius EL (2023). Neural learning rules for generating flexible predictions and computing the successor representation. eLife 12:e80680
- Bono J, Zannone S, Pedrosa V, Clopath C (2023). Learning predictive cognitive maps with spiking neurons during behavior and replays. eLife 12:e80671
- Hollup SA, Molden S, Donnett JG, Moser MB, Moser EI (2001). Accumulation of hippocampal place fields at the goal location in an annular watermaze task. J Neurosci 21:1635
- Rolotti SV et al. (2022). Local feedback inhibition tightly controls rapid formation of hippocampal place fields. Neuron. 10.1016/j.neuron.2021.12.003
- Kim HR, Malik AN, Mikhael JG, … Uchida N (2020). A unified framework for dopamine signals across timescales. Cell. 10.1016/j.cell.2020.11.013
- Molina G, Mehra M, Islam MT, … (2026). Spatiotemporally distinct dopamine domains in the hippocampus. J Neurosci. 10.1523/jneurosci.1395-25.2026 (본문 미확인, 검색 요약만)

배경 (서지 정보를 확인하지 못함. 인용 전에 다시 확인할 것):

- Dupret D et al. (2010) Nat Neurosci; Gauthier JL, Tank DW (2018) Neuron 99:179; Lee JS, Briguglio JJ, Cohen JD, Romani S, Lee AK (2020) Cell; Sosa M, Plitt MH, Giocomo LM (2025) Nature; Mamad O et al. (2017) PLoS Biol; Duvelle É et al. (2019) J Neurosci; Krishnan S, Sheffield MEJ (2023) bioRxiv
