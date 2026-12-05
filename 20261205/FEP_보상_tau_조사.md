# FEP로 본 보상 정의와 τ 조절: 문헌 조사 (2026-12-05)

사용자 질문
1. 보상을 자유에너지원리(FEP)의 F 함수로 정의할 수 있는가?
2. 그렇다면 τ를 어떤 방식으로 조절할 때 그것이 정보이득으로 이어질 수 있는가? (행동 샘플링이 정보이득과 비슷하다는 직관)

표기
- E(a|s): Drex Max의 행동 분포
- Q(s,a): 빠른 시냅스 Q
- 정책 π ∝ E·exp(Q/τ)
- δ: TD 오차
- IG: 정보이득(nats)
- A*: 최적 행동

"(내 유도)"라고 표시한 것은 문헌에 그대로 있지 않고 여기서 유도한 것이다. 이 문서에는 성능 판단이 없다.

## 1. 답 요약

### Q1. 보상 = F?
- 문자 그대로 "보상 = −F(지금 관측)"으로 두면 정보이득에 벌점을 주게 된다 (2.3).
- 능동추론(active inference)에서 보상에 대응하는 것은 로그 선호 ln C(o) = β·R(o) − c(β)이다 (Da Costa 등 2023). 행동 선택에 쓰는 것은 F가 아니라 기대자유에너지(expected free energy) G이다 (2.4).
- 지금 정책 π ∝ E·exp(Q/τ)는 이미 "행동에 대한 F 최소화"의 해이다. soft V는 −τ·(최소 F)이다 (2.2).
- 다만 지금 정책은 정보이득 항이 없는 형태이고, Millidge 등(2021)의 분류로는 evidence objective에 해당한다.
- FEP(능동추론)에 맞는 형태는 **π ∝ E·exp(Q/τ + IG)**이다. IG를 계산하려면 Q 파라미터의 사후분포가 필요한데, 지금 코드에는 없다 (5절).

### Q2. τ 조절 → 정보이득?
- 샘플링 자체가 세계에 대한 정보를 만들지는 않는다. 기대 정보는 Σ_a π(a)·IG(a)이고, π에 대해 선형이다 (3.1).
- 샘플링이 키우는 것은 I(O;A), 즉 결과가 어느 행동에서 나왔는지에 대한 정보이다 (3.1).
- τ가 정보와 정확히 이어지는 경우는 셋이다.
  - (a) IG 항이 있으면 τ는 "정보 1 nat의 값(보상 단위)"이 된다 (3.4).
  - (b) π를 최적 행동의 사후분포로 보면 E[KL(π‖E)] = I(A*; 데이터)이다 (3.3).
  - (c) K-learning이나 Thompson sampling처럼 τ나 샘플링 폭을 불확실성에 묶는 경우 (3.5).
- 능동추론의 정밀도(γ = 1/τ) 갱신은 정보가 아니라 "Q를 얼마나 믿고 E로 얼마나 물러날지"를 조절한다 (3.6).

## 2. 보상과 F

### 2.1 F
관측 o, 숨은 원인 s, 생성모형 p(o,s), 믿음 q(s)에 대해:

    F[q] = E_q[ln q(s) − ln p(o,s)]
         = KL[q(s) ‖ p(s)] − E_q[ln p(o|s)]        (복잡도 − 정확도)
         = KL[q(s) ‖ p(s|o)] − ln p(o)  ≥  −ln p(o) (놀람(surprise)의 상한)

### 2.2 지금 정책은 이미 "행동에 대한 F 최소화"다
생성모형은 다음과 같다 (Levine 2018의 control as inference).
- 사전: p(a|s) = E(a|s)
- 우도: p(O=1|s,a) ∝ exp(Q(s,a)/τ). O는 "최적" 사건이다.

이 모형의 F는:

    F_τ(π) = KL(π ‖ E) − Σ_a π(a)·Q(a)/τ
           = KL(π ‖ π*) − ln Z,     π* = E·exp(Q/τ)/Z,   Z = Σ_a E(a)·exp(Q(a)/τ)

- 최소화 해 π*가 지금 정책이다. 최솟값은 min F_τ = −ln Z이다.
- V_MODE=soft의 V는 τ·ln Z = −τ·min F_τ이다. 따라서 TD 목표 r + γ·V(s')는 r − γτ·F*_τ(s')이다. 즉 "보상 − 할인된 다음 상태 자유에너지"이다.
- 보상은 r/τ = ln p(O=1|s,a) 자리, 즉 최적성의 로그우도이다. 복잡도 항은 KL(π‖E)이다.
- Millidge 등(2021, arXiv:2103.06859)은 이것을 evidence objective로 분류한다. 저자들에 따르면 이 틀에서 탐색은 행동 엔트로피 항에서만 나오고, "purely random exploration"이다.

### 2.3 문자 그대로 "보상 = −F(관측)"의 문제
- 복잡도 KL[q(s|o)‖p(s)]는 관측 o가 믿음을 바꾼 양, 즉 실현된 정보이득(Bayesian surprise)이다. 관측에 대해 평균하면 E_o[복잡도] = I(s;o)가 된다.
- 그래서 E[−F]를 최대화하면 정확도는 최대화되고 정보이득은 최소화된다.
  - Millidge 등(2021)은 evidence 목적함수가 "effectively mandates minimizing the information gain"이라고 썼다.
  - Millidge, Tschantz, Buckley(2021)는 F를 미래로 자연스럽게 확장한 함수가 탐색을 억제함을 보였다. 그래서 정보 추구 항을 가진 대안(FEEF)을 제안했다.
- 게임 예 (dark room 문제): 학습된 세계모형만으로 F를 계산한다고 하자. 그러면 메뉴·게임오버 화면이나 가만히 있는 화면이 예측이 가장 쉬워서 −F가 가장 크다. 이를 막으려면 선호 사전(점수)이 생성모형에 들어가야 하고, 그러면 보상의 핵심은 다시 로그 선호가 된다.
- 참고: SMiRL(Berseth 등 2021)은 r = ln p_θ(s), 즉 놀람 최소화를 보상으로 쓴다. 불안정한 환경에서 안정 상태를 유지하는 행동이 나온다.

### 2.4 능동추론이 실제로 쓰는 형태

**선호**
- C_β(o) ∝ exp(β·R(o))이다. 즉 −ln C_β = −β·R − c(β)이다 (Da Costa 등 2023).
- β → ∞에서 표준 능동추론은 계획 길이 1에서 Bellman 최적이다. sophisticated inference(Friston 등 2021)는 임의 유한 길이에서 Bellman 최적이다.
- 우리 식에서 1/τ가 β 자리이다. 보상 크기와 τ는 한 손잡이다. (r, τ)를 (k·r, k·τ)로 바꾸면 π는 같고 V만 k배가 된다. 적응 τ(∝ std Q)에서는 보상 크기가 아예 상쇄된다.

**행동 선택**

    G(π) = −E_q(o|π)[ln C(o)]                     실용 가치 (pragmatic)
           − E_q(o|π)[KL[q(s|o,π) ‖ q(s|π)]]        상태 정보이득 ("salience")
           − E[KL[q(θ|o,π) ‖ q(θ)]]                  파라미터 정보이득 ("novelty")

- 근거: Friston 등 2015, 2017b; Schwartenbeck 등 2019.
- 정책의 사전은 σ(ln E − γG), 사후는 σ(ln E − γG − F)이다 (Friston 등 2017a; Hesp 등 2021). 여기서 E는 습관(habit) 사전이고, 우리 Drex E의 자리이다.

**같은 구조의 다른 표현들**
- divergence objective로 쓰면 KL[p(o|a) ‖ C(o)] = (선호 발산) − (정보이득)이다 (Millidge 등 2021, 식 5).
- 파라미터 정보이득은 VIME(Houthooft 등 2016)의 내재 보상 KL[p(θ|ξ_{t+1}) ‖ p(θ|ξ_t)]와 같은 양이다.
- G를 부트스트랩(TD)으로 배우는 deep active inference가 있다.
  - Millidge(2019)는 상태-행동별 EFE를 부트스트랩으로 추정한다.
  - Fountas 등(2020)은 습관 네트워크, G 위의 MCTS, MC dropout으로 추정한 파라미터 정보이득을 쓴다.

**주의할 결과**: Champion 등(2023)의 EFE 에이전트는 학습된 인코더·전이 모형으로 epistemic 항을 계산했는데, 한 행동("down")으로 붕괴했다. dSprites는 보상 최대화 에이전트만 풀었다.

## 3. 샘플링, τ, 정보이득

### 3.1 정확한 분해
연쇄법칙 자체는 표준이고, 이 정리는 내 유도이다. 한 상태에서 a ~ π로 행동을 뽑고 결과 o를 본다. θ는 모르는 것(Q 파라미터, 게임 규칙)이다.

    H[p(o|π)] = Σ_a π(a)·IG(a)  +  Σ_a π(a)·H[p(o|a,θ)]  +  I(O;A)
                세계 정보            환경 잡음 (aleatoric)     행동-결과 정보
                (π에 선형)

    IG(a) = I(O;θ | A=a) = E_o[KL(q(θ|o,a) ‖ q(θ))]
    유도: H(O) = H(O|A) + I(O;A),  H(O|A=a) = H(O|A=a,θ) + I(O;θ|A=a)

- **무작위성 자체는 세계 정보를 더하지 않는다.** 자기 행동을 아는 에이전트가 세계에 대해 얻는 정보는 I((A,O);θ) = I(A;θ) + I(O;θ|A) = 0 + Σ_a π(a)·IG(a)이다. π에 선형이므로 한 스텝만 보면 IG가 가장 큰 행동 하나를 고르는 것이 최대이다.
- **무작위성이 키우는 것은 I(O;A)이다.** 행동마다 결과가 다르고 π가 넓을수록 커진다 (empowerment 계열의 양). 행동 샘플링이 정보이득과 비슷해 보이는 것은 이 항 때문이다.
- **divergence objective는 세 항을 모두 키운다.** KL[p(o|π)‖C]를 최소화하면 H[p(o|π)]를 최대화하게 되어 정보 추구, 잡음 추구(noisy TV), 확률 매칭(probability matching)이 모두 나온다. Millidge 등(2021)은 확률 매칭이 divergence objective에서 나온다고 썼다.
- **행동 엔트로피 ≠ 정보이득.** Hafner 등(2020)은 MaxEnt RL의 행동 엔트로피와 정보이득을 다른 항으로 본다. factorized target은 입력과 행동의 의존성을 담지 않아 상호정보량을 최대화하지 않는다는 것이다.
- **무작위화가 정보 쪽에서 의미를 갖는 것은 후회(regret)와 정보를 교환할 때이다.**
  - IDS(Russo & Van Roy 2018)는 (기대 후회)²/(정보이득)을 최소화하는 분포를 고른다. 해는 많아야 두 행동을 섞는다.
  - Thompson sampling은 확률 매칭으로 정보비 Γ ≤ |A|/2를 얻는다 (Russo & Van Roy 2016).

### 3.2 전역 τ 하나인 Boltzmann 샘플링의 한계 (문헌)
- π ∝ E·exp(Q/τ)에서 행동 확률은 E(a)와 Q(a)로만 정해진다. 예: 100번 해 본 클릭과 처음 보는 클릭이 Q 추정치가 같으면 같은 확률을 받는다.
- Cesa-Bianchi 등(2017)은 어떤 단조 τ 스케줄을 쓰는 Boltzmann도 준최적임을 보였다. 원인은 보상 추정치의 불확실성을 보지 않는 데 있다. 행동별 학습률을 쓰는 변형(Boltzmann-Gumbel)은 K·log²T/Δ regret을 얻는다.
- O'Donoghue 등(2020)에 따르면 soft Q-learning(RL as inference)은 epistemic 불확실성을 반영하지 않는다.
  - 방해 행동이 많으면 모르는 행동이 지수적으로 드물게 뽑힌다.
  - τ를 조절해서는 이 문제가 해결되지 않는다.
  - 255개 행동 가운데 맞는 조준 클릭이 소수인 우리 상황과 같은 구조이다.
- Osband 등(2019)에 따르면 매 스텝 무작위화(dithering)는 깊은 탐색 문제에서 지수 시간이 걸린다. 사후에서 Q 함수를 뽑아 한동안 그것으로 행동하는 방식(randomized value functions)은 다항 시간이다.

### 3.3 τ와 정보량의 정확한 관계 (베이지안 해석)
- π(a) = P(A*=a | D), E(a) = P(A*=a)로 보자. 그러면 E_D[KL(π‖E)] = I(A*; D)이다. 사후-사전 KL의 기댓값이 상호정보량이라는 표준 항등식이다.
- 따라서 τ가 정하는 KL(π‖E)는 "Drex 대비 최적 행동에 대해 얻었다고 주장하는 정보량(nats)"이다.
- 맞는 τ는 실제로 모은 정보만큼만 E에서 벗어나게 하는 τ이다. τ가 너무 작으면 정보보다 많이 벗어나고(과신), 너무 크면 모은 정보를 버린다.
- π = E·exp(Q/τ)/Z는 우도가 exp(Q/τ)인 베이즈 갱신 꼴이다. 보정(calibration)되려면 우도의 날카로움 1/τ가 Q(s,a) 뒤의 증거량에 따라 커져야 한다. 증거량은 행동과 상태마다 다르므로 전역 τ 하나로는 맞출 수 없다.
- Thompson sampling의 bound √(Γ·H(A*)·T)에서 H(A*)는 최적 행동 사전분포의 엔트로피이다. Russo & Van Roy: "H(A*) can be much smaller than log|A| when the prior distribution is informative". 보정된 E가 있으면 bound가 직접 줄어든다.

### 3.4 IG 항이 있을 때 τ의 의미

    π ∝ E·exp(Q/τ + IG) = E·exp((Q + τ·IG)/τ)

- τ는 정보 1 nat의 값(보상 단위)이다.
  - τ↑: 정보에 더 많은 보상을 지불하고, 정책이 E 쪽으로 간다.
  - τ↓: 점수 쪽으로 간다.
- IG는 배울수록 줄어들어 탐색이 저절로 줄어든다. 같은 정책이 배우고 행동하므로 훈련/추론의 구분이 없다.
- 지금 형태(IG 없음)에서 τ↑는 π를 E 쪽으로 퍼뜨릴 뿐, 정보가 많은 행동을 골라 주지 않는다.

### 3.5 τ나 샘플링 폭을 정하는 방법들

| 방법 | 정하는 방식 | 필요한 것 | 정보 겨냥 |
|---|---|---|---|
| Thompson sampling / randomized value functions (Russo & Van Roy 2016; Osband 등 2019) | 사후에서 Q를 하나 뽑아 그 Q로 행동 | Q 사후 (앙상블, 베이지안 선형) | 예 |
| Boltzmann-Gumbel (Cesa-Bianchi 등 2017) | 행동별 잡음 폭 ∝ 1/√n_a | 행동별 횟수 | 예 (상태 무시) |
| K-learning (O'Donoghue 2018/2021) | 불확실성 보너스 (σ²+…)/(2τn)를 더하고 τ를 볼록 문제로 최적화 | 횟수/분산 | 예 |
| EFE (능동추론) | IG를 행동 가치에 더함, τ = 정보 가격 | 파라미터 사후 | 예 |
| MPO/REPS KL 예산 (Abdolmaleki 등 2018; Peters 등 2010) | KL(π‖E) = ε가 되도록 쌍대 g(τ) = τε + τ·ln Σ E·exp(Q/τ)를 최소화 | 없음 | 아니오 |
| SAC 엔트로피 목표 (Haarnoja 등 2018) | H(π) = H_target | 없음 | 아니오 |
| 능동추론 정밀도 (Friston 등 2017a; Hesp 등 2021) | AC로 γ = 1/τ 갱신 | δ, π | 아니오 (Q 신뢰도) |

**K-learning 밴딧 형태에서 최적 τ 조건 (내 유도)**
- 가우시안 사후 Q_a ~ N(μ_a, σ_a²)를 가정한다. K(a) = μ_a + σ_a²/(2τ)이고, 정책은 π ∝ exp(K/τ)이다 (논문의 밴딧 예와 같은 형태).
- V(τ) = τ·ln Σ_a exp(K(a)/τ)는 모든 τ > 0에서 E[max_a Q_a] 이상이다.
- dV/dτ = H(π_τ) − Σ_a π_τ(a)·σ_a²/(2τ²)이다. 따라서 최적점에서 **H(π) = E_π[σ²]/(2τ²)**이다.
- σ가 모두 같고 μ가 평평하면 τ* = σ/√(2·ln|A|)이다 (가우시안 최댓값 부등식). |A| = 255이면 τ* ≈ 0.30·σ이다. σ → 0이면 τ → 0이다.
- 즉 SAC의 목표 엔트로피를 고정하지 않고 Q의 불확실성 σ로 정하는 꼴이다.
- 논문 자체는 횟수 기반 보너스를 쓰고, 에피소드별 τ를 exponential cone program으로 최적화한다. 위 닫힌 형태는 논문에 없다.
- E를 KL 기준으로 넣으면 이 방식이 성립하지 않는다 (내 유도).
  - V(τ) = τ·ln Σ E·exp(K/τ)는 E[max Q]의 상한이 아니다.
  - dV/dτ = −KL(π‖E) − E_π[σ²]/(2τ²) < 0이라서 내부 최적이 없다.
  - E를 쓰려면 KL 기준이 아니라 Q의 사전분포(사전 평균과 분산)로 넣어야 한다.

### 3.6 능동추론의 정밀도 갱신

**Hesp 등(2021)**
- 정책의 사전은 π0 = σ(ln E − γG), 사후는 π̄ = σ(ln E − γG − F)이다.
- AC = (π0 − π̄)·G, β̄ = β − AC, γ̄ = 1/β̄이다.
- 관측(F)이 G가 좋다고 본 정책을 지지하면 AC > 0이 되어 γ가 올라간다.
- 저자들은 기대 모호성이 무시할 만하면 AC가 보상예측오차(RPE)와 같다고 썼다. 도파민이 이 양을 나를 수 있다고도 제안한다.
- 원 논문 표기에서는 π가 사전, π̄가 사후이다. 여기서는 사전을 π0로 쓴다.

**우리 식으로 옮기면 (내 유도, 1차 근사)**
- G ↔ −Q, β ↔ τ로 대응시킨다.
- 행동 a_t의 결과로 Q(s_t,a_t)가 c·δ (c > 0)만큼 바뀌면:

      AC ≈ (c/τ)·π(a_t)·δ·A(a_t),      A(a_t) = Q(a_t) − Σ_b π(b)·Q(b)
      τ_사후 = τ_사전 − AC

- δ와 A의 부호가 같으면 τ가 내려간다. 평균보다 좋다고 본 행동이 기대보다 더 좋았거나, 나쁘다고 본 행동이 더 나빴던 경우이다.
- 부호가 반대면 τ가 올라가고, 정책이 E 쪽으로 물러난다.
- 함수근사에서는 갱신 전후의 Q(s_t,·)를 다시 계산하면 AC = Σ_b (π_후(b) − π_전(b))·Q_전(b)로 정확히 잴 수 있다. 이를 위해 직전 턴의 h, x를 보관해야 한다.
- 이 갱신은 정보이득을 겨냥하지 않는다.
- 참고로 Fountas 등(2020)도 습관 네트워크와 계획기 분포의 KL로 정밀도를 조절한다. 다만 정책 정밀도가 아니라 상태 전이 정밀도이다: ω = α/(1+exp(−(b − D)/c)) + d, D = KL[Q_φa(a) ‖ P(a)].

## 4. 지금 로그에서 잰 값 (사실)

**추정 방법**
- a ~ π이므로 KL(π‖E) = E_{a~π}[ln π(a) − ln E(a)]이다. 로그의 pi, pE로 ln(pi/pE)를 평균해 추정한다.
- H(π)는 −ln pi의 평균으로 추정한다.
- teacher 강제 턴과 playing이 아닌 턴은 제외한다.
- pi, pE는 소수 넷째 자리에서 반올림되어 있고, 1e-4 아래 값은 1e-4로 두었다. 작은 편향이 있다.
- 스크립트: `20261205/kl_from_logs.py`

| run | 판 | 턴 수 | KL(π‖E) nats 평균 (판을 3등분한 구간별) | H(π) nats | 읽은 점수 최대 |
|---|---|---|---|---|---|
| 10:07 (V = Σπ·Q, 적응 τ) | 1 | 316 | 1.24 (1.08 / 1.19 / 1.43) | 3.48 | 530 |
|  | 2 | 380 | 1.11 (1.07 / 1.07 / 1.18) | 3.25 | 480 |
|  | 3 | 195 | 0.73 (0.89 / 0.67 / 0.63) | 3.85 | 200 |
| 10:34 (soft V, 적응 τ) | 1 | 323 | 0.94 (1.36 / 0.71 / 0.75) | 4.05 | 600 |
|  | 2 | 321 | 0.44 (0.15 / 0.66 / 0.50) | 4.44 | 400 |
|  | 3 | 247 | 0.42 (0.29 / 0.38 / 0.59) | 4.56 | 400 |

균등분포의 엔트로피는 ln 255 = 5.54이다.

**구조 (코드에서 확인)**
- 적응 τ = TAU_REL·EMA(std_a Q)는 Q/τ의 행동 간 표준편차를 약 1/TAU_REL로 맞추는 규칙이다. 그래서 E에서 벗어나는 폭의 크기가 증거량과 상관없이 정해진다.
- tau_s는 0에서 시작하는 EMA(비율 0.01)라서 run 초반에는 τ가 작다.
- dsyn은 run 안의 판 사이에서 유지된다. elapsed_s가 run 동안 줄지 않으므로 new_game()은 시작할 때 한 번만 불린다.

## 5. 우리 에이전트에 넣는다면 (미검증 제안)

FEP(능동추론) 형태를 한 줄로 쓰면: **π ∝ E·exp(Q/τ + IG)**
- Q는 지금처럼 점수 보상의 soft TD로 배운다.
- IG는 dsyn의 사후분포로 계산한다.
- τ는 정밀도 갱신(3.6)으로 정하거나 고정한다.

### IG 계산 후보

**구조**
- Q(s,a) = R[a]·(h ⊙ silu((Wg + dsyn)x))이다.
- dsyn에 대한 기울기는 φ_a = g_a ⊗ x, g_a = R[a] ⊙ h ⊙ silu'(u)이다. 크기는 g_a ∈ R^5120, x ∈ R^10240, dsyn 5120×10240이다.

**Kronecker 분해 사후**
- K-FAC 꼴의 근사이다. Ritter 등(2018)의 Kronecker-factored Laplace와 같은 종류이다.
- A = Σ x xᵀ, G = Σ g_{a_t} g_{a_t}ᵀ로 두고, 둘 다 망각률 ρ로 감쇠시킨다.
- φ_aᵀΣφ_a ≈ (xᵀA⁻¹x)·(g_aᵀG⁻¹g_a)이고, IG(a) = ½·ln(1 + φ_aᵀΣφ_a/σ²)이다.
- 비용:
  - 메모리: A⁻¹(10240² fp32)가 약 420MB, G⁻¹(5120²)가 약 105MB이다. Drex 8-bit와 함께 32GB GPU에 올라가는지는 확인이 필요하다.
  - 갱신: Sherman–Morrison으로 O(d²)이다.
  - 계산: 255개 행동의 g_aᵀG⁻¹g_a가 턴당 약 6.7 GFLOP이다.
- 새 하이퍼파라미터는 관측잡음 σ², 사전 폭, 망각률 ρ이다. ρ < 1이면 불확실성이 0으로 가지 않아 계속 학습에 맞는다.
- IG가 결과값이 아니라 특징 φ로만 정해지므로 noisy TV(잡음 추구) 문제가 없다.

**다른 후보**
- dsyn 앙상블 K개(각 210MB + 흔적 210MB)를 두고 Thompson sampling을 한다. 한 구간 동안 멤버 하나로 행동한다 (Osband 등 2019).
- 행동별 횟수 n_a를 쓴다 (Boltzmann-Gumbel). 가장 싸지만 상태를 무시한다.

**참고: 지금 갱신의 성질**
- 지금 갱신은 NLMS(dsyn += β·δ·e/|e|²)라서, 방향별로 데이터가 얼마나 쌓였는지 추적하지 않는다.
- 이를 추적하는 TD로는 Kalman TD(Geist & Pietquin 2010)가 있다.

### τ 규칙 후보
- 정밀도 갱신 (3.6): 새 계산이 거의 없다.
- KL 예산 (MPO/REPS): KL(π‖E) = ε로 맞춘다. 4절 수치를 기준으로 하면 지금은 0.4–1.2 nats 범위이다.
- IG 항을 넣으면 τ는 정보의 가격이 된다 (3.4).

결정할 것 (사용자): 어떤 조합을 넣을지.
- 사용자 결정 (2026-12-05): IG는 지금 고려 대상이 아님.
- 사용자 판단 (2026-12-05): FEP에서 특별히 더 얻을 것은 없어 보임. 수렴 보장을 받으려면 추가 장치(residual gradient, TDC 등)가 많이 필요하고, 지금 형태로도 고정점에 가면 F가 낮아짐.

## 참고문헌
- Abdolmaleki 등 (2018). Maximum a posteriori policy optimisation. ICLR. https://arxiv.org/abs/1806.06920
- Berseth 등 (2021). SMiRL: Surprise minimizing reinforcement learning in unstable environments. ICLR. https://arxiv.org/abs/1912.05510
- Cesa-Bianchi, Gentile, Lugosi, Neu (2017). Boltzmann exploration done right. NeurIPS. https://arxiv.org/abs/1705.10257
- Champion, Grześ, Bonheme, Bowman (2023). Deconstructing deep active inference. https://arxiv.org/abs/2303.01618
- Da Costa, Sajid, Parr, Friston, Smith (2023). Reward maximization through discrete active inference. Neural Computation 35. https://arxiv.org/abs/2009.08111
- Fountas, Sajid, Mediano, Friston (2020). Deep active inference agents using Monte-Carlo methods. NeurIPS. https://arxiv.org/abs/2006.04176
- Friston, Rigoli, Ognibene, Mathys, FitzGerald, Pezzulo (2015). Active inference and epistemic value. Cognitive Neuroscience 6(4):187–214.
- Friston, FitzGerald, Rigoli, Schwartenbeck, Pezzulo (2017a). Active inference: a process theory. Neural Computation 29(1):1–49.
- Friston, Lin, Frith, Pezzulo, Hobson, Ondobaka (2017b). Active inference, curiosity and insight. Neural Computation 29(10):2633–2683.
- Friston, Da Costa, Hafner, Hesp, Parr (2021). Sophisticated inference. Neural Computation 33(3):713–763. https://arxiv.org/abs/2006.04120
- Geist, Pietquin (2010). Kalman temporal differences. JAIR 39:483–532.
- Haarnoja 등 (2018). Soft actor-critic algorithms and applications. https://arxiv.org/abs/1812.05905
- Hafner, Ortega, Ba, Parr, Friston, Heess (2020). Action and perception as divergence minimization. https://arxiv.org/abs/2009.01791
- Hesp, Smith, Parr, Allen, Friston, Ramstead (2021). Deeply felt affect: the emergence of valence in deep active inference. Neural Computation 33(2):398–446. https://pmc.ncbi.nlm.nih.gov/articles/PMC8594962
- Houthooft 등 (2016). VIME: Variational information maximizing exploration. NeurIPS. https://arxiv.org/abs/1605.09674
- Levine (2018). Reinforcement learning and control as probabilistic inference: tutorial and review. https://arxiv.org/abs/1805.00909
- Millidge (2019). Deep active inference as variational policy gradients. https://arxiv.org/abs/1907.03876
- Millidge, Tschantz, Buckley (2021). Whence the expected free energy? Neural Computation 33(2):447–482. https://arxiv.org/abs/2004.08128
- Millidge, Tschantz, Seth, Buckley (2021). Understanding the origin of information-seeking exploration in probabilistic objectives for control. https://arxiv.org/abs/2103.06859
- Milosevic, Hinrichs, Scherf (2026). Active inference as a convex Markov decision process. https://arxiv.org/abs/2607.20152 (abstract만 확인)
- O'Donoghue (2018; NeurIPS 2021). Variational Bayesian reinforcement learning with regret bounds. https://arxiv.org/abs/1807.09647
- O'Donoghue, Osband, Ionescu (2020). Making sense of reinforcement learning and probabilistic inference. ICLR. https://arxiv.org/abs/2001.00805
- Osband, Van Roy, Russo, Wen (2019). Deep exploration via randomized value functions. JMLR 20(124). https://arxiv.org/abs/1703.07608
- Peters, Mülling, Altün (2010). Relative entropy policy search. AAAI.
- Ritter, Botev, Barber (2018). A scalable Laplace approximation for neural networks. ICLR.
- Russo, Van Roy (2016). An information-theoretic analysis of Thompson sampling. JMLR 17. https://arxiv.org/abs/1403.5341
- Russo, Van Roy (2018). Learning to optimize via information-directed sampling. Operations Research 66(1):230–252. https://arxiv.org/abs/1403.5556
- Schwartenbeck, Passecker, Hauser, FitzGerald, Kronbichler, Friston (2019). Computational mechanisms of curiosity and goal-directed exploration. eLife 8:e41703.
- Todorov (2009). Efficient computation of optimal actions. PNAS 106(28):11478–11483.
