"""격자 머리: 불변성·등변성을 갖춘 표상 위에서 한 번에 배우기. 설계와 사전 예측: docs/gglite_exp9_design.md

표상 (배우지 않고 주는 '좋은 인코더'의 대역)
- 칸마다 내용물 코드: 그 칸의 3×3 화면 조각이다. 에이전트가 선 칸은 빈칸으로 본다. 같은 물체는 어느 칸에 있든 같은 코드다.
- 에이전트가 선 칸 q.
- 에이전트가 아는 행동의 뜻은 "클릭이 화면의 어느 칸을 누르는가"뿐이다(대회의 "click x% y%"). 키가 무엇을 하는지는 모른다.

배우는 것 (처음 한 번은 한 번에 쓰고, 그 뒤로는 평균. 역전파 없음)
- 행동의 효과: 행동 기술자 → 막히지 않았을 때의 변위.
  - equi=True (등변): 기술자는 키·대기면 행동 번호, 클릭이면 에이전트 기준 상대 위치(누른 칸 − q)다. 어느 위치에서 배운 것이든 모든 위치에 쓴다.
  - equi=False: 기술자에 에이전트의 절대 칸을 붙인다. 위치마다 따로 배운다.
- 내용물의 뜻: 지나갈 수 있는가, 들어가면 받는 보상, 들어가면 목숨이 끝나는가.
  - inv=True (불변): 내용물 코드로 기억한다. 어느 칸에서 배운 것이든 같은 내용물이면 쓴다.
  - inv=False: 칸의 절대 위치로 기억한다.
- 둘 다 끄면, 칸마다·행동마다 따로 배우는 표 형태의 계획 머리와 같아진다.

계획: 지금 화면의 지도에서 에이전트가 설 수 있는 위치마다 가치 반복을 한다(γ, iters번, 지난 값에서 시작).
- 모르는 것에는 낙관을 준다(기존 계획 머리와 같은 R-max 꼴).
  - 안 해 본 기술자: "제자리 + bonus"
  - 들어가 본 적 없는 내용물: "지나갈 수 있고, 들어가면 bonus"
  - 지나갈 수 있는지 모르는 내용물: 지나갈 수 있다고 본다
정책: 사전분포 E는 지금 상태에서만 주어지므로 지금 칸에서만 쓴다.
- greedy(act="argmax"): log E(a) + Q(q, a)/τ가 가장 큰 행동. 값이 같으면 무작위로 고른다.
- sample: 그 softmax에서 표본을 뽑는다.
"""
from __future__ import annotations

import numpy as np

from .task import CP, G

NC = G * G                     # 칸 수
NK_MAX = 256                   # 내용물 코드 상한


class _Count:
    """run_task가 읽는 slots.n 자리 (여기서는 본 내용물 종류 수)."""
    n = 0


class _State:
    __slots__ = ("q", "K")

    def __init__(self, q: int, K: np.ndarray):
        self.q, self.K = q, K


class LatticeAgent:
    def __init__(self, cfg: dict, rng: np.random.Generator, act: str, n_actions: int, click_cell: dict):
        self.cfg, self.rng, self.act_mode, self.A = cfg, rng, act, n_actions
        self.gamma, self.tau, self.bonus = cfg["gamma"], cfg["tau"], cfg["bonus"]
        self.iters, self.inv, self.equi = cfg.get("iters", 30), cfg.get("inv", True), cfg.get("equi", True)
        self.head, self.slots = self, _Count()                     # run_task가 부르는 꼴에 맞춘다
        self.cr, self.cc = np.divmod(np.arange(NC), G)             # 칸 번호 → (행, 열)
        click = np.full(n_actions, -1)
        for a, (r, c) in click_cell.items():
            click[a] = r * G + c
        # 기술자 번호 표 DESC[j, a]: 에이전트가 칸 j에 있을 때 행동 a의 기술자
        j = np.arange(NC)[:, None]
        a = np.arange(n_actions)[None, :]
        if self.equi:
            off = (2 * G - 1)
            dr = self.cr[np.maximum(click, 0)][None, :] - self.cr[:, None] + G - 1
            dc = self.cc[np.maximum(click, 0)][None, :] - self.cc[:, None] + G - 1
            self.DESC = np.where(click[None, :] < 0, a + 0 * j, n_actions + dr * off + dc)
            self.ND = n_actions + off * off
        else:
            self.DESC = j * n_actions + a
            self.ND = NC * n_actions
        self.reset()

    # ------------------------------------------------------------ 상태
    def reset(self) -> None:
        self.tried = np.zeros(self.ND, np.int64)
        self.has_mv = np.zeros(self.ND, bool)
        self.mv_dr = np.zeros(self.ND, np.int64)
        self.mv_dc = np.zeros(self.ND, np.int64)
        nk = NK_MAX if self.inv else NC
        self.pass_n, self.pass_s = np.zeros(nk), np.zeros(nk)
        self.ent_n, self.rew_s, self.done_s = np.zeros(nk), np.zeros(nk), np.zeros(nk)
        self.codes: dict[bytes, int] = {}
        self.V = np.zeros(NC)
        self.slots.n = 0 if self.inv else NC

    new_task = reset

    def new_life(self) -> None:
        pass

    def see(self, screen: np.ndarray, cell) -> _State:
        q = int(cell[0]) * G + int(cell[1])
        if not self.inv:
            return _State(q, np.arange(NC))
        patches = (screen.reshape(G, CP, G, CP).transpose(0, 2, 1, 3).reshape(NC, CP * CP) > 0.5)
        patches[q] = False                                          # 에이전트가 선 칸은 빈칸으로 본다
        K = np.empty(NC, np.int64)
        for i, row in enumerate(np.packbits(patches, axis=1)):
            key = row.tobytes()
            if key not in self.codes:
                if len(self.codes) >= NK_MAX:
                    raise RuntimeError("내용물 코드가 상한을 넘었다")
                self.codes[key] = len(self.codes)
            K[i] = self.codes[key]
        self.slots.n = len(self.codes)
        return _State(q, K)

    # ------------------------------------------------------------ 계획
    def plan(self, K: np.ndarray) -> np.ndarray:
        """→ Q[칸, 행동]. 지금 지도(내용물 K)에서 가치 반복."""
        D = self.DESC
        tried, moving = self.tried[D] > 0, self.has_mv[D]
        tr, tc = self.cr[:, None] + self.mv_dr[D], self.cc[:, None] + self.mv_dc[D]
        inside = (tr >= 0) & (tr < G) & (tc >= 0) & (tc < G)
        moving &= inside
        t = np.where(inside, tr * G + tc, 0)
        k = K[t]
        pn = self.pass_n[k]
        p = np.where(pn > 0, self.pass_s[k] / np.maximum(pn, 1), 1.0)
        en = self.ent_n[k]
        known = en > 0
        rew = self.rew_s[k] / np.maximum(en, 1)
        cont = 1 - self.done_s[k] / np.maximum(en, 1)
        g, b, V = self.gamma, self.bonus, self.V
        for _ in range(self.iters):
            stay = g * V[:, None]
            Vt = V[t]
            enter = np.where(known, rew + g * cont * Vt, b + g * Vt)
            Q = np.where(moving, p * enter + (1 - p) * stay, stay)
            Q = np.where(tried, Q, stay + b)
            V = Q.max(axis=1)
        self.V = V
        return Q

    def act(self, s: _State, E: np.ndarray) -> int:
        Q = self.plan(s.K)[s.q]
        le = np.log(np.maximum(E, 1e-12))
        z = (le - np.logaddexp.reduce(le)) + Q / self.tau
        if self.act_mode == "argmax":
            best = np.flatnonzero(z == z.max())
            return int(best[self.rng.integers(len(best))]) if len(best) > 1 else int(best[0])
        pi = np.exp(z - z.max())
        return int(self.rng.choice(self.A, p=pi / pi.sum()))

    # ------------------------------------------------------------ 쓰기
    def update(self, s: _State, a: int, r: float, s2: _State, E2, done: bool, n) -> dict:
        d = self.DESC[s.q, a]
        self.tried[d] += 1
        dr, dc = self.cr[s2.q] - self.cr[s.q], self.cc[s2.q] - self.cc[s.q]
        if dr or dc:                                                  # 움직였다: 변위를 한 번에 쓴다
            self.has_mv[d], self.mv_dr[d], self.mv_dc[d] = True, dr, dc
            k = s.K[s2.q]                                            # 들어간 칸의 내용물 (움직이기 전 화면에서)
            self.pass_n[k] += 1
            self.pass_s[k] += 1
            self.ent_n[k] += 1
            self.rew_s[k] += r
            self.done_s[k] += float(done)
        elif self.has_mv[d]:                                          # 움직이는 행동인데 안 움직였다: 막혔다
            tr, tc = self.cr[s.q] + self.mv_dr[d], self.cc[s.q] + self.mv_dc[d]
            if 0 <= tr < G and 0 <= tc < G:
                self.pass_n[s.K[tr * G + tc]] += 1
        return {}
