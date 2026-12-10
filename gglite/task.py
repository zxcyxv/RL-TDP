"""숨은 규칙 미로 (Hidden-Rule Maze). 명세: docs/gglite_task.md

과제 하나 = 대회의 게임 하나. 과제마다 지도, 기호 모양, 목표 기호, 조작 방식이 새로 정해지고 에이전트에게는 숨겨진다.
에이전트가 받는 것은 화면(21×21 이진, 441차원)과 사전분포 E(행동 54개)뿐이다.
"""
from __future__ import annotations

from collections import deque

import numpy as np

G = 7                         # 격자 한 변의 칸 수
CP = 3                        # 칸 한 변의 픽셀 수
D = (G * CP) ** 2             # 화면 차원 441
N_SYM = 3                     # 기호 수 (목표 1, 방해 2)
WAIT, KEY0, CLICK0 = 0, 1, 5  # 행동 번호: 대기, 방향키 4개 (위 아래 왼 오), 칸 클릭 49개 (행 우선)
A = 1 + 4 + G * G             # 54 (small 배치)
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
WALL_P = 0.2
MIN_FREE = 30
SYM_GAP = 3                   # 기호끼리 맨해튼 거리 하한
MIN_START_GOAL = 4            # 시작 위치에서 목표까지 최단 거리 하한
MIN_START_SYM = 2             # 시작 위치에서 모든 기호까지 최단 거리 하한
LIFE_MAX = 30                 # 목숨 하나의 결정 수 상한 (넘으면 절단)
BUDGET = 2000                 # 과제 하나의 결정 수
PRIOR_GOOD, PRIOR_BAD, PRIOR_EPS = 3.0, -1.0, 0.1

# 행동 배치. small은 위의 54개. full은 대회와 같은 255개다:
# 대기 1 + 키 59 + 화면 15 × 13 격자 클릭 195 (순서는 restart 브랜치 gga_local/local_agents/valen_agent.py와 같다).
# full에서 방향키는 키 목록의 ArrowLeft, ArrowRight, ArrowUp, ArrowDown 자리(행동 3–6)이고, 나머지 키는 아무 일도 하지 않는다.
# 클릭은 화면 위치 ((열 + 0.5)/15, (행 + 0.5)/13)가 속한 칸을 누른다. 칸마다 클릭 2–6개가 대응한다.
FULL_GRID = (15, 13)


def layout(name: str) -> tuple[int, dict, dict]:
    """→ (행동 수, 방향키 행동 → 방향, 클릭 행동 → 칸)."""
    if name == "small":
        return A, {KEY0 + i: d for i, d in enumerate(DIRS)}, {CLICK0 + r * G + c: (r, c) for r in range(G) for c in range(G)}
    if name == "full":
        gx, gy = FULL_GRID
        keys = {3: (0, -1), 4: (0, 1), 5: (-1, 0), 6: (1, 0)}
        clicks = {60 + r * gx + c: (int((r + 0.5) / gy * G), int((c + 0.5) / gx * G)) for r in range(gy) for c in range(gx)}
        return 1 + 59 + gx * gy, keys, clicks
    raise ValueError(name)


def blur(screen: np.ndarray, sigma: float) -> np.ndarray:
    """화면(441)을 가우시안으로 흐린다 (가장자리 밖은 0). 가까운 위치끼리 화면이 겹치게 만드는 데 쓴다."""
    n = G * CP
    i = np.arange(n)
    B = np.exp(-(i[:, None] - i[None, :]) ** 2 / (2 * sigma ** 2))
    B /= np.exp(-np.arange(-n, n + 1) ** 2 / (2 * sigma ** 2)).sum()      # 커널 합 1 (가장자리 밖은 0으로 잘림)
    img = screen.reshape(n, n)
    return (B @ img @ B.T).ravel().astype(np.float32)


def action_name(a: int, layout_name: str = "small") -> str:
    if a == WAIT:
        return "wait"
    if layout_name == "full":
        n, keys, clicks = layout("full")
        if a in clicks:
            r, c = divmod(a - 60, FULL_GRID[0])
            return f"click{r},{c}(cell{clicks[a]})"
        return {3: "left", 4: "right", 5: "up", 6: "down"}.get(a, f"key{a}")
    if a < CLICK0:
        return ("up", "down", "left", "right")[a - KEY0]
    r, c = divmod(a - CLICK0, G)
    return f"click{r}{c}"


def _shapes(rng: np.random.Generator, n: int) -> list[np.ndarray]:
    """서로 다른 3×3 무작위 모양 n개 (켜진 픽셀 4–6개)."""
    out: list[np.ndarray] = []
    while len(out) < n:
        s = np.zeros(CP * CP, bool)
        s[rng.choice(CP * CP, int(rng.integers(4, 7)), replace=False)] = True
        s = s.reshape(CP, CP)
        if all((s != o).any() for o in out):
            out.append(s)
    return out


class Task:
    """과제 하나. seed가 같으면 같은 과제다."""

    def __init__(self, seed: int, layout_name: str = "small"):
        self.seed = seed
        self.A, self.key_dir, self.click_cell = layout(layout_name)
        rng = np.random.default_rng(seed)
        self.wall, self.free, self.syms, self.goal, self.dist, self.starts = self._make_map(rng)
        self.scheme = int(rng.integers(2))              # 0: 방향키로 이동, 1: 옆 칸 클릭으로 이동
        self.agent_shape, *self.sym_shapes = _shapes(rng, 1 + N_SYM)
        self._finish_map()

    def new_map(self, rng: np.random.Generator) -> None:
        """지도(벽, 기호 위치, 시작 위치)만 새로 뽑는다. 모양, 목표 기호, 조작 방식은 그대로다."""
        self.wall, self.free, self.syms, _, self.dist, self.starts = self._make_map(rng, self.goal)
        self._finish_map()

    def _make_map(self, rng, goal=None):
        """goal이 None이면 목표 기호 번호도 뽑는다 (처음 지도. 난수를 쓰는 순서는 예전과 같다)."""
        while True:
            wall = rng.random((G, G)) < WALL_P
            free = [(r, c) for r in range(G) for c in range(G) if not wall[r, c]]
            if len(free) < MIN_FREE or not self._connected(wall, free):
                continue
            syms = self._place(rng, free)
            if syms is None:
                continue
            g = int(rng.integers(N_SYM)) if goal is None else goal
            dist = [self._bfs(wall, syms, s) for s in range(N_SYM)]
            starts = [x for x in free if x not in syms and MIN_START_GOAL <= dist[g][x] < np.inf
                      and all(dist[s][x] >= MIN_START_SYM for s in range(N_SYM))]
            if len(starts) >= 5:
                return wall, free, syms, g, dist, starts

    def _finish_map(self) -> None:
        self.sym_at = {x: s for s, x in enumerate(self.syms)}
        base = np.zeros((G * CP, G * CP), bool)
        for r, c in zip(*np.nonzero(self.wall)):
            base[r * CP:(r + 1) * CP, c * CP:(c + 1) * CP] = True
        for s, (r, c) in enumerate(self.syms):
            base[r * CP:(r + 1) * CP, c * CP:(c + 1) * CP] |= self.sym_shapes[s]
        self.base = base
        cells = self.free
        self.nxt = {x: [self._move(x, a) for a in range(self.A)] for x in cells}     # 이동 표
        self.E = {x: self._prior(x) for x in cells if x not in self.sym_at}         # 사전분포 표
        self.oracle = {x: self._oracle(x) for x in cells if x not in self.sym_at}   # 참고용 최단 경로 행동

    # ---------------------------------------------------------------- 생성
    @staticmethod
    def _connected(wall, free) -> bool:
        seen, q = {free[0]}, deque([free[0]])
        while q:
            r, c = q.popleft()
            for dr, dc in DIRS:
                y = (r + dr, c + dc)
                if 0 <= y[0] < G and 0 <= y[1] < G and not wall[y] and y not in seen:
                    seen.add(y)
                    q.append(y)
        return len(seen) == len(free)

    @staticmethod
    def _place(rng, free):
        for _ in range(200):
            idx = rng.choice(len(free), N_SYM, replace=False)
            syms = [free[i] for i in idx]
            if all(abs(a[0] - b[0]) + abs(a[1] - b[1]) >= SYM_GAP for i, a in enumerate(syms) for b in syms[i + 1:]):
                return syms
        return None

    @staticmethod
    def _bfs(wall, syms, s) -> dict:
        """기호 s까지의 최단 거리. 다른 기호 칸은 들어가면 목숨이 끝나므로 지나갈 수 없다."""
        blocked = set(syms) - {syms[s]}
        d = {syms[s]: 0}
        q = deque([syms[s]])
        while q:
            x = q.popleft()
            for dr, dc in DIRS:
                y = (x[0] + dr, x[1] + dc)
                if 0 <= y[0] < G and 0 <= y[1] < G and not wall[y] and y not in d and y not in blocked:
                    d[y] = d[x] + 1
                    q.append(y)
        return {x: d.get(x, np.inf) for x in [(r, c) for r in range(G) for c in range(G)]}

    # ---------------------------------------------------------------- 동역학
    def _move(self, x, a):
        if self.scheme == 0 and a in self.key_dir:
            dr, dc = self.key_dir[a]
            y = (x[0] + dr, x[1] + dc)
        elif self.scheme == 1 and a in self.click_cell:
            y = self.click_cell[a]
            if abs(y[0] - x[0]) + abs(y[1] - x[1]) != 1:
                return x
        else:
            return x
        if not (0 <= y[0] < G and 0 <= y[1] < G) or self.wall[y]:
            return x
        return y

    def step(self, x, a):
        """→ (다음 칸, 목숨 끝, 보상). 기호 칸에 들어가면 목숨이 끝나고, 목표 기호면 보상 1."""
        y = self.nxt[x][a]
        if y in self.sym_at:
            return y, True, float(self.sym_at[y] == self.goal)
        return y, False, 0.0

    def new_life(self, rng: np.random.Generator):
        return self.starts[int(rng.integers(len(self.starts)))]

    def render(self, x) -> np.ndarray:
        scr = self.base.copy()
        r, c = x
        scr[r * CP:(r + 1) * CP, c * CP:(c + 1) * CP] |= self.agent_shape
        return scr.ravel().astype(np.float32)

    # ---------------------------------------------------------------- 사전분포 (얼린 결정 모델의 대역)
    def _prior(self, x) -> np.ndarray:
        """일반 습관: 가장 가까운 기호로 다가간다 (목표인지는 모름). 조작 방식은 안다. 균등분포 10%를 섞는다."""
        ds = [self.dist[s][x] for s in range(N_SYM)]
        t = int(np.argmin(ds))
        logit = np.full(self.A, PRIOR_BAD)
        for a in range(self.A):
            y = self.nxt[x][a]
            if y != x and self.dist[t][y] < self.dist[t][x]:
                logit[a] = PRIOR_GOOD
        e = np.exp(logit - logit.max())
        return (1 - PRIOR_EPS) * e / e.sum() + PRIOR_EPS / self.A

    def _oracle(self, x) -> int:
        d = [self.dist[self.goal][self.nxt[x][a]] if self.nxt[x][a] != x else np.inf for a in range(self.A)]
        return int(np.argmin(d))
