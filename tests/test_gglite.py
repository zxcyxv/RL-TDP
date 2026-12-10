import numpy as np

from gglite.heads import BTSPQ, SRQ, TDQ
from gglite.modules import KeyEncoder, Policy, SlotMemory
from gglite.task import A, CLICK0, D, G, KEY0, LIFE_MAX, MIN_START_GOAL, N_SYM, Task


def test_task_invariants():
    for seed in range(10):
        t = Task(seed)
        assert len(t.syms) == N_SYM and 0 <= t.goal < N_SYM
        for x in t.starts:
            assert t.dist[t.goal][x] >= MIN_START_GOAL
            # 오라클은 최단 거리만큼의 스텝으로 목표에 닿는다
            y, steps = x, 0
            while True:
                y, done, r = t.step(y, t.oracle[y])
                steps += 1
                if done:
                    break
            assert r == 1.0 and steps == t.dist[t.goal][x] <= LIFE_MAX
        for x, E in t.E.items():
            assert abs(E.sum() - 1) < 1e-9 and E.min() > 0
            # 사전분포의 1순위 행동은 가장 가까운 기호로 다가간다
            tgt = int(np.argmin([t.dist[s][x] for s in range(N_SYM)]))
            y = t.nxt[x][int(np.argmax(E))]
            assert t.dist[tgt][y] < t.dist[tgt][x]
        x = t.starts[0]
        assert t.render(x).shape == (D,)


def test_control_schemes():
    for seed in range(20):
        t = Task(seed)
        x = t.starts[0]
        keys_move = any(t.nxt[x][a] != x for a in range(KEY0, CLICK0))
        clicks_move = any(t.nxt[x][a] != x for a in range(CLICK0, A))
        assert (keys_move, clicks_move) in ((True, False), (False, True))
        assert keys_move == (t.scheme == 0)


def test_full_layout():
    """full 배치(255개)는 같은 시드에서 같은 지도·기호·조작 방식을 만들고, 행동만 대회 배치로 바뀐다."""
    for seed in range(10):
        s, f = Task(seed), Task(seed, "full")
        assert f.A == 255 and len(f.click_cell) == 195
        assert (s.wall == f.wall).all() and s.syms == f.syms and s.goal == f.goal and s.scheme == f.scheme
        assert s.starts == f.starts
        assert set(f.click_cell.values()) == {(r, c) for r in range(G) for c in range(G)}   # 모든 칸을 누를 수 있다
        for x in f.starts:
            moves = [a for a in range(f.A) if f.nxt[x][a] != x]
            assert moves and all((a in f.key_dir) == (f.scheme == 0) for a in moves)
            y, steps = x, 0
            while True:
                y, done, r = f.step(y, f.oracle[y])
                steps += 1
                if done:
                    break
            assert r == 1.0 and steps == f.dist[f.goal][x]
        for x, E in f.E.items():
            assert abs(E.sum() - 1) < 1e-9
            tgt = int(np.argmin([f.dist[k][x] for k in range(N_SYM)]))
            y = f.nxt[x][int(np.argmax(E))]
            assert f.dist[tgt][y] < f.dist[tgt][x]


def test_slots_centering():
    t = Task(3)
    cells = [x for x in t.free if x not in t.sym_at][:15]
    for center, expect_many in ((True, True), (False, False)):
        k, s = KeyEncoder(D, center), SlotMemory(D, 0.7, 4, 10.0, 64)
        for x in cells:
            p = s.write_read(t.render(x), k.mu)
            k.observe(t.render(x))
            assert abs(p.sum() - 1) < 1e-9
        assert (s.n >= 10) == expect_many


def _onehot(i, n=8):
    v = np.zeros(n)
    v[i] = 1
    return v


def test_btsp_one_shot_ramp():
    pol = Policy(0.1)
    h = BTSPQ(A=4, nmax=8, policy=pol, gamma=0.99, tau_et=1.2, theta_p=0.1, dt=0.2)
    E = np.full(4, 0.25)
    for i in range(4):                          # 상태 0→1→2→3, 매번 행동 0, 마지막에 보상
        done = i == 3
        h.update(_onehot(i), 0, 1.0 if done else 0.0, _onehot(i + 1), None if done else E, done, 8)
    d = np.exp(-0.2 / 1.2)
    np.testing.assert_allclose(h.W[0, :4], [d ** 3, d ** 2, d, 1.0], rtol=1e-9)


def test_td_and_sr_learn_reward():
    pol = Policy(0.1)
    E = np.full(4, 0.25)
    td = TDQ(A=4, nmax=8, policy=pol, gamma=0.99, alpha=0.3, lam=0.9)
    sr = SRQ(A=4, nmax=8, policy=pol, gamma=0.99, alpha=0.3, lam=0.9)
    for _ in range(50):
        for h in (td, sr):
            h.new_life()
            h.update(_onehot(0), 1, 0.0, _onehot(1), E, False, 8)
            h.update(_onehot(1), 2, 1.0, _onehot(2), None, True, 8)
    assert td.q(_onehot(1), 8)[2] > 0.9 and td.q(_onehot(0), 8)[1] > 0.5
    assert sr.rhat[2] > 0.99 and sr.q(_onehot(1), 8)[2] > 0.9 and sr.q(_onehot(0), 8)[1] > 0.5


def test_plan_one_shot_spreads_value():
    from gglite.heads import PlanQ
    pol = Policy(0.1)
    E = np.full(4, 0.25)
    h = PlanQ(A=4, nmax=8, policy=pol, gamma=0.9, iters=10)   # γ 0.99면 "제자리" 행동의 값이 0.97로 거의 같다
    h.see_prior(_onehot(0), E, 8)
    h.update(_onehot(0), 1, 0.0, _onehot(1), E, False, 8)      # 0 --a1--> 1
    h.update(_onehot(1), 2, 1.0, _onehot(2), None, True, 8)    # 1 --a2--> 목표 (끝, 보상 1)
    q0, q1 = h.q(_onehot(0), 8), h.q(_onehot(1), 8)
    assert abs(q1[2] - 1.0) < 1e-6 and q1[2] > q1[[0, 1, 3]].max() + 0.1
    assert q0[1] > 0.5 and q0[1] > q0[[0, 2, 3]].max() + 0.05   # 한 번 겪은 경로로 값이 퍼진다


def test_plan_bonus_prefers_untried():
    from gglite.heads import PlanQ
    pol = Policy(0.03)
    E = np.full(4, 0.25)
    h = PlanQ(A=4, nmax=8, policy=pol, gamma=0.9, iters=10, bonus=0.1)
    h.see_prior(_onehot(0), E, 8)
    h.update(_onehot(0), 0, 0.0, _onehot(0), E, False, 8)      # 행동 0은 제자리 (해 봄)
    q = h.q(_onehot(0), 8)
    assert q[1] > q[0] + 0.05 and abs(q[1] - q[3]) < 1e-9       # 안 해 본 행동이 낙관적으로 더 높다


def test_plan_model_stays_valid_with_soft_slots():
    from gglite.heads import PlanQ
    rng = np.random.default_rng(0)
    pol = Policy(0.01)
    h = PlanQ(A=3, nmax=6, policy=pol, gamma=0.9, iters=5, bonus=0.03)
    E = np.full(3, 1 / 3)
    for _ in range(300):                                          # 퍼진 슬롯 활성으로 무작위 쓰기
        p, p2 = rng.dirichlet(np.ones(6)), rng.dirichlet(np.ones(6))
        h.see_prior(p, E, 6)
        h.update(p, int(rng.integers(3)), float(rng.random() < 0.2), p2, E, bool(rng.random() < 0.1), 6)
    T = h.T[:, :6, :6]
    assert T.min() >= 0 and T.sum(1).max() <= 1 + 1e-5
    assert 0 <= h.D.min() and h.D.max() <= 1 and np.all(np.isfinite(h.V))


def test_slot_key_averaging_denoises():
    rng = np.random.default_rng(1)
    base = (rng.random(D) < 0.2).astype(float)
    k = KeyEncoder(D, center=False)
    s = SlotMemory(D, 0.3, 1, 10.0, 8, avg_keys=True)
    for _ in range(200):
        x = np.abs(base - (rng.random(D) < 0.05))
        s.write_read(x, k.mu)
    assert s.n == 1
    cos = s.K[0] @ base / (np.linalg.norm(s.K[0]) * np.linalg.norm(base))
    assert cos > 0.95                                              # 키가 잡음 없는 원본 쪽으로 간다


def test_relative_threshold_tracks_similarity():
    s = SlotMemory(4, 0.3, 1, 10.0, 8, kappa=0.9, warm=3)
    assert s.threshold() == 0.9                                   # 처음에는 κ
    s.best = [0.6, 0.7, 0.8, 0.7]
    assert abs(s.threshold() - 0.9 * 0.7) < 1e-12                  # 그 뒤로는 κ × 중앙값


def _lattice_transfer_rate(seed, inv, equi):
    """지도 1에서 오라클 경로로 한 번 성공시킨 뒤, 새 지도의 모든 시작 위치에서 그리디(사전분포 균등)로 목표에 닿는 비율."""
    from gglite.lattice import LatticeAgent
    t = Task(seed)
    ag = LatticeAgent(dict(gamma=0.9, tau=0.01, bonus=0.03, inv=inv, equi=equi), np.random.default_rng(1), "argmax",
                      t.A, t.click_cell)
    x = t.starts[0]
    s = ag.see(t.render(x), x)
    while True:                                                  # 지도 1: 오라클로 한 번 성공
        a = t.oracle[x]
        y, done, r = t.step(x, a)
        s2 = ag.see(t.render(y), y)
        ag.update(s, a, r, s2, None, done, 0)
        if done:
            break
        x, s = y, s2
    t.new_map(np.random.default_rng(seed + 7))
    E = np.full(t.A, 1.0 / t.A)
    wins = 0
    for x0 in t.starts:                                          # 지도 2: 시작 위치마다 한 목숨 (배운 것은 이어짐)
        x, s = x0, ag.see(t.render(x0), x0)
        for _ in range(LIFE_MAX):
            a = ag.act(s, E)
            y, done, r = t.step(x, a)
            s2 = ag.see(t.render(y), y)
            ag.update(s, a, r, s2, None, done, 0)
            if done:
                wins += r > 0
                break
            x, s = y, s2
    return wins / len(t.starts)


def test_lattice_transfers_one_success_to_new_map():
    """내용물 코드(불변)와 상대 행동(등변)으로 배우면, 한 번의 성공이 새 지도로 옮겨 간다. 둘 다 끄면 옮겨 가지 않는다."""
    full = [_lattice_transfer_rate(s, True, True) for s in (300, 301, 302, 303)]
    none = [_lattice_transfer_rate(s, False, False) for s in (300, 301, 302, 303)]
    assert np.mean(full) >= 0.6 and np.mean(full) > np.mean(none) + 0.3, (full, none)


def _walk(t, steps, rng):
    """상태를 바꾸지 않는 걸음이 섞인 무작위 걷기 (칸 순서)."""
    cells = [x for x in t.free if x not in t.sym_at]
    x, out = cells[0], []
    for _ in range(steps):
        out.append(x)
        if rng.random() > 0.4:
            nb = [y for y in cells if abs(y[0] - x[0]) + abs(y[1] - x[1]) == 1]
            x = nb[rng.integers(len(nb))] if nb else x
    return out


def test_likelihood_read_needs_no_centering():
    """가능도 읽기는 평균을 빼지 않아도 칸마다 슬롯 하나를 만들고(공통 배경은 차이에서 지워짐), 화면 잡음에서도 크게 늘지 않는다."""
    t, rng = Task(3), np.random.default_rng(0)
    seq = _walk(t, 600, rng)
    for flip, max_ratio in ((0.0, 1.0), (0.01, 1.6)):
        s = SlotMemory(D, 0.3, 4, 10.0, 256, avg_keys=True, read="likelihood")
        assign = {}
        for x in seq:
            obs = np.abs(t.render(x) - (rng.random(D) < flip)) if flip else t.render(x)
            p = s.write_read(obs, None)
            assign.setdefault(int(np.argmax(p)), []).append(x)
        distinct = len(set(seq))
        purity = sum(max(v.count(c) for c in set(v)) for v in assign.values()) / len(seq)
        assert s.n <= max_ratio * distinct and purity >= 0.95, (flip, s.n, distinct, purity)
