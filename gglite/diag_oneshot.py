"""진단: 같은 상황에 다시 왔을 때의 한 번 배우기.

    python -m gglite.diag_oneshot

첫 성공한 목숨의 경로에 있던 칸에 나중에 다시 왔을 때, 그 목숨에서 그 칸에서 한 행동을 다시 고르는가.
- 실행 전 예측(2026-12-10): 첫 성공 뒤 그 비율이 0.8 이상이고, 사전분포 1순위가 아닌 행동이었어도 그렇다.
- 설정: 실험 5의 D (실험 8의 sample·greedy), 잡음 없음, 과제 300–319, 처음 1000결정.
"""
import numpy as np

from .run import ACT_SEED, COMMON, Agent, run_task
from .run4 import SEEDS
from .run5 import NEW
from .task import LIFE_MAX, Task

CFG = COMMON | NEW["D_keyavg_theta0.3"]
BUDGET = 1000


def trace(seed, act):
    """run_task와 같은 고리(잡음 없음, 목숨 single)를 돌며 (목숨 번호, 칸, 행동)을 기록한다."""
    task = Task(seed)
    rng = np.random.default_rng(ACT_SEED)
    ag = Agent("plan", CFG, rng, act, task.A)
    ag.new_task()
    x = task.new_life(rng)
    p = ag.see(task.render(x))
    rec, succ, life, t_life, goals = [], [], 0, 0, 0.0
    for _ in range(BUDGET):
        a = ag.act(p, task.E[x])
        y, done, r = task.step(x, a)
        t_life += 1
        rec.append((life, x, a))
        p2 = ag.see(task.render(y))
        ag.head.update(p, a, r, p2, None if done else task.E[y], done, ag.slots.n)
        goals += r
        if done or t_life >= LIFE_MAX:
            succ.append(r > 0)
            ag.head.new_life()
            x = task.new_life(rng)
            p = ag.see(task.render(x))
            t_life, life = 0, life + 1
        else:
            x, p = y, p2
    return task, rec, succ, goals


def analyse(task, rec, succ):
    if not any(succ):
        return None
    first = succ.index(True)
    path = {x: a for l, x, a in rec if l == first}                     # 그 칸에서 마지막으로 한 행동
    top = {x: int(np.argmax(task.E[x])) for x in path}
    out = {"before": [], "after": [], "first_revisit": [], "after_nonprior": [], "first_revisit_nonprior": []}
    seen = set()
    for l, x, a in rec:
        if x not in path or l == first:
            continue
        hit = a == path[x]
        if l < first:
            out["before"].append(hit)
            continue
        out["after"].append(hit)
        if path[x] != top[x]:
            out["after_nonprior"].append(hit)
        if x not in seen:
            seen.add(x)
            out["first_revisit"].append(hit)
            if path[x] != top[x]:
                out["first_revisit_nonprior"].append(hit)
    starts = {}
    for l, x, a in rec:
        starts.setdefault(l, x)
    same = [succ[l] for l in range(first + 1, len(succ)) if starts.get(l) == starts[first]]
    other = [succ[l] for l in range(first + 1, len(succ)) if starts.get(l) != starts[first]]
    nonprior_steps = sum(path[x] != top[x] for x in path)
    return out, same, other, first, len(path), nonprior_steps


def main():
    for act in ("sample", "argmax"):
        agg = {k: [] for k in ("before", "after", "first_revisit", "after_nonprior", "first_revisit_nonprior")}
        same_all, other_all, firsts, plen, nonp = [], [], [], [], []
        for s in SEEDS:
            task, rec, succ, goals = trace(s, act)
            if s == SEEDS[0]:                                             # 같은 고리인지 점검
                ref = run_task(s, "plan", CFG, act, dict(budget=BUDGET))
                assert abs(ref["g100"] - 100 * goals / BUDGET) < 1e-9, (ref["g100"], goals)
            res = analyse(task, rec, succ)
            if res is None:
                continue
            out, same, other, first, n, k = res
            for key in agg:
                agg[key] += out[key]
            same_all += same
            other_all += other
            firsts.append(first)
            plen.append(n)
            nonp.append(k)
        f = lambda v: f"{np.mean(v):.2f} (n={len(v)})" if v else "-"
        print(f"== {'greedy' if act == 'argmax' else act}: 첫 성공 목숨 번호 평균 {np.mean(firsts):.1f}, "
              f"경로 칸 수 평균 {np.mean(plen):.1f}, 그중 사전분포 1순위가 아닌 행동 {np.mean(nonp):.1f}칸")
        print(f"  같은 행동을 고른 비율  첫 성공 전: {f(agg['before'])}   첫 성공 뒤: {f(agg['after'])}   "
              f"뒤의 첫 재방문만: {f(agg['first_revisit'])}")
        print(f"  사전분포 1순위가 아닌 행동만  첫 성공 뒤: {f(agg['after_nonprior'])}   "
              f"뒤의 첫 재방문만: {f(agg['first_revisit_nonprior'])}")
        print(f"  첫 성공 뒤 목숨 성공률  같은 시작 위치: {f(same_all)}   다른 시작 위치: {f(other_all)}")


if __name__ == "__main__":
    main()
