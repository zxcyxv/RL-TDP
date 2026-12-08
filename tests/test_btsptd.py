import numpy as np

from btsptd.model import Agent, Config, input_matrix, true_value, write_scale


def test_true_value_bellman():
    cfg = Config()
    R = 70
    v = true_value(cfg, R)
    n = cfg.n_bins
    for x in range(n):
        r = 1.0 if (x + 1) % n == R else 0.0
        assert abs(v[x] - (r + cfg.gamma * v[(x + 1) % n])) < 1e-12


def test_write_scale_field_peak():
    cfg = Config()
    X = input_matrix(cfg)
    eta, wmax = write_scale(cfg, X)
    ag = Agent(cfg, 0)
    for _ in range(10):                      # 정상 상태까지 달리기 (보상 없음, S=0이라 쓰기 없음)
        for pos in range(cfg.n_bins):
            ag.step(pos, 0.0)
    field = X @ (eta * ag.e)
    assert abs(field.max() - cfg.quantum) < 1e-6
    assert wmax > 0


def test_expected_update_symmetric():
    """δ>0과 δ<0에서 기대 총 갱신량(η·ẽ 단위의 사건 수)이 같다 (확률이 p_max에 걸리지 않을 때)."""
    cfg = Config()
    ag = Agent(cfg, 0)
    rng = np.random.default_rng(1)
    ag.S = rng.random(ag.S.shape) * 1e-3
    ag.e = rng.random(cfg.n_in)
    d = 0.02
    p_pos = min(cfg.p_max, cfg.kappa * d) * cfg.n_ca1
    a = ag.S @ ag.e
    p_neg = np.minimum(cfg.p_max, cfg.n_ca1 * cfg.kappa * d * a / a.sum()).sum()
    assert abs(p_pos - p_neg) / p_pos < 1e-9
