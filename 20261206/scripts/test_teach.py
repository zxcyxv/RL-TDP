"""Check the oracle step on CPU with random tensors: first-order effect and convergence of pi(a*) toward ORACLE_P."""
import math, torch, importlib
import wps_q_agent as W
torch.manual_seed(0)
A, D = 255, 64
ag = W.Agent.__new__(W.Agent)
ag.R = torch.randn(A, D) * 0.3
ag.Wg = torch.zeros(D, 2 * D)
ag.dsyn = torch.randn(D, 2 * D) * 0.01
ag.tau_s, ag.ret_s = 0.0, 0.0
hz, x = torch.randn(D), torch.randn(2 * D)
logE = torch.log_softmax(torch.randn(A) * 2, -1)
a_star = int(logE.argsort()[50])                     # a fairly unlikely action under E
def state():
    Q, u = ag.qvalues(hz, x, ag.dsyn); pi, tau, _ = ag.policy(logE, Q); return Q, u, pi, tau
Q, u, pi, tau = state()
print(f'tau {tau}  pi(a*) {pi[a_star]:.4f}  E(a*) {logE[a_star].exp():.4f}')
# first order: with a small step, the rise of Q(a*) - sum pi Q (pi held) should equal c
W.ORACLE_BETA = 0.01
c = W.ORACLE_BETA * tau * (math.log(W.ORACLE_P) - math.log(float(pi[a_star])))
adv0 = float(Q[a_star] - pi @ Q)
ag.teach(hz, x, u, pi, a_star, tau)
Q1, u1, pi1, _ = state()
print(f'small step: predicted rise {c:.5f}  actual {float(Q1[a_star] - pi @ Q1) - adv0:.5f}')
W.ORACLE_BETA = 0.3
for t in range(15):
    Q, u, pi, tau = state()
    if pi[a_star] >= W.ORACLE_P: break
    ag.teach(hz, x, u, pi, a_star, tau)
    if t % 3 == 0: print(f'  step {t}: pi(a*) {float(pi[a_star]):.4f}')
Q, u, pi, tau = state(); print(f'after {t} steps: pi(a*) {float(pi[a_star]):.4f}, Q(a*) - mean Q {float(Q[a_star] - Q.mean()):.3f}')
