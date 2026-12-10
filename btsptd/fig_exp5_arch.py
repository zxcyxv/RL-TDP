"""실험 5 아키텍처 다이어그램 (손으로 배치한 SVG).

    python btsptd/fig_exp5_arch.py   # → docs/figs/btsp_exp5/architecture.svg

PNG는 이 SVG를 브라우저(Chromium)로 2배 해상도로 렌더링해 만들었다.
"""
import html
import re
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "docs/figs/btsp_exp5/architecture.svg"
W, H = 1260, 552
FONT = "'Noto Sans KR','Apple SD Gothic Neo','Malgun Gothic','WenQuanYi Zen Hei',sans-serif"
INK, BLUE, ORANGE, GRAY, FRAME = "#1f2937", "#2563eb", "#c2410c", "#6b7280", "#94a3b8"

el = []


def esc(s):
    return html.escape(s, quote=False)


def text(s, x, y, size=12.5, anchor="middle", weight="normal", fill=INK):
    """_{..} 아래첨자, ^{..} 위첨자."""
    parts = [p for p in re.split(r"(_\{[^}]*\}|\^\{[^}]*\})", s) if p]
    segs, pend = [], 0.0
    for p in parts:
        if p[:2] in ("_{", "^{"):
            d = 0.32 * size if p[0] == "_" else -0.42 * size
            segs.append(f'<tspan dy="{pend + d:.1f}" font-size="{0.72 * size:.1f}">{esc(p[2:-1])}</tspan>')
            pend = -d
        else:
            segs.append(f'<tspan dy="{pend:.1f}">{esc(p)}</tspan>' if pend else esc(p))
            pend = 0.0
    el.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" '
              f'fill="{fill}">{"".join(segs)}</text>')


def rect(x, y, w, h, stroke=INK, fill="#ffffff", dash=None, r=8, sw=1.4):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    el.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" '
              f'stroke-width="{sw}"{d}/>')


def line(pts, color=INK, marker="ink", dash=None, sw=1.6):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#m-{marker})"' if marker else ""
    p = " ".join(f"{a},{b}" for a, b in pts)
    el.append(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{sw}"{d}{m}/>')


def dot(x, y, color):
    el.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/>')


# ---------------------------------------------------------------- 제목
text("실험 5 아키텍처: 슬롯 활성 위의 선형 TD로 미래 예측(SR)을 온라인 학습", 20, 32, 16, "start", "bold")

# ---------------------------------------------------------------- 틀
rect(228, 54, 234, 186, FRAME, "none", "5 4", 10, 1.2)
text("붙일 모델의 상태 (대역)", 240, 76, 12, "start", "normal", GRAY)
rect(518, 54, 572, 392, FRAME, "#f8fafc", "5 4", 10, 1.2)
text("기억 모듈: 실시간 학습, 역전파 없음", 530, 76, 12, "start", "normal", GRAY)

# ---------------------------------------------------------------- 1행: 순전파 (y 88..228, 가운데 158)
Y0, Y1, YM = 88, 228, 158

rect(20, Y0, 140, Y1 - Y0)                                     # 환경
text("환경", 90, 114, 14, weight="bold")
text("원형 트랙 100칸", 90, 144)
text("속도 v ~ U[1, 3]", 90, 168)
text("(에피소드마다 고정)", 90, 190, 11.5, fill=GRAY)
text("한 스텝에 v칸 이동", 90, 212, 11.5, fill=GRAY)

rect(240, Y0, 210, Y1 - Y0)                                    # ① 상태 만들기
text("① 상태 만들기", 345, 114, 14, weight="bold")
text("z_{t} = λg_{c}·z_{t−1} + q_{t}", 345, 142)
text("복소 4채널 × 100", 345, 164, 11.5, fill=GRAY)
text("x_{t} = [Re z_{t} ; Im z_{t}] / ‖·‖", 345, 190)
text("위치·속도를 담은 800차원", 345, 212, 11.5, fill=GRAY)

rect(530, Y0, 240, Y1 - Y0)                                    # ② 슬롯 층 (읽기)
text("② 슬롯 층 (호프필드 기억)", 650, 114, 14, weight="bold")
text("유사도 s_{i} = k_{i}·x_{t}", 650, 140)
text("상위 8개만 softmax(50·s)", 650, 160)
text("나머지 슬롯은 0  →  p_{t}", 650, 180)
rect(550, 192, 200, 26, INK, "#f1f5f9", None, 5, 1.1)
text("키 K: 저장된 상태 n개", 650, 210, 12)

rect(850, Y0, 170, Y1 - Y0)                                    # ③ 선형 읽기
text("③ 선형 읽기", 935, 114, 14, weight="bold")
text("M̂_{c} = S_{c} · p_{t}", 935, 146, 13)
text("S_{c}: 100 × n 복소 행렬", 935, 172)
text("c = 1..4 할인 채널", 935, 196)
text("(주기 100 · 50 · 25 · 12.5)", 935, 216, 11, fill=GRAY)

rect(1100, Y0, 140, Y1 - Y0)                                   # 출력
text("예측 SR", 1170, 114, 14, weight="bold")
text("4채널 × 100 복소", 1170, 142)
text("앞으로 각 지점을", 1170, 166)
text("언제·얼마나 지날지", 1170, 186)
text("(|g| = 0.98, 약 50스텝)", 1170, 210, 11, fill=GRAY)

# 순전파 화살표와 이름
for x0, x1, lab in ((160, 240, "q_{t} (100)"), (450, 530, "x_{t} (800)"), (770, 850, "p_{t} (n, 희소)"),
                    (1020, 1100, "M̂(t)")):
    line([(x0, YM), (x1, YM)])
    text(lab, (x0 + x1) / 2, YM - 10, 12.5)

# ---------------------------------------------------------------- 2행: 쓰기와 평가 (y 300..426)
B0, B1, BM = 300, 426, 363

rect(530, B0, 240, B1 - B0, BLUE, "#eff6ff")                  # ② 쓰기: 슬롯 생성
text("② 쓰기: 슬롯 생성 (BTSP 대역)", 650, 326, 13.5, weight="bold", fill=BLUE)
text("max_{i} k_{i}·x_{t} < θ = 0.98 이면", 650, 354)
text("x_{t}를 그대로 새 키로 저장", 650, 378)
text("한 번에, 경사하강 없음", 650, 402, 11.5, fill=GRAY)

rect(830, B0, 250, B1 - B0, ORANGE, "#fff7ed")                # ④ 쓰기: TD
text("④ 쓰기: 선형 TD(λ)", 955, 326, 13.5, weight="bold", fill=ORANGE)
text("δ_{c} = q_{t+1} + g_{c}·S_{c}·p_{t+1} − S_{c}·p_{t}", 955, 352)
text("e_{c} ← λg_{c}·e_{c} + p_{t}", 955, 374)
text("S_{c} ← S_{c} + α·δ_{c}·e_{c}^{T} / n̄_{c}", 955, 396)
text("p_{t+1}은 다음 스텝에 같은 경로로 계산", 955, 416, 11, fill=GRAY)

rect(1100, B0, 140, B1 - B0, GRAY, "#f9fafb", "4 3")          # 평가
text("평가", 1170, 326, 13.5, weight="bold", fill=GRAY)
text("(학습에 안 씀)", 1170, 346, 11, fill=GRAY)
text("참 SR M*와 비교", 1170, 370)
text("지도 오차", 1170, 392)
text("도착 시점 오차", 1170, 412)

# 쓰기로 가는 신호와 쓰기 화살표
dot(490, YM, BLUE)
line([(490, YM), (490, BM), (530, BM)], BLUE, "blue", sw=1.4)          # x_t → 슬롯 생성
line([(650, B0), (650, Y1)], BLUE, "blue", sw=2.0)                      # 새 키 → K
text("새 키 저장", 660, 268, 12, "start", fill=BLUE)

dot(810, YM, ORANGE)
line([(810, YM), (810, BM), (830, BM)], ORANGE, "orange", sw=1.4)      # p_t → TD
line([(935, B0), (935, Y1)], ORANGE, "orange", sw=2.0)                  # TD → S
text("S_{c} 갱신", 945, 268, 12, "start", fill=ORANGE)

line([(90, Y1), (90, 486), (900, 486), (900, B1)], ORANGE, "orange", sw=1.4)   # 다음 입력 → TD
text("q_{t+1}: 다음 스텝의 입력 = TD의 목표 (따로 주는 정답 없음)", 480, 478, 12, fill=ORANGE)

line([(1170, Y1), (1170, B0)], GRAY, "gray", "4 3", 1.4)                # 출력 → 평가

# ---------------------------------------------------------------- 범례와 설정
LY = 530
for x, color, dash, lab in ((20, INK, None, "순전파 (매 스텝 계산)"), (210, BLUE, None, "② 쓰기 (슬롯 생성)"),
                            (390, ORANGE, None, "④ 쓰기 (TD)"), (540, GRAY, "4 3", "평가 (학습에 안 씀)")):
    line([(x, LY - 4), (x + 30, LY - 4)], color, None, dash, 2)
    text(lab, x + 38, LY, 12, "start")
text("설정: θ = 0.98, 상위 8개, β = 50, λ = 0.9, α = 0.3, 병렬 16, 80만 전이", 1240, LY, 11.5, "end", fill=GRAY)

# ---------------------------------------------------------------- 조립
def marker(name, color):
    return (f'<marker id="m-{name}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>')


svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
       f'aria-label="실험 5 아키텍처: 장소 코드가 흔적 상태, 슬롯 활성, 선형 읽기를 거쳐 예측 SR이 되고, '
       f'학습은 슬롯 생성과 선형 TD 두 국소 쓰기로만 일어난다" font-family="{FONT}">\n'
       f'<defs>{marker("ink", INK)}{marker("blue", BLUE)}{marker("orange", ORANGE)}{marker("gray", GRAY)}</defs>\n'
       f'<rect width="{W}" height="{H}" fill="#ffffff"/>\n' + "\n".join(el) + "\n</svg>\n")
open(OUT, "w").write(svg)
print("wrote", OUT, len(svg), "bytes")
