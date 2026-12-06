"""Annotated video of a run saved with `gga.runner --frames` (agent: local_agents/drex_agent_rec.py).

Every game frame (20 per game second, from frames/NNNN_strip.jpg) at real game speed, with
  - on the frame: the action in effect (decision N acts during the frames of strip N+1), a red crosshair
    on its click point, yellow rings on the other click options among E's top 10 (area ~ p)
  - in the side panel: game time, score (harness reader), the decision and its p and rank, E's mass on
    click / hold / wait, H(E), E's top 10, and how many turns in a row the action has been repeated.

Usage: python drex_video.py <run>/asteroid_capitalist [out.mp4] [--speed 1]
"""
from __future__ import annotations

import io
import json
import math
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FW, FH = 1440, 900          # game frame area
PW = 520                    # side panel width
W, H = FW + PW, FH


def font(size, mono=False):
    return ImageFont.truetype(MONO if mono else FONT, size)


F_BIG, F_MID, F_SMALL, F_MONO = font(30), font(22), font(18), font(17, mono=True)


def click_point(name):
    """'click 97% 65%' -> (0.97, 0.65) as fractions of the viewport (same cells as valen_agent.CELLS)."""
    _, x, y = name.split(' ')
    return float(x[:-1]) / 100, float(y[:-1]) / 100


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    speed = float(sys.argv[sys.argv.index('--speed') + 1]) if '--speed' in sys.argv else 1.0
    run = Path(args[0])
    out = Path(args[1]) if len(args) > 1 else run / 'drex_annotated.mp4'
    steps = [json.loads(l) for l in open(run / 'steps.jsonl')]
    by_step = {s['step']: s for s in steps}
    frames = run / 'frames'
    fps = 20 * speed
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{W}x{H}', '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast',
                           '-crf', '24', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)],
                          stdin=subprocess.PIPE)
    last_score, run_len, prev_choice = None, 0, None
    decision = None                     # the decision in effect: the previous step's
    n_steps = max(by_step)
    for n in range(1, n_steps + 1):
        s = by_step.get(n)
        strip_path = frames / f'{n:04d}_strip.jpg'
        if s is None or not strip_path.exists():
            continue
        if s.get('value') is not None:
            last_score = s['value']
        strip = Image.open(strip_path).convert('RGB')
        k = max(1, round(strip.width / strip.height / (16 / 10)))      # frames side by side
        k = len(s.get('frames') or []) or k
        fw = strip.width // k
        for j in range(k):
            im = strip.crop((j * fw, 0, (j + 1) * fw, strip.height)).resize((FW, FH), Image.BILINEAR)
            canvas = Image.new('RGB', (W, H), (18, 18, 22))
            canvas.paste(im, (0, 0))
            draw(canvas, decision, s, last_score, run_len)
            ff.stdin.write(canvas.tobytes())
        meta = s.get('meta') or {}
        choice = meta.get('choice')
        run_len = run_len + 1 if choice == prev_choice else 1
        prev_choice = choice
        decision = s
    ff.stdin.close()
    ff.wait()
    print(out)


def draw(canvas, dec, cur, score, run_len):
    d = ImageDraw.Draw(canvas, 'RGBA')
    x0 = FW + 24
    t = cur.get('elapsed_s', 0.0)
    d.text((x0, 18), f"t = {t:6.1f} s   step {cur['step']}", font=F_MID, fill=(230, 230, 230))
    d.text((x0, 50), f"score  ${score if score is not None else '-'}", font=F_BIG, fill=(255, 215, 90))
    if cur.get('state'):
        d.text((x0 + 300, 56), cur['state'], font=F_SMALL, fill=(160, 160, 170))
    if dec is None:
        return
    m = dec.get('meta') or {}
    choice = m.get('choice', '-')
    y = 100
    d.text((x0, y), "action in effect (decided last step)", font=F_SMALL, fill=(160, 160, 170))
    y += 26
    col = (255, 90, 90) if choice.startswith('click') else (120, 200, 255) if choice.startswith('hold') else (200, 200, 200)
    d.text((x0, y), choice, font=F_BIG, fill=col)
    y += 40
    top = m.get('top') or []
    rank = next((i + 1 for i, (nm, _) in enumerate(top) if nm == choice), None)
    d.text((x0, y), f"p = {m.get('p', 0):.3f}   rank {rank or '>10'}   repeated {run_len}x", font=F_MID,
           fill=(230, 230, 230))
    y += 38
    mass = m.get('mass')
    if mass:
        d.text((x0, y), "E mass", font=F_SMALL, fill=(160, 160, 170))
        bx, bw, bh = x0 + 80, PW - 130, 20
        cx = bx
        for key, c in (('click', (230, 80, 80)), ('hold', (90, 170, 240)), ('wait', (170, 170, 170))):
            w = round(bw * mass.get(key, 0))
            d.rectangle((cx, y, cx + w, y + bh), fill=c)
            cx += w
        y += 26
        d.text((x0 + 80, y), f"click {mass['click']:.2f}  hold {mass['hold']:.2f}  wait {mass['wait']:.2f}",
               font=F_SMALL, fill=(200, 200, 200))
        y += 30
    if m.get('H') is not None:
        d.text((x0, y), f"H(E) = {m['H']:.2f} nats  (~{math.exp(m['H']):.0f} of 255 options)", font=F_SMALL,
               fill=(200, 200, 200))
        y += 36
    if top:
        d.text((x0, y), "E top 10", font=F_SMALL, fill=(160, 160, 170))
        y += 26
        pmax = max(p for _, p in top)
        for nm, p in top:
            hl = nm == choice
            bar = round((PW - 60) * p / max(pmax, 1e-9))
            d.rectangle((x0, y + 2, x0 + bar, y + 22), fill=(255, 90, 90, 110) if hl else (120, 120, 140, 90))
            d.text((x0 + 6, y + 3), f"{p:5.3f}  {nm}", font=F_MONO, fill=(255, 255, 255) if hl else (210, 210, 210))
            y += 27
    # on the frame
    for nm, p in top:
        if nm.startswith('click') and nm != choice:
            fx, fy = click_point(nm)
            r = 6 + 90 * math.sqrt(p)
            px, py = fx * FW, fy * FH
            d.ellipse((px - r, py - r, px + r, py + r), outline=(255, 220, 60, 200), width=2)
    if choice.startswith('click'):
        fx, fy = click_point(choice)
        px, py = fx * FW, fy * FH
        d.ellipse((px - 16, py - 16, px + 16, py + 16), outline=(255, 50, 50), width=4)
        d.line((px - 28, py, px + 28, py), fill=(255, 50, 50), width=3)
        d.line((px, py - 28, px, py + 28), fill=(255, 50, 50), width=3)
    elif choice != '-':
        label = choice.upper()
        tw = d.textlength(label, font=F_BIG)
        d.rectangle((FW / 2 - tw / 2 - 12, 12, FW / 2 + tw / 2 + 12, 56), fill=(0, 0, 0, 150))
        d.text((FW / 2 - tw / 2, 16), label, font=F_BIG, fill=(120, 200, 255))


if __name__ == '__main__':
    main()
