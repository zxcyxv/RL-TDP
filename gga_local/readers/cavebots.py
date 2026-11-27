"""Cavebots (Go 1.20.8 WASM, Ebitengine): survival seconds of the current battle.

Score as the organizer defines it (games.json reference_provenance):
seconds = worldState.creepBaseLevel / worldState.creepsEvolutionRate, and a won
battle reads 600.

The build has no wasm name section; locations come from the Go runtime's own
metadata in the data segments (pclntab and reflect type data), read once and
fixed here for the pinned sha256:

- function battle.(*worldState).Init is pclntab entry 7190, which is wasm
  defined-function 7190 (25 imports precede it; entry PC = (4096 + index) << 16)
- battle.worldState field offsets: width 0, height 8 (float64), results 240
  (*Results), creepBaseLevel 360, creepsEvolutionRate 376 (float64)
- battle.Results: Victory (bool) 0, Duration (int64 ns) 24

Patch: at the start of a fresh call (PC_B == 0) of worldState.Init, store the
receiver (8(SP); SP is wasm global 0) at linear-memory address 0xF00, inside
the never-used first page. No import is added, so function indices and the
table are unchanged. The JS reader takes the pointer from there and zeroes the
slot, so every battle's Init is seen even when the allocator reuses an address.

A battle's struct can be freed after it ends. The reader snapshots width,
height and the evolution rate when a battle is first seen; once any changes the
battle is treated as over and its last value is kept.
"""
from __future__ import annotations

from ..state import Hook, Reader, reader_js

WORLD_INIT = 7190
SLOT = 0xF00


def _leb(b: bytes, i: int) -> tuple[int, int]:
    r = s = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 0x7F) << s
        s += 7
        if x < 0x80:
            return r, i


def _uleb(n: int) -> bytes:
    out = bytearray()
    while True:
        x = n & 0x7F
        n >>= 7
        if n:
            out.append(x | 0x80)
        else:
            out.append(x)
            return bytes(out)


def _sleb(n: int) -> bytes:
    out = bytearray()
    while True:
        x = n & 0x7F
        n >>= 7
        if (n == 0 and not x & 0x40) or (n == -1 and x & 0x40):
            out.append(x)
            return bytes(out)
        out.append(x | 0x80)


# if (PC_B == 0) { mem64[SLOT] = mem64[SP + 8] }
STUB = (b"\x20\x00\x45\x04\x40"          # local.get 0; i32.eqz; if
        + b"\x41" + _sleb(SLOT)          # i32.const SLOT
        + b"\x23\x00"                    # global.get 0 (SP)
        + b"\x29\x03\x08"                # i64.load align=8 offset=8
        + b"\x37\x03\x00"                # i64.store align=8 offset=0
        + b"\x0b")                       # end


def patch_wasm(wasm: bytes) -> bytes:
    i = 8
    while i < len(wasm):
        sid = wasm[i]
        size, body_start = _leb(wasm, i + 1)
        end = body_start + size
        if sid == 10:
            count, j = _leb(wasm, body_start)
            bodies = bytearray(_uleb(count))
            for k in range(count):
                sz, b0 = _leb(wasm, j)
                body = wasm[b0:b0 + sz]
                if k == WORLD_INIT:
                    groups, p = _leb(body, 0)
                    for _ in range(groups):
                        _, p = _leb(body, p)
                        p += 1                      # value type
                    if body[p:p + 2] != b"\x23\x00":
                        raise ValueError("worldState.Init does not start with global.get SP")
                    body = body[:p] + STUB + body[p:]
                bodies += _uleb(len(body)) + body
                j = b0 + sz
            return wasm[:i] + b"\x0a" + _uleb(len(bodies)) + bytes(bodies) + wasm[end:]
        i = end
    raise ValueError("no code section")


READ_BODY = f"""
const R = globalThis.__ggaCb || (globalThis.__ggaCb = {{base:0, snap:null, last:0, played:false, done:false, victory:false}});
if (typeof go === 'undefined' || !go._inst) return {{state:'loading', value:0}};
const dv = new DataView(go._inst.exports.mem.buffer);
const fresh = Number(dv.getBigUint64({SLOT}, true));
if (fresh) {{
  dv.setBigUint64({SLOT}, 0n, true);
  Object.assign(R, {{base:fresh, snap:null, last:0, done:false, victory:false}});
}}
const p = R.base;
if (!p) return {{state:'menu', value:0}};
if (!R.done) {{
  const w = dv.getFloat64(p, true), h = dv.getFloat64(p + 8, true);
  const level = dv.getFloat64(p + 360, true), rate = dv.getFloat64(p + 376, true);
  if (!R.snap) {{
    if (rate > 0 && w > 0 && h > 0) {{ R.snap = {{w, h, rate}}; R.played = true; }}
    else return {{state: R.played ? 'terminal' : 'setup', value: R.played ? R.last : 0}};
  }}
  const s = R.snap;
  if (w !== s.w || h !== s.h || rate !== s.rate || !(level >= 0)) R.done = true;
  else {{
    R.last = level / rate;
    const res = Number(dv.getBigUint64(p + 240, true));
    if (res && dv.getUint8(res) === 1) {{ R.victory = true; R.done = true; R.last = 600; }}
    R.results = res ? {{victory: dv.getUint8(res) === 1, duration_s: Number(dv.getBigInt64(res + 24, true)) / 1e9}} : null;
  }}
}}
return {{state: R.done ? 'terminal' : 'playing', value: R.last,
        details: {{victory: R.victory, results: R.results || null}}}};
"""

READER = Reader(
    game="cavebots",
    hooks=(
        Hook("Strategy/cavebots/web_build/main.wasm",
             "f4b41f48dbe8b2b278db62e3baf2ef9cf39cf01282b35d2fddf9c1037243d21c",
             transform=patch_wasm),
        Hook("Strategy/cavebots/web_build/wasm_exec.js",
             "7efa2b8fb845dd968de426f85e618fb498cadf9ed81a362bc9fefb1663ddf0d2",
             append=reader_js(READ_BODY)),
    ),
    pins=(("Strategy/cavebots/web_build/index.html",
           "7988bc7e370b12973db3f32189d913614b046da7fd94c93d090fc46045d0f520"),),
)
