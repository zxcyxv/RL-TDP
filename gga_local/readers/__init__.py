"""Local score readers for the four published games.

The organizer's readers are withheld from the participant dataset; these are
our own, written from each game's code, so local runs report a score. Each one
reads the game's own score variable (never pixels), pinned to the bundle sha256.

States: menu before the first run starts, playing during a run, terminal after
a run ends (the value stays at that run's score until the next run resets it).
The harness keeps the best value over the episode (aggregation "max").
"""
from ..state import Hook, Reader, reader_js
from .cavebots import READER as _CAVEBOTS

# Off Line: `score` counts ticks on the line; the HUD shows floor(score / 10).
# g.state is the Ga state function: play / reset during a run, end after it.
_OFF_LINE = reader_js(
    "if (typeof g === 'undefined' || !g || typeof score !== 'number')"
    " return {state:'loading', value:0};"
    "const s = g.state;"
    "const state = (s === play || s === reset) ? 'playing' : (s === end ? 'terminal' : 'menu');"
    "return {state, value:Math.floor(score / 10), details:{ticks_on_line:score}};"
)

# Asteroid Capitalist: module object x = {score}; x.score += bounty on every kill
# (HUD "$ " + x.score). x.world exists from GAME.STARTED to GAME.ENDED.
_ASTEROID_ANCHOR = "var x={score:0};"
_ASTEROID = reader_js(
    "if (x.world) globalThis.__ggaAcPlayed = true;"
    "const state = x.world ? 'playing' : (globalThis.__ggaAcPlayed ? 'terminal' : 'menu');"
    # local analysis: player and enemy positions in viewport pixels (game view 1920x1080 drawn at 1600x900)
    "const k = 1600 / 1920, ents = globalThis.__ggaAcEnts || [], pos = e => {"
    " try { const p = e.getPosition(); return [Math.round(p.x * k), Math.round(p.y * k)]; } catch (err) { return null; } };"
    "const pl = ents.find(e => e.type === 'player');"
    "const skip = new Set(['player', 'bullet', 'parallaxBackground', 'powerup']);"
    "const tex = e => { try { const sp = e.getSprite(); return sp ? String(sp.texture && sp.texture.key) + ':' + String(sp.frame && sp.frame.name) : 'nosprite'; } catch (err) { return 'err'; } };"
    "const en = ents.filter(e => !skip.has(e.type)).map(e => { const p = pos(e); return p && [p[0], p[1], String(e.type), tex(e)]; })"
    ".filter(Boolean).slice(0, 40);"
    "return {state, value:x.score, details:{player: pl ? pos(pl) : null, enemies: en}};"
)
# local analysis hook: expose the game's entity list
_ASTEROID_ENTS = ("addEntity:function(t){c.push(t),f.insert(t)}",
                  "addEntity:function(t){globalThis.__ggaAcEnts=c;c.push(t),f.insert(t)}")

# Blarglike: global.gmlplayer_score = floor x nutrients, updated after every move.
# obj_controller exists only in the game room (the title room has its own
# controller); the run ends when the battery (gmlplayer_health) reaches 0.
_BLARG_ANCHOR = "function gml_Object_obj_controller_Create_0(_inst,_other){"
_BLARG = reader_js(
    "if (typeof global === 'undefined' || !global || !globalThis.__ggaBlargInGame)"
    " return {state:'menu', value:0};"
    "const v = global.gmlplayer_score, hp = global.gmlplayer_health;"
    "if (typeof v !== 'number') return {state:'loading', value:0};"
    "return {state: hp <= 0 ? 'terminal' : 'playing', value:v,"
    " details:{floor:global.gmlplayer_floor, nutrients:global.gmlplayer_nutrients, battery:hp}};"
)

READERS: dict = {
    "off_line": Reader(
        game="off_line",
        hooks=(Hook("Racing/off-line/web_build/src/js/script.js",
                    "9a5bdb2ef5087c8f4d6561299d996147952642ac4634053018e41733282cce30",
                    append=_OFF_LINE),),
    ),
    "asteroid_capitalist": Reader(
        game="asteroid_capitalist",
        hooks=(Hook("Action/asteroid-capitalist/web_build/dist/app.js",
                    "9e2953a511d63e12c5d0171b58750d8dce6f6f8660d184d558fbcfb80057fefb",
                    replace=((_ASTEROID_ANCHOR, _ASTEROID_ANCHOR + _ASTEROID), _ASTEROID_ENTS)),),
    ),
    "blarglike": Reader(
        game="blarglike",
        hooks=(Hook("Adventure/blarglike/web_build/html5game/Blarglike.js",
                    "99b7a2a6ed3fca7d63fd2b5b0fc235f1ffc8fa9362e118f80bc230706bd15a17",
                    replace=((_BLARG_ANCHOR, _BLARG_ANCHOR + "globalThis.__ggaBlargInGame=true;"),),
                    append=_BLARG),),
    ),
    "cavebots": _CAVEBOTS,
}
