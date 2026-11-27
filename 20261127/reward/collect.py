"""Collect (frame, reader value) at every decision point of one game.

Runs from the dataset root (GGA_ROOT) with the local readers installed. The
agent is the local random agent, which replies at once, so a record is written
every grid point (0.2 s). The reading is taken right after the observation is
handed out, so it can trail the frame by the time get_score takes.

out/<game>/frames/NNNN.jpg and out/<game>/log.jsonl: step, frame, elapsed_s,
state, value, read_elapsed_s.
"""
import argparse, json, os, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--game", required=True)
ap.add_argument("--minutes", type=float, default=3)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

root = Path(os.environ.get("GGA_ROOT", "/workspace/gga"))
sys.path[:0] = [str(root), str(root / "local_agents")]
os.environ.setdefault("GGA_HEADLESS", "1")
os.environ["GGA_RANDOM_SEED"] = str(args.seed)
from gga.game import Game          # noqa: E402
from random_agent import Agent     # noqa: E402

out = Path(args.out) / args.game
(out / "frames").mkdir(parents=True, exist_ok=True)
game = Game(args.game)
game.initialize({"minutes": args.minutes})
tools = game.tools()
agent = Agent()
step = 0
with (out / "log.jsonl").open("w") as log:
    while not game.is_terminal():
        obs = game.get_observation()
        game.get_score()
        rd = game.reading or {}
        (out / "frames" / f"{step:04d}.jpg").write_bytes(obs.image)
        log.write(json.dumps({"step": step, "frame": obs.frame, "elapsed_s": obs.elapsed_s,
                              "state": rd.get("state"), "value": rd.get("value"),
                              "read_elapsed_s": game.elapsed_s}) + "\n")
        action = agent.step(obs, tools)
        game.handle_tool(action.tool, action.params)
        step += 1
game.stop()
print(json.dumps({"game": args.game, "steps": step, "best": game.best_value}))
