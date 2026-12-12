import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from seer.engine.pet import PetProfile  # noqa: E402
from seer.sim.battle import Battle  # noqa: E402
from seer.play.server import make_ai  # noqa: E402

RECORD = ROOT / "data" / "records" / "human" / "20261202_214958_580871.json"
TURNS = [int(x) for x in sys.argv[1:]] or [3, 15]


def load():
    d = json.loads(RECORD.read_text(encoding="utf-8"))
    mine = [PetProfile(**p) for p in d["my_team_profiles"]]
    theirs = [PetProfile(**p) for p in d["ai_team_profiles"]]
    return d, Battle.pvp(mine, theirs, seed=int(d["seed"]))


def show(b, label):
    for side, who in (("p1", "你"), ("p2", "AI")):
        pet = b._side(side)
        stages = {k: pet.stages.get(k) for k in ("atk", "def", "spa", "spd", "spe", "acc")}
        stages = {k: v for k, v in stages.items() if v}
        print(f"  {who}: {pet.profile.name} HP {pet.hp}/{pet.max_hp} 强化 {stages or '无'} 异常 {pet.status}")
    print(f"  回合 {label}")


def main():
    d, b = load()
    bot = make_ai("belief2n")
    for turn in d["turns"]:
        if turn["turn"] in TURNS:
            show(b, turn["turn"])
            decision = bot.policy(b, "p2", random.Random(turn["turn"]))
            print("  AI 的动作（概率从高到低）：")
            pairs = sorted(zip(decision["actions"], decision["strategy"]), key=lambda kv: -kv[1])
            for action, prob in pairs:
                if prob < 0.001:
                    continue
                text = action.get("move") or f"换人 slot {action.get('slot')}"
                print(f"    {prob:5.1%}  {text}")
            print(f"  局面估值 {decision.get('value', 0):+.2f}\n")
        b.apply(turn["actions"])


if __name__ == "__main__":
    main()
