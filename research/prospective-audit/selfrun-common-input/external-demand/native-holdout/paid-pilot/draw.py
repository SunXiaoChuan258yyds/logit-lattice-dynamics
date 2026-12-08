"""Draw each registered simple random sample exactly once, with operating-system randomness."""
import json
from pathlib import Path
from secrets import SystemRandom

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    with (HERE / "order.json").open("x", encoding="ascii") as out:
        rng = SystemRandom()
        sample = {label: rng.sample(range(n), 256) for label,n in
                  (("devvexus", 128*255), ("ttindall", 100*255))}
        json.dump(sample, out, indent=1)
        out.write("\n")
