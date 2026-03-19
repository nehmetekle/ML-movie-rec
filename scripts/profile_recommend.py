import cProfile
import pstats
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.app import recommend


def run(n: int = 20) -> None:
    for _ in range(n):
        recommend(97, top_n=10)


if __name__ == "__main__":
    profiler = cProfile.Profile()
    profiler.enable()
    run()
    profiler.disable()

    stats = pstats.Stats(profiler).strip_dirs().sort_stats("cumtime")
    stats.print_stats(15)
