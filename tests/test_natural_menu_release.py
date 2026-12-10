"""Smoke test the focused model-choice manuscript evidence."""
import runpy
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "examples/qwen_menu.py"


class QwenMenuReleaseTest(unittest.TestCase):
    def test_opening_example_replays(self):
        runpy.run_path(str(SCRIPT), run_name="__main__")


if __name__ == "__main__":
    unittest.main()
