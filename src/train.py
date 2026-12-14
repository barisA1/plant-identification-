"""Klasik, Derin+ML ve Hibrit bitki tanıma modellerini eğitir ve tüm raporları üretir."""

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate_all import main as run_full_training_and_evaluation


def main() -> None:
    run_full_training_and_evaluation()


if __name__ == "__main__":
    main()
