"""Convenience script to run inference. Usage: python scripts/run_inference.py [audio.wav]."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference import main

if __name__ == "__main__":
    main()
