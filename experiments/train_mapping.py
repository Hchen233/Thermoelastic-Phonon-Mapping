"""Paper-facing alias for the validated 13-class mapper training entry point."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_marmousi13 import main


if __name__ == "__main__":
    main()
