"""Top-level entry point when executing `python -m photo_to_3d`."""

import sys

from photo_to_3d.cli.main import main

if __name__ == "__main__":
    sys.exit(main())
