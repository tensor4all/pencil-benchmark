#!/usr/bin/env python3
"""Shim over campaign_toolkit.validate_run."""
import pathlib
import sys

from campaign_toolkit.validate_run import main

if __name__ == "__main__":
    sys.exit(main(root=pathlib.Path(__file__).resolve().parent.parent))
