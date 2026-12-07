#!/usr/bin/env python3
"""Shim over campaign_toolkit.gen_index."""
import pathlib
import sys

from campaign_toolkit.gen_index import main

if __name__ == "__main__":
    sys.exit(main(root=pathlib.Path(__file__).resolve().parent.parent))
