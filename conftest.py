"""Let pytest import the `src` package by adding the project root to sys.path."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
