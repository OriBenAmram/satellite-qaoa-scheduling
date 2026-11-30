import sys
import os

# Make src/ importable in all tests without per-file sys.path hacks
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
