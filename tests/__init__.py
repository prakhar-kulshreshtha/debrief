"""The engine lives in plugins/debrief/runtime/, where the plugin ships it. Tests import it from there."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plugins", "debrief", "runtime"))
