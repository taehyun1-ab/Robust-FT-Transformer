"""Execute the statistics stage in an isolated process."""

import runpy

if __name__ == "__main__":
    runpy.run_module("src.statistics", run_name="__main__")
