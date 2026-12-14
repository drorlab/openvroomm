"""Loader for tests/tolerances.toml, the one file that holds every pass/fail tolerance of the suite.

    import tolerances
    TOL = tolerances.load("edge_cases")          # the table of one test (named as in tests/run.py)
    TOL["enumeration"]["force"]                  # a missing table, entry or field raises KeyError: there are no defaults

Scripts put tests/ on sys.path themselves (they run as plain scripts from their own directory).
"""
import os
import tomllib

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tolerances.toml")


def load(table):
    """The entries of [table]; raises KeyError if the table does not exist."""
    with open(PATH, "rb") as f:
        return tomllib.load(f)[table]
