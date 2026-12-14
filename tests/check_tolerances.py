"""Static check of tests/tolerances.toml against the test scripts (no GPU, no openmm needed).

  * every table is named after a test in tests/run.py, and every non-`why` field of every entry is read by that test;
  * every TOL[...][...] (or TOLERANCES[...][...]) reference in a test script exists in the TOML, and each script
    loads the table of its own run.py name;
  * every entry has a non-empty `why`.

usage: python tests/check_tolerances.py        exits nonzero on any problem
"""
import ast, os, sys, tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
VARS = {"TOL", "TOLERANCES"}


def run_tests():
    """name -> script path, read from the TESTS list of run.py without importing it."""
    tree = ast.parse(open(os.path.join(HERE, "run.py")).read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TESTS" for t in node.targets):
            return {e.elts[0].value: e.elts[2].value for e in node.value.elts}
    sys.exit("TESTS not found in run.py")


def refs_of(path):
    """(table loaded by the script, set of (entry, field) read through the table variable)."""
    tree = ast.parse(open(path).read())
    table, used = None, set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "load"
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "tolerances"):
            if table is not None or not (node.args and isinstance(node.args[0], ast.Constant)):
                sys.exit(f"{path}: expected exactly one tolerances.load('name')")
            table = node.args[0].value
        if isinstance(node, ast.Subscript):
            chain, outer = [], node
            while isinstance(outer, ast.Subscript) and isinstance(outer.slice, ast.Constant):
                chain.append(outer.slice.value); outer = outer.value
            if isinstance(outer, ast.Name) and outer.id in VARS:
                chain.reverse()
                if len(chain) != 1:        # TOL[entry] alone is the prefix of TOL[entry][field]: visited as its own node
                    used.add(tuple(chain))
    return table, used


def main():
    toml = tomllib.load(open(os.path.join(HERE, "tolerances.toml"), "rb"))
    tests = run_tests()
    problems, n_refs = [], 0
    for name, script in tests.items():
        table, used = refs_of(os.path.join(HERE, script))
        n_refs += len(used)
        if table is None:
            if name in toml:
                problems.append(f"{name}: table in the TOML but {script} never loads it")
            if used:
                problems.append(f"{script}: uses TOL but never loads a table")
            continue
        if table != name:
            problems.append(f"{script}: loads table '{table}', expected '{name}'")
        if table not in toml:
            problems.append(f"{script}: table '{table}' is not in tolerances.toml"); continue
        entries = toml[table]
        for ref in sorted(used):
            if len(ref) != 2 or ref[0] not in entries or ref[1] == "why" or ref[1] not in entries[ref[0]]:
                problems.append(f"{script}: TOL{''.join(f'[{k!r}]' for k in ref)} is not in [{table}]")
        for entry, fields in entries.items():
            if not str(fields.get("why", "")).strip():
                problems.append(f"[{table}] {entry}: missing why")
            for field in fields:
                if field != "why" and (entry, field) not in used:
                    problems.append(f"[{table}] {entry}.{field}: not used by {script}")
    for table in toml:
        if table not in tests:
            problems.append(f"[{table}]: no test of that name in run.py")
    n_entries = sum(len(v) for v in toml.values())
    n_values = sum(len(f) - 1 for v in toml.values() for f in v.values())
    print(f"{len(toml)} tables, {n_entries} entries, {n_values} values; {n_refs} distinct references in the tests")
    for p in problems:
        print("PROBLEM", p)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
