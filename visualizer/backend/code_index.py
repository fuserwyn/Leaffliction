"""Source of a project function, for the code panel of the tour."""
import ast
import os

from .utils import ROOT


class CodeIndex:
    ALLOWED_DIRS = ("leaffliction", os.path.join("visualizer", "backend"))

    def resolve(self, path):
        full = os.path.realpath(os.path.join(ROOT, path))
        rel = os.path.relpath(full, ROOT)
        top_level = os.sep not in rel
        in_dir = any(rel.startswith(d + os.sep) for d in self.ALLOWED_DIRS)
        if not rel.endswith(".py") or not (top_level or in_dir):
            raise ValueError(f"not a project source file: {path}")
        if not os.path.isfile(full):
            raise ValueError(f"no such file: {path}")
        return full, rel

    @staticmethod
    def find(tree, qualname):
        nodes, found = tree.body, None
        for part in qualname.split("."):
            found = next((n for n in nodes if isinstance(
                n, (ast.ClassDef, ast.FunctionDef)) and n.name == part),
                None)
            if found is None:
                raise ValueError(f"{qualname} not found")
            nodes = found.body
        return found

    def lookup(self, ref):
        path, _, qualname = ref.partition(":")
        full, rel = self.resolve(path)
        with open(full, encoding="utf-8") as f:
            source = f.read()
        lines = source.splitlines()
        if qualname:
            node = self.find(ast.parse(source), qualname)
            start = (node.decorator_list[0].lineno if node.decorator_list
                     else node.lineno)
            end = node.end_lineno
        else:
            start, end = 1, len(lines)
        return {"path": rel, "qualname": qualname, "start": start,
                "end": end, "lines": lines}
