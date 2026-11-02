"""Read-only pinned-source audit; no JAX/TPU imports or checkpoint access.

Reports what the saved payload does, not numerical model correctness.
"""
import ast
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'maxtext-cc79eb8b0172849875f9dd767946113dc9c40d28.tar.gz'
MEMBER = 'src/maxtext/integration/vllm/maxtext_vllm_rollout.py'


def audit():
    with tarfile.open(ARCHIVE, 'r:gz') as archive:
        source = archive.extractfile(MEMBER).read()
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'MaxTextVllmSampler')
    update = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == 'update_params')
    calls = [ast.unparse(n.func) for n in ast.walk(update) if isinstance(n, ast.Call)]
    gates = [ast.unparse(n.test) for n in ast.walk(update) if isinstance(n, ast.If)]
    return {
        'source': MEMBER,
        'source_sha256': hashlib.sha256(source).hexdigest(),
        'update_line': update.lineno,
        'update_calls': calls,
        'update_conditions': gates,
        'explicit_converter_call': any(c.endswith('.convert') for c in calls),
        'unroll_gated_on_absent_converter': 'self._converter is None' in gates,
        'numerical_parity_verified': False,
        'scope': 'saved payload source, not a live model test',
    }


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2, sort_keys=True))
