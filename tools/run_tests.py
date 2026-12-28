"""Run unittest classes and the existing standalone numerical test functions."""
from __future__ import annotations

import argparse
import inspect
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FunctionCheck(unittest.FunctionTestCase):
    def id(self):
        return self._testFunc.__module__ + '.' + self._testFunc.__name__


def collect(test_dir: Path, pattern='test_*.py') -> unittest.TestSuite:
    """Keep discovery errors as failing tests and add module-owned free functions."""
    test_dir = test_dir.resolve()
    loader = unittest.TestLoader()
    suite = loader.discover(str(test_dir), pattern=pattern)
    for path in sorted(test_dir.glob(pattern)):
        module = sys.modules.get(path.stem)
        if module is None or not getattr(module, '__file__', None):
            continue
        if Path(module.__file__).resolve() != path.resolve():
            continue
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if name.startswith('test_') and function.__module__ == module.__name__:
                suite.addTest(FunctionCheck(function))
    return suite


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pattern', default='test_*.py')
    args = parser.parse_args(argv)
    for path in (ROOT, ROOT / 'src', ROOT / 'experiments'):
        sys.path.insert(0, str(path))
    suite = collect(ROOT / 'tests', args.pattern)
    count = suite.countTestCases()
    if not count:
        parser.error('No tests were collected.')
    print(f'Collected {count} checks, including standalone numerical functions.', flush=True)
    return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
