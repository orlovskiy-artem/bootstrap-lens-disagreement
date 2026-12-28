"""Workflow checks: collection completeness, tamper detection and isolated outputs."""
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import reproduce as workflow
from tools import run_tests as runner


class CollectionTests(unittest.TestCase):
    def test_collects_functions_and_test_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test_collection_fixture.py'
            path.write_text('import unittest\nclass Case(unittest.TestCase):\n'
                            '    def test_case(self): self.assertTrue(True)\n'
                            'def test_function(): assert 1 + 1 == 2\n')
            suite = runner.collect(Path(directory))
            self.assertEqual(suite.countTestCases(), 2)
            self.assertTrue(unittest.TextTestRunner(stream=io.StringIO()).run(suite).wasSuccessful())

    def test_import_failure_remains_a_failing_check(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'test_broken_import_fixture.py').write_text("raise RuntimeError('broken import')\n")
            suite = runner.collect(Path(directory))
            result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
            self.assertFalse(result.wasSuccessful())
            self.assertEqual(len(result.errors), 1)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo, self.inputs = self.root / 'repo', self.root / 'inputs'
        self.repo.mkdir()
        source = self.repo / 'src/science.py'
        source.parent.mkdir()
        source.write_text('VALUE = 42\n')
        self.input_path = self.inputs / 'results/phaseA/input.bin'
        self.input_path.parent.mkdir(parents=True)
        self.input_path.write_bytes(b'original measurements')
        inputs = {'results/phaseA/input.bin': workflow.sha(self.input_path)}
        file = self.repo / 'revision_checks/inputs.json'
        file.parent.mkdir()
        file.write_text(json.dumps(inputs))
        self.baseline = self.repo / 'reproduction/baseline/validation/verified.json'
        self.baseline.parent.mkdir(parents=True)
        self.baseline.write_text('{"matched_scalars": 255}\n')
        self.manifest = {'schema': 1, 'name': 'fixture', 'baseline_code_commit': 'fixture',
            'inputs_manifest': 'revision_checks/inputs.json',
            'sources': {name: workflow.sha(self.repo / name) for name in
                        ['src/science.py', 'revision_checks/inputs.json']},
            'artifacts': {'validation/verified.json': workflow.sha(self.baseline)}}
        (self.repo / 'reproduction/manifest.json').write_text(json.dumps(self.manifest))
        patcher = patch.object(workflow.importlib.util, 'find_spec', return_value=object())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_valid_preflight_writes_nothing(self):
        before = sorted(str(p) for p in self.root.rglob('*'))
        manifest, inputs = workflow.preflight(self.repo, self.inputs)
        self.assertEqual(manifest, self.manifest)
        self.assertEqual(len(inputs), 1)
        self.assertEqual(before, sorted(str(p) for p in self.root.rglob('*')))

    def test_modified_input_is_rejected(self):
        self.input_path.write_bytes(b'different measurements')
        with self.assertRaisesRegex(workflow.WorkflowError, 'Changed saved input'):
            workflow.preflight(self.repo, self.inputs)

    def test_missing_inputs_and_evidence_are_reported_together(self):
        self.input_path.unlink()
        self.baseline.unlink()
        with self.assertRaises(workflow.WorkflowError) as error:
            workflow.preflight(self.repo, self.inputs)
        self.assertIn('Missing saved input', str(error.exception))
        self.assertIn('Missing baseline artifact', str(error.exception))

    def test_changed_scientific_source_is_rejected(self):
        (self.repo / 'src/science.py').write_text('VALUE = 43\n')
        with self.assertRaisesRegex(workflow.WorkflowError, 'Changed scientific source'):
            workflow.preflight(self.repo, self.inputs)

    def test_workspace_copies_inputs_and_preserves_the_original(self):
        manifest, inputs = workflow.preflight(self.repo, self.inputs)
        stage = workflow.make_workspace(self.repo, self.inputs, self.root / 'run', manifest, inputs, 'verify')
        copied = stage / 'results/phaseA/input.bin'
        self.assertFalse(copied.is_symlink())
        copied.chmod(0o644)
        copied.write_bytes(b'run-local change')
        self.assertEqual(self.input_path.read_bytes(), b'original measurements')

    def test_existing_output_is_never_overwritten(self):
        output = self.root / 'existing'
        output.mkdir()
        sentinel = output / 'keep.txt'
        sentinel.write_text('preserve')
        manifest, inputs = workflow.preflight(self.repo, self.inputs)
        with self.assertRaisesRegex(workflow.WorkflowError, 'already exists'):
            workflow.make_workspace(self.repo, self.inputs, output, manifest, inputs, 'verify')
        self.assertEqual(sentinel.read_text(), 'preserve')

    def test_protected_input_directory_cannot_hold_run_output(self):
        manifest, inputs = workflow.preflight(self.repo, self.inputs)
        with self.assertRaises(workflow.WorkflowError):
            workflow.make_workspace(self.repo, self.inputs, self.inputs / 'results/new-run',
                                    manifest, inputs, 'verify')

    def test_failed_subprocess_produces_a_failed_report(self):
        output = self.root / 'failed-run'
        with patch.object(workflow.subprocess, 'run', return_value=SimpleNamespace(returncode=3)), \
                patch('sys.stdout', new_callable=io.StringIO):
            with self.assertRaisesRegex(workflow.WorkflowError, 'failed with exit 3'):
                workflow.execute(self.repo, self.inputs, output, 'verify')
        report = json.loads((output / 'run-report.json').read_text())
        self.assertEqual(report['status'], 'failed')
        self.assertEqual(self.input_path.read_bytes(), b'original measurements')

    def test_numeric_drift_and_label_changes_fail(self):
        workflow.same_values({'gain': 0.05}, {'gain': 0.05 + 1e-12})
        with self.assertRaises(workflow.WorkflowError):
            workflow.same_values({'gain': 0.06}, {'gain': 0.05})
        with self.assertRaises(workflow.WorkflowError):
            workflow.same_values(False, 0)

    def test_undefined_correlations_must_match_in_position(self):
        workflow.same_values([float('nan')], [float('nan')])
        with self.assertRaises(workflow.WorkflowError):
            workflow.same_values([0.0], [float('nan')])

    def test_unsafe_or_publication_manifest_paths_are_rejected(self):
        for name in ['.', '../input', '/absolute', './paper-soi/manuscript.docx',
                     'publication-details/list.csv', 'docs/venue-search/report.md']:
            with self.subTest(name=name), self.assertRaises(workflow.WorkflowError):
                workflow.relative(name)
