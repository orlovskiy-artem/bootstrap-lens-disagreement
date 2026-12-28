"""Dependency-free regression tests for cache and cleanup safety."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import warnings

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("provenance", ROOT / "src/bayeslens/provenance.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


class ProvenanceTests(unittest.TestCase):
    def test_cache_resume_and_changed_input_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp) / 'cache'
            identity = {'model': 'm', 'lens': 'sha-one', 'windows': 'tokens-one'}
            p.bind_cache(cache, identity)
            (cache / 'part.npz').write_bytes(b'kept')
            p.bind_cache(cache, identity)
            for field in identity:
                changed = dict(identity, **{field: 'changed'})
                with self.assertRaises(ValueError):
                    p.bind_cache(cache, changed)
            self.assertEqual((cache / 'part.npz').read_bytes(), b'kept')
            self.assertEqual(json.loads((cache/'cache-manifest.json').read_text())['identity'], identity)

    def test_legacy_and_corrupt_manifest_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp)
            sentinel = cache/'chunk_000.json'
            sentinel.write_text('{"n": 1}')
            with self.assertRaises(ValueError): p.bind_cache(cache, {'seed': 0})
            self.assertFalse((cache/'cache-manifest.json').exists())
            (cache/'cache-manifest.json').write_text('{')
            with self.assertRaises(ValueError): p.bind_cache(cache, {'seed': 0})
            self.assertTrue(sentinel.exists())

    def test_owned_scratch_keeps_parent_and_sibling(self):
        with tempfile.TemporaryDirectory() as temp:
            parent=Path(temp); sentinel=parent/'important.txt'; sentinel.write_text('preserve')
            child,token=p.create_owned_scratch(parent)
            (child/'chunk.dat').write_text('temporary')
            with self.assertRaises(ValueError): p.remove_owned_scratch(child,'wrong')
            self.assertTrue(child.exists())
            with self.assertRaises(ValueError): p.remove_owned_scratch(parent,token)
            p.remove_owned_scratch(child,token)
            self.assertFalse(child.exists()); self.assertEqual(sentinel.read_text(),'preserve')

    def test_scratch_symlink_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            child,token=p.create_owned_scratch(temp)
            link=Path(temp)/'bayeslens-a4-symlink';link.symlink_to(child,target_is_directory=True)
            with self.assertRaises(ValueError): p.remove_owned_scratch(link,token)
            self.assertTrue(child.exists())
            p.remove_owned_scratch(child,token)

    def test_immutable_revision_and_lens_compatibility(self):
        revision=p.pinned_revision('EleutherAI/pythia-410m')
        self.assertEqual(len(revision),40)
        with self.assertRaises(ValueError):p.pinned_revision('other-model')
        with self.assertRaises(ValueError):p.pinned_revision('other-model','main')
        p.validate_lens_revision({'model':'m','revision':revision},'m',revision)
        with self.assertRaises(ValueError):p.validate_lens_revision({'model':'m','revision':'a'*40},'m',revision)
        with self.assertRaises(ValueError):p.validate_lens_revision({'model':'different'},'m',revision)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');p.validate_lens_revision({'model':'m'},'m',revision)
        self.assertEqual(len(caught),1)

    def test_file_and_tree_fingerprints_change(self):
        with tempfile.TemporaryDirectory() as temp:
            f=Path(temp)/'code.py';f.write_text('one')
            before=p.tree_sha256(temp);hash_before=p.file_sha256(f)
            f.write_text('two')
            self.assertNotEqual(before,p.tree_sha256(temp));self.assertNotEqual(hash_before,p.file_sha256(f))

    def test_entry_points_have_revision_on_all_model_loads(self):
        names=json.loads((ROOT/'tests/historical-docstring-hashes.json').read_text())
        for name in names:
            source=ROOT/'experiments'/name
            tree=ast.parse(source.read_text())
            for node in ast.walk(tree):
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='from_pretrained':
                    self.assertIn('revision',[k.arg for k in node.keywords],str(source))

    def test_historical_docstrings_unchanged(self):
        expected=json.loads((ROOT/'tests/historical-docstring-hashes.json').read_text())
        for name in expected:
            source=ROOT/'experiments'/name
            actual=hashlib.sha256((ast.get_docstring(ast.parse(source.read_text())) or '').encode()).hexdigest()
            self.assertEqual(actual,expected[source.name],source.name)


if __name__=='__main__':unittest.main()
