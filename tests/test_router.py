import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from router import heuristic, difficulty, unanimous, priced, add
from phase2_common import inputs, load_tasks, ROOT, select_tasks, CATEGORIES, fingerprint


class RouterTests(unittest.TestCase):
    def test_public_only_heuristic(self):
        for task in load_tasks():
            public = {k:v for k,v in task.items() if k not in ('answer','reference','hidden_tests','difficulty')}
            self.assertEqual(heuristic(task), heuristic(public))

    def test_ratings_and_consistency(self):
        self.assertEqual(difficulty('<think>hmm</think>7'), 7)
        for text in ('11','0','Difficulty: 8',''):
            self.assertIsNone(difficulty(text))
        self.assertTrue(unanimous(['Answer: 2', 'Answer: 2.0', 'Answer: 2']))
        self.assertFalse(unanimous(['Answer: 2', 'Answer: 3', 'Answer: 2']))
        self.assertFalse(unanimous(['?', '?', '?']))

    def test_cost_accounting(self):
        prices = {'cheap': {'input': 1, 'output': 2}}
        record = {'latency_s': 3, 'prompt_tokens': 10, 'completion_tokens': 5}
        self.assertEqual(priced(record,'cheap',prices), (3,15,20/1e6))
        self.assertEqual(add((1,2,3),(4,5,6)), (5,7,9))
        with self.assertRaises(ValueError):
            priced({**record,'prompt_tokens':None},'cheap',prices)

    def test_full_rejects_partial_smoke_accepts(self):
        # Copy only metadata into an isolated workspace fixture; never alter original inputs.
        with tempfile.TemporaryDirectory(dir=ROOT / 'results') as tmp:
            paths = {}
            for model in ('cheap','strong'):
                dest = Path(tmp)/model
                dest.mkdir()
                suite = select_tasks(load_tasks(), list(CATEGORIES), None)
                manifest = {'complete': False, 'run_id': 'fixture', 'expected_rows': 60,
                    'config': {'model': model, 'temperature': 0, 'repeats': 1,
                               'task_ids': [t['id'] for t in suite], 'suite_hash': fingerprint(suite)}}
                (dest/'manifest.json').write_text(json.dumps(manifest))
                rows = [{'id': suite[0]['id'], 'temperature': 0, 'repeat': 0,
                         'model': model, 'run_id': 'fixture'}]
                (dest/'results.json').write_text(json.dumps(rows))
                paths[model+'_input'] = dest
            args = argparse.Namespace(**paths, limit=None)
            with self.assertRaisesRegex(ValueError, 'Full mode requires'):
                inputs(args)
            args.limit = 2
            tasks, _, _ = inputs(args)
            self.assertEqual(len(tasks), 1)


if __name__ == '__main__':
    unittest.main()

class CacheGuardTests(unittest.TestCase):
    def test_missing_cache_blocks_before_inference(self):
        from router import require_cached
        from unittest.mock import Mock
        backend = Mock(base_url='http://unused', model='fixture', entries={})
        original = backend.complete
        with self.assertRaises(SystemExit):
            require_cached(backend, load_tasks()[:1])
        original.assert_not_called()

    def test_cached_guard_rejects_unplanned_request(self):
        from router import require_cached
        from unittest.mock import Mock
        backend = Mock(base_url='http://unused', model='fixture', entries={})
        original = backend.complete
        self.assertEqual(require_cached(backend, []), 0)
        with self.assertRaisesRegex(RuntimeError, 'Cache miss blocked'):
            backend.complete([], {})
        original.assert_not_called()
