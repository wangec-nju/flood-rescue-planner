"""Synthetic full-pixel evaluator regression tests; never reads actual validation labels.

Uses actual protocol/split geometry only, with a temporary cache and 2x2 synthetic
valid domains. ROOT is monkeypatched so real arrays/results are never opened.
"""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import evaluate_search_full as evaluator
from search_protocol_checker import ROOT as ACTUAL_ROOT, geometry_folds, sha

BASE = 'tree-l15-raw-pooled-n1@100'
CHALLENGER = 'tree-l63-raw-pooled-n1@100'


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


class FullFixture:
    def __init__(self, root):
        self.root = Path(root)
        pp = ACTUAL_ROOT/'search_protocol.json'
        (self.root/'search_protocol.json').write_bytes(pp.read_bytes())
        self.p = json.loads(pp.read_text())
        source_path = ACTUAL_ROOT/self.p['source_split']
        destination = self.root/self.p['source_split']
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source_path.read_bytes())
        source = json.loads(source_path.read_text())
        folds = geometry_folds(source)
        self.entries = [{**r, 'fold': folds[r['id']]} for r in source['tiles'] if r['split'] == 'val']
        self.cache = self.root/self.p['cache_dir']
        self.cache.mkdir(parents=True)
        self.mp = self.cache/'manifest.json'
        self.model_ids = (BASE, CHALLENGER)
        self.bank_path = self.root/'bank.json'
        self.selection_path = self.root/'selection.json'
        self.index_path = self.root/'index.json'
        self.outputs = 0
        self.helper_names = ('predict_search_full.py', 'benchmark_core.py', 'structure_models.py',
                             'search_neural_models.py', 'run_search_neural.py', 'prepare_search_cache.py',
                             'search_selection.py', 'evaluate_search_full.py')
        (self.root/'tools').mkdir()
        for name in self.helper_names:
            (self.root/'tools'/name).write_bytes((ACTUAL_ROOT/'tools'/name).read_bytes())
        self.helper_hashes = {name: sha(self.root/'tools'/name) for name in self.helper_names[:6]}
        self.manifest = dict(protocol_sha256=sha(self.root/'search_protocol.json'),
                             source_split_sha256=sha(destination), dev_tiles=self.entries, files={})
        for row in self.entries:
            self.write_tile(row, flipped=False)
        dump(self.mp, self.manifest)
        # One tiny sample stub serves metadata-only synthetic sealing. No real
        # scoring-bank samples are read, and no model is trained by this fixture.
        stub = self.root/'sample-stub.npy'
        np.save(stub, np.zeros((1, 1), dtype=np.float32))
        scores = {}
        for family in ('tree', 'neural'):
            for cfg in self.p[family]['configurations']:
                for checkpoint in cfg['checkpoints']:
                    ident = f'{cfg["id"]}@{checkpoint}'
                    scores[ident] = dict(path='sample-stub.npy', sha256=sha(stub), complexity=1 if ident == BASE else 2,
                        family='tree' if family == 'tree' else 'neural_ensemble', config_id=cfg['id'], checkpoint=checkpoint)
        self.bank = dict(status='sealed', scope='complete_base_bank', scores=scores,
            expected_candidate_ids=sorted(scores), admissions={str(k): [] for k in (0, 1, 2, 'final')}, sources={})
        self.selection = dict(status='complete', scope='inner-selection-only', bank_scope='complete_base_bank',
                              outer_metrics_emitted=False, branches={})
        for branch in ('0', '1', '2', 'final'):
            finalists = [BASE+'/global', CHALLENGER+'/regional']
            ranking = [dict(candidate_id=c, model_id=c.rsplit('/', 1)[0], policy=c.rsplit('/', 1)[1], feasible=True)
                       for c in finalists]
            self.selection['branches'][branch] = dict(branch=branch,
                admission_proposals=dict(full_pixel_finalists=finalists), ranking=ranking)
        self.index = dict(status='complete', models={}, branch_admissions={b: sorted(v['admission_proposals']['full_pixel_finalists'])
                          for b, v in self.selection['branches'].items()})
        for model_id in self.model_ids:
            path = self.root/'full'/model_id/'scores.npy'
            path.parent.mkdir(parents=True)
            array = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(146, 256, 256))
            array[:] = np.nan
            values = [.9, .6, .4, .1] if model_id == BASE else [.9, .1, .8, .2]
            array[:, 0, 0], array[:, 0, 1], array[:, 1, 0], array[:, 1, 1] = values
            array.flush()
            del array
            rp = path.parent/'receipt.json'
            self.index['models'][model_id] = dict(scores_path=str(path.relative_to(self.root)), scores_sha256=sha(path),
                receipt_path=str(rp.relative_to(self.root)), dependency_only=False)
        self.bind_all()

    def write_tile(self, row, flipped):
        valid = np.zeros((256, 256), dtype=bool)
        valid[:2, :2] = True
        y = np.zeros((256, 256), dtype=np.uint8)
        y[:2, :2] = [[1, 0], [1, 0]] if not flipped else [[0, 1], [0, 1]]
        area = np.ones((256, 256), dtype=np.float64)
        area[:2, :2] = [[2, 3], [5, 7]]
        path = self.cache/'devtiles'/f'{row["id"]}.npz'
        path.parent.mkdir(exist_ok=True)
        np.savez_compressed(path, y=y, valid=valid, input_mask=valid, area=area)
        self.manifest['files'][str(path.relative_to(self.cache))] = sha(path)

    def bind_all(self):
        dump(self.mp, self.manifest)
        ph, mh = sha(self.root/'search_protocol.json'), sha(self.mp)
        self.bank.update(protocol_sha256=ph, manifest_sha256=mh)
        dependencies = {}
        configs = {c['id']: c for c in self.p['tree']['configurations']}
        for model_id in self.model_ids:
            config_id = model_id.rsplit('@', 1)[0]
            folder = self.root/self.p['output_dir']/'tree'/config_id
            folder.mkdir(parents=True, exist_ok=True)
            model_path = folder/'pooled.txt'
            if not model_path.exists():
                model_path.write_text('Synthetic provenance artifact; never loaded as a model.\n')
            training_path = folder/'training.json'
            training = dict(status='trained', protocol_sha256=ph, manifest_sha256=mh,
                config=configs[config_id], models=dict(pooled=dict(file='pooled.txt', sha256=sha(model_path))))
            dump(training_path, training)
            tr = str(training_path.relative_to(self.root))
            mr = str(model_path.relative_to(self.root))
            self.bank['sources'][tr] = sha(training_path)
            dependencies[model_id] = {tr: sha(training_path), mr: sha(model_path)}
        dump(self.bank_path, self.bank)
        self.selection.update(protocol_sha256=ph, manifest_sha256=mh, sealed_bank=copy.deepcopy(self.bank),
                              sealed_bank_sha256=sha(self.bank_path))
        dump(self.selection_path, self.selection)
        self.index.update(protocol_sha256=ph, manifest_sha256=mh, bank_path=str(self.bank_path),
                          bank_sha256=sha(self.bank_path), selection_path=str(self.selection_path),
                          selection_sha256=sha(self.selection_path))
        for model_id, info in self.index['models'].items():
            binding = {k: self.index[k] for k in ('bank_sha256', 'selection_sha256', 'protocol_sha256', 'manifest_sha256')}
            binding.update(model_id=model_id, tile_ids=[r['id'] for r in self.entries], helper_hashes=self.helper_hashes,
                branch_admissions={b: [c for c in names if c.rsplit('/', 1)[0] == model_id]
                                   for b, names in self.index['branch_admissions'].items()},
                dependency_only=False, dependency_branches=['0', '1', '2', 'final'], model_dependencies=dependencies[model_id], domain='input_mask', threads=4)
            receipt = dict(status='complete', scores_sha256=info['scores_sha256'], binding=binding,
                shape=[146, 256, 256], dtype='float32', outside_input_mask='NaN', labels_read=False, metrics_computed=False)
            rp = self.root/info['receipt_path']
            dump(rp, receipt)
            info['receipt_sha256'] = sha(rp)
        dump(self.index_path, self.index)

    def execute(self):
        self.outputs += 1
        output = self.root/f'result-{self.outputs}.json'
        with patch.object(evaluator, 'ROOT', self.root), patch.object(evaluator.full_predict, 'ROOT', self.root), patch('sys.argv', ['evaluate_search_full', '--index', str(self.index_path), '--output', str(output)]), contextlib.redirect_stdout(io.StringIO()):
            evaluator.main()
        return json.loads(output.read_text()), output


class FullEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='search-full-synthetic-')
        self.addCleanup(self.temporary.cleanup)
        self.fixture = FullFixture(self.temporary.name)

    def test_positive_fixture_and_outer_flip_leave_own_choice_unchanged(self):
        first, first_path = self.fixture.execute()
        from verify_search_full import verify
        verified = verify(self.fixture.root, first_path)
        self.assertEqual(verified['verified_tiles'], 146)
        self.assertFalse(verified['final_all_development_model_evaluated'])
        tampered = copy.deepcopy(first)
        tampered['pooled_oof_selected']['west']['area_f1'] = .123456
        bad_path = self.fixture.root/'tampered-result.json'
        dump(bad_path, tampered)
        with self.assertRaisesRegex(ValueError, 'metric mismatch'):
            verify(self.fixture.root, bad_path)
        self.assertFalse(first['independent_test'])
        self.assertEqual(len(first['per_tile']), 146)
        self.assertEqual(first['decisions']['0']['choice']['candidate_id'], CHALLENGER+'/regional')
        own_decision = copy.deepcopy(first['decisions']['0'])
        for row in self.fixture.entries:
            if row['fold'] == 0:
                self.fixture.write_tile(row, flipped=True)
        self.fixture.bind_all()
        second, _ = self.fixture.execute()
        self.assertEqual(second['decisions']['0'], own_decision)
        self.assertNotEqual(first['outer_folds'][0]['selected'], second['outer_folds'][0]['selected'])

    def test_wrong_index_admission_rejected(self):
        self.fixture.index['branch_admissions']['0'] = [BASE+'/global']
        dump(self.fixture.index_path, self.fixture.index)
        with self.assertRaises((AssertionError, ValueError, KeyError)):
            self.fixture.execute()

    def test_wrong_receipt_binding_rejected(self):
        info = self.fixture.index['models'][CHALLENGER]
        rp = self.fixture.root/info['receipt_path']
        receipt = json.loads(rp.read_text())
        receipt['binding']['branch_admissions'].pop('0')
        dump(rp, receipt)
        info['receipt_sha256'] = sha(rp)
        dump(self.fixture.index_path, self.fixture.index)
        with self.assertRaises((AssertionError, ValueError, KeyError)):
            self.fixture.execute()

    def test_consistent_but_infeasible_finalist_rejected(self):
        # Rewrite every downstream digest, so rejection must come from semantic
        # admission rather than a stale hash or inconsistent index.
        for row in self.fixture.selection['branches']['0']['ranking']:
            if row['candidate_id'] == CHALLENGER+'/regional':
                row['feasible'] = False
        self.fixture.bind_all()
        with self.assertRaisesRegex(ValueError, 'finalist ranking identity'):
            self.fixture.execute()

    def test_consistent_cross_branch_extension_rejected(self):
        name = 'tree-ext-l511-raw-pooled-n1@1600'
        entry = copy.deepcopy(self.fixture.bank['scores'][BASE])
        entry.update(family='tree_extension', config_id=name.rsplit('@', 1)[0], checkpoint=1600)
        self.fixture.bank['scores'][name] = entry
        self.fixture.bank['expected_candidate_ids'].append(name)
        self.fixture.bank['admissions']['1'] = [name]
        candidate = name+'/global'
        decision = self.fixture.selection['branches']['0']
        decision['admission_proposals']['full_pixel_finalists'].append(candidate)
        decision['ranking'].append(dict(candidate_id=candidate, model_id=name, policy='global', feasible=True))
        self.fixture.index['branch_admissions']['0'].append(candidate)
        self.fixture.index['branch_admissions']['0'].sort()
        self.fixture.bind_all()
        with self.assertRaisesRegex(ValueError, 'cross-branch extension admission'):
            self.fixture.execute()

    def test_changed_model_dependency_rejected(self):
        path = self.fixture.root/self.fixture.p['output_dir']/'tree'/CHALLENGER.rsplit('@', 1)[0]/'pooled.txt'
        path.write_text('Changed synthetic model bytes after receipts were sealed.\n')
        with self.assertRaisesRegex(ValueError, 'tree model changed'):
            self.fixture.execute()

    def test_dependency_only_receipt_cannot_be_finalist(self):
        info = self.fixture.index['models'][CHALLENGER]
        rp = self.fixture.root/info['receipt_path']
        receipt = json.loads(rp.read_text())
        receipt['binding']['dependency_only'] = True
        dump(rp, receipt)
        info['receipt_sha256'] = sha(rp)
        dump(self.fixture.index_path, self.fixture.index)
        with self.assertRaises((AssertionError, ValueError, KeyError)):
            self.fixture.execute()


if __name__ == '__main__':
    unittest.main()
