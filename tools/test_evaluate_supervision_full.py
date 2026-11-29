"""Synthetic-only evaluation tests: tiny valid masks, no real dev labels/scores."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
from test_predict_supervision_full import fixture as full_fixture
from predict_supervision_full import plan, resources, sha, topological_models, BASELINE
from evaluate_supervision_full import (validate_index, index_binding, CountCollector,
    select_branch, evaluate_nested, digest_decisions, DiskTileReader)


def entries():
    return [dict(id=10000+i, fold=i%3, region='east' if i%2 == 0 else 'west', block=f'block-{i%3}-{i%2}-{i//12}') for i in range(146)]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def index_fixture(root):
    d = full_fixture(root)
    union = plan(d['bank'], d['selection'], d['p'], d['bank_hash'], d['binding'], d['ta'], d['na'])
    specs = {name: resources(entry, d['bank'], d['p'], d['f'], d['binding'], d['ta'], d['na'], root) for name, entry in union.items()}
    bp, sp = root/'banks/unified.json', root/'unified-selection.json'
    write_json(sp, d['selection'])
    helper = root/'tools/evaluation-fixture-helper.py'
    helper.write_text('synthetic-only helper')
    manifest = {'dev_tiles': entries(), 'files': {}}
    context = dict(root=root, p=d['p'], f=d['f'], bank=d['bank'], selection=d['selection'], binding=d['binding'],
                   parent_manifest=manifest, union=union, specs=specs, bank_path=bp, selection_path=sp,
                   bank_sha256=sha(bp), selection_sha256=sha(sp), helper_hashes={helper.name: sha(helper)})
    template = root/'synthetic-full.npy'
    arr = np.lib.format.open_memmap(template, mode='w+', dtype=np.float32, shape=(146, 256, 256))
    arr[:] = np.nan
    arr[:, 0, :4] = np.array([.2, .8, .3, .7], dtype=np.float32)
    arr.flush()
    del arr
    score_hash = sha(template)
    output = root/d['f']['output_dir']/'full-predictions'
    common = index_binding(context)
    index = {'status': 'complete', **common, 'branch_admissions': {b: sorted(v['admission_proposals']['full_pixel_finalists']) for b, v in d['selection']['branches'].items()}, 'models': {}}
    for model in topological_models(union):
        folder = output/model
        folder.mkdir(parents=True)
        score, rp = folder/'scores.npy', folder/'receipt.json'
        # All models may share synthetic numeric values; independent metadata is
        # still required. Hardlinks avoid multiplying the 146-tile fixture size.
        os.link(template, score)
        dep = dict(specs[model]['dependencies'])
        if specs[model]['kind'] == 'ensemble':
            for component in specs[model]['components']:
                member = index['models'][component['model_id']]
                dep[member['scores_path']] = member['scores_sha256']
                dep[member['receipt_path']] = member['receipt_sha256']
        receipt = {'status': 'complete', 'binding': {**common, 'model_id': model, 'model_dependencies': dep,
            **{key: union[model][key] for key in ('branch_admissions', 'dependency_branches', 'dependency_only')},
            'tile_ids': [r['id'] for r in manifest['dev_tiles']], 'domain': 'input_mask', 'threads': 4},
            'scores_sha256': score_hash, 'shape': [146, 256, 256], 'dtype': 'float32', 'outside_input_mask': 'NaN',
            'labels_read': False, 'area_read': False, 'metrics_computed': False}
        write_json(rp, receipt)
        index['models'][model] = {'scores_path': str(score.relative_to(root)), 'scores_sha256': score_hash,
            'receipt_path': str(rp.relative_to(root)), 'receipt_sha256': sha(rp), 'dependency_only': union[model]['dependency_only']}
    index_path = output/'index.json'
    write_json(index_path, index)
    cache = root/d['p']['cache_dir']
    (cache/'devtiles').mkdir(parents=True, exist_ok=True)
    mask = np.zeros((256, 256), dtype=bool)
    mask[0, :4] = True
    y = np.full((256, 256), 255, dtype=np.uint8)
    y[0, :4] = [0, 1, 0, 1]
    area = np.ones((256, 256), dtype=np.float64)
    for row in manifest['dev_tiles']:
        rel = f'devtiles/{row["id"]}.npz'
        np.savez_compressed(cache/rel, valid=mask, input_mask=mask, y=y, area=area)
        manifest['files'][rel] = sha(cache/rel)
    return context, index_path, index


class MemoryReader:
    def __init__(self, rows, baseline=BASELINE, flip_fold=None):
        self.rows, self.baseline, self.flip_fold = rows, baseline, flip_fold
        self.reads = []

    def __call__(self, model, position):
        self.reads.append((model, position))
        y = np.array([0, 1, 0, 1], dtype=np.uint8)
        if self.rows[position]['fold'] == self.flip_fold:
            y = 1-y
        s = np.array([.1, .4, .7, .6] if model == self.baseline else [.1, .9, .2, .8], dtype=np.float32)
        return s, y, np.ones(4, dtype=np.float64)


def math_fixture():
    rows = entries()
    candidate = 'sup-neural-nn-pixel_mlp_wide-cosine-dense_cycle@64'
    admitted = {b: [BASELINE+'/global', candidate+'/global'] for b in ('0', '1', '2')}
    admitted['final'] = [BASELINE+'/global']
    bank = {'scores': {BASELINE: {'complexity': 1}, candidate: {'complexity': 3}}}
    return rows, [.25, .5, .75], admitted, bank


class EvaluationMathTests(unittest.TestCase):
    def test_complete_146_tile_oof_and_freeze_before_outer(self):
        rows, grid, admissions, bank = math_fixture()
        reader = MemoryReader(rows)
        frozen = []
        def hook(decisions, digest):
            self.assertEqual(set(decisions), {'0', '1', '2', 'final'})
            self.assertEqual(digest, digest_decisions(decisions))
            frozen.append((digest, len(reader.reads)))
        result = evaluate_nested(rows, grid, admissions, bank, reader, hook)
        self.assertEqual(len(frozen), 1)
        self.assertGreater(len(reader.reads), frozen[0][1])
        self.assertEqual(result['decisions_sha256_before_outer_evaluation'], frozen[0][0])
        self.assertEqual(result['oof_tile_count'], 146)
        self.assertTrue(result['oof_each_tile_once'])
        self.assertEqual([r['id'] for r in result['per_tile']], [r['id'] for r in rows])
        self.assertEqual(len({r['id'] for r in result['per_tile']}), 146)
        self.assertTrue(result['final_branch_is_all_development_selection'])
        self.assertIn('excluded from OOF', result['decisions']['final']['interpretation'])
        self.assertEqual(result['pooled_oof_selected']['all']['area_f1'], 1.)
        self.assertGreater(result['pooled_oof_selected']['all']['area_f1'], result['pooled_oof_baseline']['all']['area_f1'])

    def test_flipping_outer_labels_cannot_change_that_branch_decision(self):
        rows, grid, admissions, bank = math_fixture()
        for branch in range(3):
            left_reader, right_reader = MemoryReader(rows), MemoryReader(rows, flip_fold=branch)
            left = select_branch(str(branch), CountCollector(rows, grid, admissions, left_reader), bank)
            right = select_branch(str(branch), CountCollector(rows, grid, admissions, right_reader), bank)
            self.assertEqual(left, right)
            self.assertTrue(all(rows[i]['fold'] != branch for _, i in left_reader.reads + right_reader.reads))

    def test_label_gate_runs_before_reader_and_dependency_cannot_be_scored(self):
        rows, grid, admissions, bank = math_fixture()
        reader = MemoryReader(rows)
        collector = CountCollector(rows, grid, admissions, reader)
        outer = [i for i, r in enumerate(rows) if r['fold'] == 0]
        with self.assertRaises(ValueError):
            collector.collect(BASELINE, outer, 0)
        with self.assertRaisesRegex(ValueError, 'before all choices freeze'):
            collector.collect(BASELINE, outer, 0, outer=True)
        inner = [i for i, r in enumerate(rows) if r['fold'] != 0]
        with self.assertRaisesRegex(ValueError, 'dependency-only'):
            collector.collect('dependency-only@1', inner, 0)
        self.assertEqual(reader.reads, [])
        decisions = {b: select_branch(b, collector, bank) for b in admissions}
        collector.freeze(decisions)
        decisions['0']['choice']['refit_inner_thresholds']['west'] = .25
        # Force a changed scalar regardless of the original selected threshold.
        decisions['0']['choice']['complexity'] += 1
        with self.assertRaisesRegex(ValueError, 'frozen decisions changed'):
            collector.collect(BASELINE, outer, 0, outer=True)
        with self.assertRaisesRegex(ValueError, 'cannot resume'):
            collector.collect(BASELINE, inner, 0)


class EvaluationProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix='synthetic-supervision-evaluation-')
        cls.context, cls.path, cls.index = index_fixture(Path(cls.temporary.name))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def reset_index(self):
        write_json(self.path, self.index)

    def test_complete_index_receipts_then_small_valid_mask_evaluation(self):
        self.reset_index()
        index, arrays = validate_index(self.path, self.context)
        result = evaluate_nested(self.context['parent_manifest']['dev_tiles'], self.context['p']['thresholds']['grid'],
            index['branch_admissions'], self.context['bank'], DiskTileReader(self.context, arrays))
        self.assertEqual(result['oof_tile_count'], 146)
        self.assertEqual(result['pooled_oof_selected']['all']['area_f1'], 1.)
        allowed = {c for ids in index['branch_admissions'].values() for c in ids}
        self.assertTrue(all(r['candidate'] in allowed for r in result['per_tile']))
        dependency_ids = {name for name, e in self.context['union'].items() if e['dependency_only']}
        self.assertTrue(all(r['candidate'].rsplit('/', 1)[0] not in dependency_ids for r in result['per_tile']))

    def test_forged_finalist_and_dependency_model_rejected(self):
        dependency = next(name for name, entry in self.context['union'].items() if entry['dependency_only'])
        mutations = [lambda index: index['branch_admissions']['0'].append(dependency+'/global'),
                     lambda index: index['models'][dependency].update(dependency_only=False),
                     lambda index: index['models'].pop(dependency)]
        try:
            for mutate in mutations:
                bad = copy.deepcopy(self.index)
                mutate(bad)
                write_json(self.path, bad)
                with self.assertRaises(ValueError):
                    validate_index(self.path, self.context)
        finally:
            self.reset_index()

    def test_wrong_receipt_and_wrong_dependency_binding_rejected(self):
        model = next(name for name in self.index['models'] if not self.context['union'][name]['dependency_only'])
        rp = self.context['root']/self.index['models'][model]['receipt_path']
        original = rp.read_bytes()
        mutations = [lambda r: r['binding'].update(followup_manifest_sha256='wrong'),
                     lambda r: r['binding'].update(model_dependencies={'forged/model.pt': 'fake'}),
                     lambda r: r['binding'].update(model_id='another-model'),
                     lambda r: r.update(labels_read=True)]
        try:
            for mutate in mutations:
                receipt = json.loads(original)
                mutate(receipt)
                write_json(rp, receipt)
                index = copy.deepcopy(self.index)
                index['models'][model]['receipt_sha256'] = sha(rp)
                write_json(self.path, index)
                with self.assertRaises(ValueError):
                    validate_index(self.path, self.context)
        finally:
            rp.write_bytes(original)
            self.reset_index()


if __name__ == '__main__':
    unittest.main(verbosity=2)
