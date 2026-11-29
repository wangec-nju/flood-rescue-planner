"""Read-only production review via isolated synthetic wrapper integration.

All subprocess calls are intercepted. No training subprocess, real bank sealing,
real prediction, reference raster or label array is used. Actual wrapper main
functions and actual AddedVerifier gates run against temporary synthetic files.
"""
import contextlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import run_search_neural_extensions as wrapper
import extend_search_bank as sealer
import verify_search_added_predictions as checker
from search_protocol_checker import ROOT, sha


def dump(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


def main():
    p = json.loads((ROOT/'search_protocol.json').read_text())
    original_manifest = json.loads((ROOT/p['cache_dir']/'manifest.json').read_text())
    tree_selection = json.loads((ROOT/p['output_dir']/'tree-inner-selection.json').read_text())
    real_ta = json.loads((ROOT/p['output_dir']/'tree-extension-admission.json').read_text())
    feasible_counts = {b:len({r['model_id'].split('@')[0] for r in d['ranking'] if r['feasible']}) for b,d in tree_selection['branches'].items()}
    with tempfile.TemporaryDirectory(prefix='synthetic-extension-wrapper-review-') as temporary:
        root = Path(temporary)
        for relative in ['search_protocol.json', p['source_split']]+['tools/'+n for n in (
            'search_selection.py','run_search_tree.py','run_search_tree_extensions.py','run_search_neural.py',
            'search_neural_models.py','structure_models.py','extend_search_bank.py','verify_search_predictions.py','verify_search_added_predictions.py')]:
            dest = root/relative
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/relative,dest)
        ph = sha(root/'search_protocol.json')
        base, cache = root/p['output_dir'],root/p['cache_dir']
        (base/'banks').mkdir(parents=True)
        (base/'ensembles').mkdir()
        cache.mkdir(parents=True,exist_ok=True)
        np.save(cache/'dev_indices.npy',np.zeros((146,2048),dtype=np.int64))
        np.save(cache/'dev_features.npy',np.zeros((146,2048,45),dtype=np.float32))
        manifest = dict(protocol_sha256=ph,source_split_sha256=p['source_split_sha256'],dev_tiles=original_manifest['dev_tiles'],
            files={n:sha(cache/n) for n in ('dev_indices.npy','dev_features.npy')})
        manifest['files'].update({n:'1'*64 for n in ('train_x.npy','train_targets.npy','train_indices.npy')})
        dump(cache/'manifest.json',manifest)
        mh = sha(cache/'manifest.json')
        probability = np.full((146,2048),.5,dtype=np.float32)
        score = base/'synthetic-parent.npy'
        np.save(score,probability)
        original_ids = checker.candidate_set(p,'complete_base_bank')
        parent = dict(status='sealed',scope='complete_base_bank',protocol_sha256=ph,manifest_sha256=mh,
            expected_candidate_ids=sorted(original_ids),scores={n:dict(path=str(score.relative_to(root)),sha256=sha(score),complexity=1) for n in original_ids},
            sources={},admissions={b:[] for b in ('0','1','2','final')})
        parent_path = base/'banks/complete-base.json'
        dump(parent_path,parent)
        chosen = {arch:next(c['id'] for c in p['neural']['configurations'] if c['architecture']==arch)
                  for arch in ('pixel_mlp_wide','local_cnn','unet_early')}
        selection = dict(status='complete',bank_scope='complete_base_bank',scope='inner-selection-only',outer_metrics_emitted=False,
            protocol_sha256=ph,manifest_sha256=mh,script_sha256=sha(root/'tools/search_selection.py'),branches={
            b:dict(admission_proposals=dict(tree_base_configurations=d['admission_proposals']['tree_base_configurations'],neural_base_configurations=chosen))
            for b,d in tree_selection['branches'].items()})
        dump(base/'tree-inner-selection.json',tree_selection)
        selection_path = base/'base-inner-selection.json'
        dump(selection_path,selection)
        calls = []
        lookup = {c['id']:c for c in p['neural']['configurations']}
        script_hashes = {n:sha(root/'tools'/n) for n in ('run_search_neural.py','search_neural_models.py','structure_models.py')}
        def fake_subprocess(command, **kwargs):
            calls.append(command)
            action=command[2]
            cfg=lookup[command[command.index('--config')+1]]
            seed=int(command[command.index('--seed')+1])
            folder=base/'neural'/f'{cfg["id"]}-s{seed}'
            folder.mkdir(parents=True,exist_ok=True)
            binding=dict(protocol_sha256=ph,manifest_sha256=mh,script_hashes=script_hashes,
                training_hashes={n:manifest['files'][n] for n in ('train_x.npy','train_targets.npy','train_indices.npy')},
                extension_admission_sha256=sha(base/'neural-extension-admission.json'))
            if action=='train':
                dump(folder/'run-extension.json',dict(status='complete',final_epoch=128,cycle_start=64,seed=seed,configuration=cfg,train_only=True,binding=binding))
                torch.save(dict(model={},configuration=cfg,seed=seed,epoch=128,binding=binding,
                    scheduler=dict(cycle_start=64,cycle_length=64,completed_cycle_epoch=64,recipe=cfg['recipe'])),folder/'checkpoint-128.pt')
                (folder/'checkpoint-64.pt').write_bytes(b'synthetic already-verified parent checkpoint')
            elif action=='predict':
                np.save(folder/'sample_probs-128.npy',probability)
                dump(folder/'prediction-128.json',dict(protocol_sha256=ph,checkpoint_sha256=sha(folder/'checkpoint-128.pt'),
                    probabilities_sha256=sha(folder/'sample_probs-128.npy'),script_hashes=script_hashes,
                    tile_ids=[r['id'] for r in manifest['dev_tiles']],metrics_computed=False))
            else:
                raise AssertionError('unexpected subprocess command')
            return SimpleNamespace(returncode=0)
        with patch.object(wrapper,'ROOT',root),patch.object(wrapper.subprocess,'run',side_effect=fake_subprocess):
            wrapper.admit(selection_path)
            wrapper.run(0)
            wrapper.run(1)
        admission=json.loads((base/'neural-extension-admission.json').read_text())
        tree_admission=dict(real_ta,protocol_sha256=ph,manifest_sha256=mh,selection_path=str(selection_path.relative_to(root)),selection_sha256=sha(selection_path))
        ta_path=base/'tree-extension-admission.json'
        dump(ta_path,tree_admission)
        for cfg in tree_admission['configurations']:
            folder=base/'tree-extensions'/cfg['id']
            folder.mkdir(parents=True)
            models={}
            for domain in ('pooled',) if cfg['domain']=='pooled' else ('east','west'):
                (folder/(domain+'.txt')).write_text('synthetic tree model')
                models[domain]=dict(file=domain+'.txt',sha256=sha(folder/(domain+'.txt')),actual_rounds=3200,train_pixels=1)
            training=dict(status='trained',config=cfg,protocol_sha256=ph,manifest_sha256=mh,admission_sha256=sha(ta_path),
                script_sha256=sha(root/'tools/run_search_tree_extensions.py'),base_helper_sha256=sha(root/'tools/run_search_tree.py'),models=models)
            dump(folder/'training.json',training)
            scores={}
            for epoch in cfg['checkpoints']:
                path=folder/f'sample_probs-{epoch}.npy'
                np.save(path,probability)
                scores[str(epoch)]=dict(file=path.name,sha256=sha(path))
            dump(folder/'predictions.json',dict(status='complete',config_id=cfg['id'],training_sha256=sha(folder/'training.json'),
                protocol_sha256=ph,manifest_sha256=mh,admission_sha256=sha(ta_path),script_sha256=training['script_sha256'],scores=scores,labels_read=False))
        files={str(score.relative_to(root)):sha(score)}
        for cfg_id in admission['configurations']:
            for seed in lookup[cfg_id]['seeds']:
                path=base/'neural'/f'{cfg_id}-s{seed}'/'checkpoint-64.pt'
                files[str(path.relative_to(root))]=sha(path)
        parent_receipt=base/'synthetic-complete-base-verification.json'
        dump(parent_receipt,dict(status='passed',scope='all-sealed-base-candidates-fixed-point-prediction-check',bank_scope='complete_base_bank',
            candidate_count=153,tree_candidates=108,neural_ensemble_candidates=45,neural_seed_checkpoints=135,labels_read=False,
            outer_metrics_computed=False,verifier_sha256=sha(root/'tools/verify_search_predictions.py'),protocol_sha256=ph,manifest_sha256=mh,
            bank_path=str(parent_path.relative_to(root)),bank_sha256=sha(parent_path),files=files,candidates=[dict(candidate_id=n) for n in sorted(original_ids)]))
        def seal(action,bank,selection=None):
            argv=['extend_search_bank.py',action,'--base',str(bank)]
            if selection:argv+=['--selection',str(selection)]
            with patch.object(sealer,'ROOT',root),patch.object(sys,'argv',argv):sealer.main()
        seal('extensions',parent_path)
        extended=base/'banks/extended.json'
        class FakeTree:
            def __init__(self,**kwargs):self.params={'seed':p['tree']['seed'],'num_leaves':511}
            def current_iteration(self):return 3200
            def num_feature(self):return 45
            def predict(self,x,**kwargs):return np.full(len(x),.5,dtype=np.float64)
        class FakeNeural(torch.nn.Module):
            def forward(self,x):return x[:,:1]*0
        def verify(path):
            obj=checker.AddedVerifier(root,path,parent_receipt)
            obj.input_x=lambda i:np.zeros((5,256,256),dtype=np.float32)
            records=[]
            with patch('lightgbm.Booster',FakeTree),patch('structure_models.make_model',side_effect=lambda *args:FakeNeural()):
                for ident in sorted(obj.added_ids):
                    family=checker.added_family(obj.bank['scores'][ident])
                    records.append({'tree_extension':obj.tree_added,'neural_ensemble':obj.neural_added,'cross_model_ensemble':obj.ensemble_added}[family](ident))
            return len(records)
        extended_count=verify(extended)
        members=sorted(n for n in original_ids if n.startswith('tree-') and n.endswith('@100'))[:3]
        ens_selection=dict(status='complete',scope='inner-selection-only',outer_metrics_emitted=False,protocol_sha256=ph,manifest_sha256=mh,
            sealed_bank_sha256=sha(extended),branches={b:dict(admission_proposals=dict(ensemble_members=members)) for b in ('0','1','2','final')})
        ens_path=base/'extended-inner-selection.json'
        dump(ens_path,ens_selection)
        seal('ensembles',extended,ens_path)
        ensembled_count=verify(base/'banks/ensembled.json')
        # Reproduce the only conditional recovery problem observed: an interrupted
        # extension's existing status=running receipt is not restartable by this wrapper.
        cfg_id=admission['configurations'][0]
        pending=base/'neural'/f'{cfg_id}-s{lookup[cfg_id]["seeds"][0]}'/'run-extension.json'
        partial=json.loads(pending.read_text());partial['status']='running';dump(pending,partial)
        interrupted_refused=False
        with patch.object(wrapper,'ROOT',root),patch.object(wrapper.subprocess,'run') as children:
            try:wrapper.run(0)
            except AssertionError:interrupted_refused=True
            assert interrupted_refused and children.call_count==0
        return dict(status='passed',synthetic_only=True,real_training_subprocesses=0,mocked_child_commands=len(calls),
            neural_configurations=len(admission['configurations']),extended_added_verified=extended_count,ensembled_added_verified=ensembled_count,
            current_tree_feasible_distinct_configurations=feasible_counts,wrapper_schema_compatibility='passed',
            interrupted_extension_running_receipt_refuses_wrapper_restart=interrupted_refused)


if __name__=='__main__':
    torch.set_num_threads(2)
    with contextlib.redirect_stdout(io.StringIO()) as log:
        result=main()
    print(json.dumps(result,indent=2))
