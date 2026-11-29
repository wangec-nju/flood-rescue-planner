"""Seal a context-MLP child of the complete independently verified p2 bank.

No labels, selection metrics or training are opened. Producer metadata follows
context_mlp_contract; parent entries and physical artifacts remain unchanged.
"""
from pathlib import Path
import argparse
import copy
import json
import numpy as np
import torch
import context_mlp_contract as contract
from context_mlp_models import make_context_mlp, validate_inheritance
from search_protocol_checker import ROOT, require, sha, checked_path, validate_digest
from verify_search_predictions import candidate_set

FAMILY='context_mlp_seed_ensemble'
ARMS=('multiscale45-pooled','raw5-experts','multiscale45-experts')
EPOCHS=(8,32,64)
BRANCHES={'0','1','2','final'}


def candidate_id(arm,epoch):
    return f'ctx-mlp-{arm}@{epoch}'


def parent_unchanged(parent,child):
    for field in ('scores','sources','model_files'):
        require(all(child.get(field,{}).get(k)==v for k,v in parent.get(field,{}).items()),'parent '+field+' rewritten')
    for branch,ids in parent['admissions'].items():
        require(child['admissions'][branch][:len(ids)]==ids,'parent admission prefix rewritten')
    require(child['expected_candidate_ids'][:len(parent['expected_candidate_ids'])]==parent['expected_candidate_ids'],'parent candidate order rewritten')
    require(child.get('supervision')==parent.get('supervision'),'parent supervision provenance rewritten')


class Inventory:
    """Read/check every admitted artifact; shared structural gates, no inference."""
    def __init__(self,context):
        self.ctx=context;self.root=Path(context['root']).resolve()
        self.files={};self.sources={};self.models={};self.records={};self.components={}
        self.binding=context['binding'];self.protocol=context['protocol'];self.manifest=context['manifest']
        self.seeds=list(self.protocol['training']['seeds'])
        require(len(self.seeds)==len(set(self.seeds))==3 and self.protocol['training']['checkpoints']==list(EPOCHS),'context seed/checkpoint population changed')
        require(set(context['arms'])==set(ARMS) and set(context['source_configs'])==set(ARMS),'context arm population changed')
        for arm in ARMS:
            info=context['arms'][arm];cfg=context['source_configs'][arm]
            require(len(info['originating_branches'])==4 and set(info['originating_branches'])==BRANCHES,'context originating branches incomplete')
            require(cfg['id']==info['parent_config_id'] and cfg['architecture']=='pixel_mlp_wide' and cfg['seeds']==self.seeds,'context parent configuration/architecture mismatch')
        # Full contract evidence is supplied by the metadata-only admission loader.
        require(context.get('files'),'contract has no hash-bound source evidence')
        for relative,digest in context['files'].items():self.pin(relative,digest)
        self.protocol_path=self.pin(context['protocol_path'],self.binding['context_protocol_sha256'],metadata=True)
        self.admission_path=self.pin(context['admission_path'],self.binding['admission_sha256'],metadata=True)
        source=self.protocol['evidence']['base_inner_selection']
        selection_path=self.pin(source['path'],source['sha256'],metadata=True)
        validate_inheritance(self.protocol,json.loads(selection_path.read_text()),context['parent_protocol'])
        self.parent_path=self.pin(context['parent_bank_path'],self.binding['parent_bank_sha256'],metadata=True)
        self.parent_verification_path=self.pin(context['parent_verification_path'],self.binding['parent_verification_sha256'],metadata=True)
        self.parent=json.loads(self.parent_path.read_text())
        self.parent_receipt=json.loads(self.parent_verification_path.read_text())
        require(self.parent==context['parent_bank'] and self.parent_receipt==context['parent_verification'],'parent context changed')
        self.check_parent()
        self.read_runs()
        require(len(self.records)==9 and sum(len(r['components']) for r in self.records.values())==27 and len(self.models)==45,'context 9/27/45 inventory incomplete')

    def relative(self,path):
        path=Path(path)
        path=(self.root/path).resolve()
        require(path.is_relative_to(self.root),'artifact outside workspace')
        return str(path.relative_to(self.root))

    def pin(self,path,digest=None,metadata=False,model=False):
        relative=self.relative(path);path=checked_path(self.root,relative);actual=sha(path)
        if digest is not None:validate_digest(actual,digest,'context artifact '+relative)
        require(relative not in self.files or self.files[relative]==actual,'context evidence changed during read')
        self.files[relative]=actual
        if metadata:
            require(path.suffix=='.json','metadata source must be JSON')
            self.sources[relative]=actual
        if model:self.models[relative]=actual
        return path

    def json(self,path,digest=None):
        path=self.pin(path,digest,metadata=True)
        return json.loads(path.read_text())

    def scores(self,path,digest):
        path=self.pin(path,digest)
        scores=np.load(path,mmap_mode='r',allow_pickle=False)
        require(scores.shape==(146,2048) and scores.dtype==np.float32 and np.isfinite(scores).all() and
                ((scores>=0)&(scores<=1)).all(),'context sample probability geometry/domain')
        return scores

    def check_parent(self):
        p,r=self.parent,self.parent_receipt
        require(p['status']=='sealed' and p['scope']=='complete_base_bank' and 'supervision' in p and 'context_mlp' not in p,'parent must be complete p2 supervision bank')
        require(p['protocol_sha256']==self.binding['parent_protocol_sha256'] and p['manifest_sha256']==self.binding['parent_manifest_sha256'],'parent data binding mismatch')
        require(set(p['admissions'])==BRANCHES and len(p['expected_candidate_ids'])==len(set(p['expected_candidate_ids'])) and set(p['expected_candidate_ids'])==set(p['scores']),'parent inventory mismatch')
        require(candidate_set(self.ctx['parent_protocol'],'complete_base_bank')<=set(p['scores']) and
                all('ensemble-b'+b+'-top3' in p['scores'] for b in BRANCHES),'parent base/ensemble population incomplete')
        require(r['status']=='passed' and r['scope']=='all-supervision-candidates-fixed-point-prediction-check' and
                r['labels_read'] is False and r['area_read'] is False and r['outer_metrics_computed'] is False and
                r['supervision_inner_selection_read'] is False and r['absolute_tolerance']==1e-6 and r['relative_tolerance']==0,'parent prediction proof missing/incomplete')
        require(self.relative(r['bank_path'])==self.relative(self.parent_path) and r['bank_sha256']==self.binding['parent_bank_sha256'] and
                r['binding']==p['supervision']['binding'],'parent verification binding mismatch')
        added=p['supervision']['added_candidate_ids'];covered=[v['candidate_id'] for v in r['candidates']]
        require(len(added)==len(set(added))==r['candidate_count']==len(covered) and set(covered)==set(added) and
                r['inherited_parent_candidates']+r['candidate_count']==len(p['scores']) and
                r['tree_candidates']+r['neural_candidates']==r['candidate_count'],'parent verification population mismatch')
        for name,field in (('verify_supervision_predictions.py','verifier_sha256'),('verify_search_predictions.py','numerical_helper_sha256'),('predict_supervision_full.py','resource_checker_sha256')):
            self.pin(self.root/'tools'/name,r[field])
        require(r['files'].get(self.relative(self.parent_path))==self.binding['parent_bank_sha256'],'parent bank absent from parent proof')
        for relative,digest in r['files'].items():self.pin(relative,digest)
        for field in ('sources','model_files'):
            for relative,digest in p.get(field,{}).items():
                require(r['files'].get(relative)==digest,'parent source/model absent from proof')
                self.pin(relative,digest)
        for entry in p['scores'].values():
            require(r['files'].get(entry['path'])==entry['sha256'],'parent score absent from proof')
            self.pin(entry['path'],entry['sha256'])
            for piece in entry.get('components',[]):
                if 'path' in piece:
                    require(r['files'].get(piece['path'])==piece['sha256'],'parent seed score absent from proof')
                    self.pin(piece['path'],piece['sha256'])

    def read_runs(self):
        rows=self.manifest['dev_tiles']
        require(len(rows)==146 and len({r['id'] for r in rows})==146 and {r['region'] for r in rows}=={'east','west'},'development prediction population changed')
        ids=[r['id'] for r in rows]
        for arm in ARMS:
            cfg=self.ctx['source_configs'][arm];arm_info=self.ctx['arms'][arm]
            domains=contract.domains_for(self.ctx,arm)
            expected_domains=['pooled'] if arm_info['domain']=='pooled' else ['east','west']
            require(domains==expected_domains,'undeclared expert domains')
            for epoch in EPOCHS:self.components[(arm,epoch)]=[]
            for seed in self.seeds:
                run_path=contract.run_dir(self.ctx,arm,seed)/'run.json';run=self.json(run_path)
                require(run['schema']==1 and run['status']=='complete' and run['arm']==arm and run['seed']==seed and
                        run['configuration']==cfg and run['binding']==self.binding and run['domains']==domains and
                        run['epochs']==run['final_epoch']==64 and set(run['checkpoints'])==set(domains),'run identity/completion mismatch')
                for domain in domains:
                    require(set(run['checkpoints'][domain])=={str(e) for e in EPOCHS},'missing/extra checkpoint epoch')
                    for epoch in EPOCHS:
                        cp=contract.checkpoint_path(self.ctx,arm,seed,epoch,domain)
                        ref=run['checkpoints'][domain][str(epoch)]
                        require(self.relative(ref['path'])==self.relative(cp),'checkpoint path/domain mismatch')
                        self.pin(cp,ref['sha256'],model=True)
                        saved=torch.load(cp,map_location='cpu',weights_only=True)
                        require(saved['schema']==1 and saved['arm']==arm and saved['seed']==seed and saved['domain']==domain and
                                saved['epoch']==epoch and saved['configuration']==cfg and saved['binding']==self.binding,'checkpoint identity/domain/seed mismatch')
                        require(saved['scheduler']==dict(cycle_start=0,cycle_length=64,completed_cycle_epoch=epoch,recipe=cfg['recipe']), 'checkpoint scheduler mismatch')
                        require(all(k in saved for k in ('model','optimizer','rng')),'incomplete training checkpoint')
                for epoch in EPOCHS:
                    rp=contract.prediction_receipt_path(self.ctx,arm,seed,epoch);record=self.json(rp)
                    require(record['schema']==1 and record['status']=='complete' and record['arm']==arm and record['seed']==seed and
                            record['epoch']==epoch and record['configuration']==cfg and record['binding']==self.binding and
                            record['labels_opened'] is False and record['tile_ids']==ids,'prediction identity/binding mismatch')
                    require(record['inputs']=={'manifest.json':self.binding['parent_manifest_sha256'],'dev_features.npy':self.manifest['files']['dev_features.npy']},'prediction inputs differ')
                    counts={domain:sum(domain=='pooled' or r['region']==domain for r in rows) for domain in domains}
                    require(record['regions_routed']==counts and set(record['checkpoints'])==set(domains),'prediction expert routing inventory mismatch')
                    for domain in domains:
                        require(record['checkpoints'][domain]==run['checkpoints'][domain][str(epoch)],'prediction checkpoint differs from run')
                    require(record['run_file']=={'path':self.relative(run_path),'sha256':sha(run_path)},'prediction run source changed')
                    sp=contract.prediction_path(self.ctx,arm,seed,epoch);score=record['score_file']
                    require(self.relative(score['path'])==self.relative(sp) and score['shape']==[146,2048] and score['dtype']=='float32','seed prediction path/shape mismatch')
                    self.scores(sp,score['sha256'])
                    self.components[(arm,epoch)].append(dict(seed=seed,path=self.relative(sp),sha256=score['sha256'],
                        run_path=self.relative(run_path),run_sha256=sha(run_path),prediction_path=self.relative(rp),prediction_sha256=sha(rp),checkpoints=record['checkpoints']))
            model=make_context_mlp(self.seeds[0],arm_info['channels'])
            parameter_count=sum(v.numel() for v in model.parameters());del model
            for epoch in EPOCHS:
                ident=candidate_id(arm,epoch)
                self.records[ident]=dict(family=FAMILY,arm=arm,checkpoint=epoch,channels=arm_info['channels'],domain=arm_info['domain'],
                    parent_config_id=cfg['id'],architecture='pixel_mlp_wide',originating_branches=list(arm_info['originating_branches']),
                    complexity=parameter_count*3*len(domains),binding=copy.deepcopy(self.binding),components=self.components[(arm,epoch)])

    def recheck(self):
        for relative,digest in self.files.items():validate_digest(sha(checked_path(self.root,relative)),digest,'evidence changed during operation')


def seal(context,output):
    inventory=Inventory(context);root=inventory.root
    output=checked_path(root,inventory.relative(output));score_dir=output.parent/(output.stem+'-scores')
    require(not output.exists() and not score_dir.exists(),'refuse existing context seal/output')
    bank=copy.deepcopy(inventory.parent)
    for relative,digest in inventory.sources.items():
        require(relative not in bank['sources'] or bank['sources'][relative]==digest,'source binding collision')
        bank['sources'][relative]=digest
    for relative,digest in inventory.models.items():
        require(relative not in bank.get('model_files',{}) or bank['model_files'][relative]==digest,'model binding collision')
        bank.setdefault('model_files',{})[relative]=digest
    generated={}
    for ident,entry in inventory.records.items():
        require(ident not in bank['scores'],'context candidate collides with parent')
        values=[np.asarray(inventory.scores(c['path'],c['sha256']),dtype=np.float64) for c in entry['components']]
        generated[ident]=np.mean(values,axis=0).astype(np.float32)
    inventory.recheck()
    score_dir.mkdir(parents=True)
    for ident,entry in inventory.records.items():
        path=score_dir/(ident+'.npy')
        with path.open('xb') as stream:np.save(stream,generated[ident],allow_pickle=False)
        bank['scores'][ident]=dict(entry,path=inventory.relative(path),sha256=sha(path))
        bank['expected_candidate_ids'].append(ident)
        for branch in entry['originating_branches']:bank['admissions'][branch].append(ident)
    bank.update(parent_bank_path=inventory.relative(inventory.parent_path),parent_bank_sha256=inventory.binding['parent_bank_sha256'],
        sealer_sha256=sha(Path(__file__)),context_mlp=dict(binding=inventory.binding,
            protocol_path=inventory.relative(inventory.protocol_path),protocol_sha256=sha(inventory.protocol_path),
            admission_path=inventory.relative(inventory.admission_path),admission_sha256=sha(inventory.admission_path),
            parent_verification_path=inventory.relative(inventory.parent_verification_path),parent_verification_sha256=sha(inventory.parent_verification_path),
            added_candidate_ids=sorted(inventory.records),context_files=context['files'],candidate_count=9,seed_arrays=27,domain_checkpoints=45,
            labels_opened=False,outer_metrics_computed=False,selection_allowed_only_after_independent_verification=True))
    parent_unchanged(inventory.parent,bank)
    inventory.recheck()
    with output.open('x') as stream:json.dump(bank,stream,indent=2,allow_nan=False);stream.write('\n')
    return dict(status='sealed',bank_path=inventory.relative(output),bank_sha256=sha(output),candidate_count=9,seed_arrays=27,domain_checkpoints=45,
        parent_candidates=len(inventory.parent['scores']),inner_selection_performed=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admission',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:
        context=contract.load_context(args.admission,root=ROOT)
        print(json.dumps(seal(context,args.output),indent=2));return 0
    except Exception as exc:
        print(json.dumps(dict(status='failed',error=str(exc))));return 1


if __name__=='__main__':raise SystemExit(main())
