import json, time, statistics, argparse
from experiments.baselines.v04.brain.core import Scope,Runtime,Budget
from experiments.baselines.v04.experiments.dataset import build,CASES,NOW


def evaluate(noise):
    s=build(noise); rt=Runtime(s); results={}
    for method in ('full','lexical','graph','adaptive'):
        cases=[]
        for name,q,scopes,gold in CASES:
            start=time.perf_counter_ns(); out=rt.run(Scope('alice',frozenset(scopes)),q,NOW,Budget(1600,20,2,6),method)
            ms=(time.perf_counter_ns()-start)/1e6
            ids={e['id'] for e in out['evidence']}; tp=len(ids&gold)
            cases.append({'case':name,'selected':sorted(ids),'gold':sorted(gold),'precision':tp/len(ids) if ids else float(not gold),'recall':tp/len(gold) if gold else float(not ids),'exact':ids==gold,'chars':out['context_chars'],'ms':ms,'llm_tokens':out['llm_tokens']})
        results[method]={'macro_precision':statistics.mean(c['precision'] for c in cases),'macro_recall':statistics.mean(c['recall'] for c in cases),'exact':sum(c['exact'] for c in cases),'cases':len(cases),'mean_context_chars':statistics.mean(c['chars'] for c in cases),'median_ms':statistics.median(c['ms'] for c in cases),'llm_tokens':sum(c['llm_tokens'] for c in cases),'detail':cases}
    s.db.close()
    return {'noise':noise,'results':results}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--output',default='experiments/results.json'); args=p.parse_args()
    data={'kind':'synthetic retrieval smoke test; not model QA or token benchmark','runs':[evaluate(n) for n in (0,40,1000)]}
    with open(args.output,'w',encoding='utf8') as f: json.dump(data,f,indent=2,ensure_ascii=False)
    for r in data['runs']:
        print('noise',r['noise'])
        for m,x in r['results'].items(): print(m,x['exact'],x['cases'],round(x['macro_precision'],3),round(x['macro_recall'],3),round(x['mean_context_chars']),round(x['median_ms'],3))
