import json
from experiments.baselines.v04.brain.core import Runtime,Scope
from experiments.baselines.v04.brain.vcl import execute
from experiments.baselines.v04.experiments.dataset import build,NOW

if __name__=='__main__':
    store=build()
    plan={'version':0,'query':'AURORA','budget':{'chars':1200,'steps':20,'depth':2,'items':6},'ops':['RECALL','EXPAND','VERIFY','PACK']}
    print(json.dumps(execute(Runtime(store),Scope('alice',frozenset({'brain'})),NOW,plan),ensure_ascii=False,indent=2))
    store.db.close()
