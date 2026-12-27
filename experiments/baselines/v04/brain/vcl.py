"""VCL-IR v0: a strict JSON plan, not a general-purpose programming language."""
from .core import Budget


def execute(runtime, scope, asof, plan):
    if not isinstance(plan,dict) or set(plan)!={'version','query','budget','ops'} or plan['version']!=0:
        raise ValueError('invalid plan')
    if plan['ops']!=['RECALL','EXPAND','VERIFY','PACK']:
        raise ValueError('unsupported operation sequence')
    b=plan['budget']
    if not isinstance(b,dict) or set(b)!={'chars','steps','depth','items'} or any(type(v) is not int for v in b.values()):
        raise ValueError('invalid budget')
    if not isinstance(plan['query'],str) or len(plan['query'])>4096: raise ValueError('invalid query')
    if not(2<=b['chars']<=12000 and 0<=b['steps']<=100 and 0<=b['depth']<=3 and 0<=b['items']<=20):
        raise ValueError('budget exceeds lab limits')
    return runtime.run(scope,plan['query'],asof,Budget(**b),'adaptive')
