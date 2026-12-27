"""Deterministic memory and evidence runtime. Trusted local callers only."""
from dataclasses import dataclass
import re, sqlite3, math, json
from collections import Counter
from datetime import datetime, timezone


def terms(text):
    return re.findall(r'[^\W_]+', text.casefold())


def instant(value):
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if dt.tzinfo is None:
        raise ValueError('timezone required')
    return dt.astimezone(timezone.utc).isoformat(timespec='microseconds')


@dataclass(frozen=True)
class Scope:
    owner: str
    compartments: frozenset[str]
    personal: bool = True


@dataclass(frozen=True)
class Budget:
    chars: int = 1200
    steps: int = 20
    depth: int = 2
    items: int = 6
    def __post_init__(self):
        if min(self.chars, self.steps, self.depth, self.items) < 0:
            raise ValueError('negative budget')


class Store:
    def __init__(self, path=':memory:'):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS sources(owner TEXT,id TEXT,enabled INTEGER NOT NULL,
          PRIMARY KEY(owner,id));
        CREATE TABLE IF NOT EXISTS engrams(owner TEXT,id TEXT,compartment TEXT,kind TEXT,
          text TEXT,source TEXT,confirmed INTEGER,observed TEXT,expires TEXT,state TEXT,
          PRIMARY KEY(owner,id), FOREIGN KEY(owner,source) REFERENCES sources(owner,id));
        CREATE TABLE IF NOT EXISTS edges(owner TEXT,a TEXT,b TEXT,kind TEXT,
          PRIMARY KEY(owner,a,b,kind), FOREIGN KEY(owner,a) REFERENCES engrams(owner,id) ON DELETE CASCADE,
          FOREIGN KEY(owner,b) REFERENCES engrams(owner,id) ON DELETE CASCADE);
        ''')

    def source(self, owner, sid):
        with self.db:
            self.db.execute('INSERT INTO sources VALUES(?,?,1)', (owner,sid))

    def put(self, owner, eid, compartment, kind, text, source, observed, expires=None, confirmed=False):
        if kind not in {'fact','personal','instruction','episode','evidence'}:
            raise ValueError('unknown kind')
        observed=instant(observed); expires=instant(expires) if expires else None
        if expires and expires<=observed: raise ValueError('invalid expiry')
        with self.db:
            enabled=self.db.execute('SELECT enabled FROM sources WHERE owner=? AND id=?',(owner,source)).fetchone()
            if not enabled or not enabled[0]: raise PermissionError('source unavailable')
            if kind=='instruction': raise ValueError('instruction execution is outside prototype')
            self.db.execute('INSERT INTO engrams VALUES(?,?,?,?,?,?,?,?,?,?)',
                (owner,eid,compartment,kind,text,source,int(confirmed),observed,expires,'active'))

    def confirm(self, owner,eid):
        with self.db:
            self.db.execute("UPDATE engrams SET confirmed=1 WHERE owner=? AND id=? AND kind='personal' AND source IN (SELECT id FROM sources WHERE owner=? AND enabled=1)",(owner,eid,owner))

    def link(self, owner,a,b,kind='related'):
        if kind not in {'related','depends','supports','contradicts','supersedes'}: raise ValueError('unknown edge')
        with self.db: self.db.execute('INSERT INTO edges VALUES(?,?,?,?)',(owner,a,b,kind))

    def revoke(self,owner,source):
        with self.db: self.db.execute('UPDATE sources SET enabled=0 WHERE owner=? AND id=?',(owner,source))

    def delete(self,owner,eid):
        with self.db: self.db.execute('DELETE FROM engrams WHERE owner=? AND id=?',(owner,eid))

    def visible(self,scope,asof):
        if not scope.compartments: return {}
        marks=','.join('?' for _ in scope.compartments)
        sql=f'''SELECT e.* FROM engrams e JOIN sources s ON e.owner=s.owner AND e.source=s.id
        WHERE e.owner=? AND s.enabled=1 AND e.compartment IN ({marks})
        AND e.state='active' AND e.observed<=? AND (e.expires IS NULL OR e.expires>?)
        AND (e.kind!='personal' OR (e.confirmed=1 AND ?=1)) ORDER BY e.id'''
        ts=instant(asof)
        return {r['id']:dict(r) for r in self.db.execute(sql,(scope.owner,*sorted(scope.compartments),ts,ts,int(scope.personal)))}

    def edges(self,scope,visible):
        return [tuple(r) for r in self.db.execute('SELECT a,b,kind FROM edges WHERE owner=? ORDER BY a,b,kind',(scope.owner,)) if r[0] in visible and r[1] in visible]


def lexical(query, rows):
    q=set(terms(query)); docs={k:Counter(terms(r['text'])) for k,r in rows.items()}
    df=Counter(t for c in docs.values() for t in c)
    return {k:sum((1+math.log(c[t]))*math.log(1+(len(docs)+1)/(df[t]+1)) for t in q if c[t]) for k,c in docs.items()}


def pack(rows, ordered, budget):
    result=[]; used=0
    for eid in ordered:
        r=rows[eid]
        item={k:r[k] for k in ('id','text','source','observed','expires')}
        size=len(json.dumps(item,ensure_ascii=False,separators=(',',':')))+(1 if result else 2)
        if len(result)>=budget.items: break
        if used+size>budget.chars: continue
        result.append(item); used+=size
    return result


class Runtime:
    """Role separation via deterministic workers, not LLM agents."""
    def __init__(self,store): self.store=store

    def run(self, scope, query, asof, budget=Budget(), method='adaptive', seed_limit=3):
        if method not in {'full','lexical','graph','adaptive'}: raise ValueError('unknown method')
        if type(seed_limit) is not int or seed_limit < 0:
            raise ValueError('seed_limit must be a non-negative integer')
        rows=self.store.visible(scope,asof)
        scores=lexical(query,rows)
        seeds=sorted((k for k in scores if scores[k]>0),key=lambda k:(-scores[k],k))
        seed_scores={k:scores[k] for k in seeds[:seed_limit]}
        return self._run_from_visible(scope,asof,budget,method,rows,scores,seed_scores)

    def run_seeded(self, scope, query, asof, seed_scores, budget=Budget(), method='adaptive'):
        """Run with caller-selected, authorized recall seeds (trusted local API)."""
        if method not in {'full','lexical','graph','adaptive'}: raise ValueError('unknown method')
        rows=self.store.visible(scope,asof)
        scores=lexical(query,rows)
        clean={}
        for eid,score in seed_scores.items():
            if eid not in rows:
                raise PermissionError('seed is not visible in this scope')
            if not isinstance(score,(int,float)) or not math.isfinite(score) or score<=0:
                raise ValueError('seed scores must be finite and positive')
            clean[eid]=float(score)
        return self._run_from_visible(scope,asof,budget,method,rows,scores,clean)

    def _run_from_visible(self,scope,asof,budget,method,rows,scores,seed_scores):
        edges=self.store.edges(scope,rows)
        trace=['authorize','recall']; steps=0
        if method=='full':
            ordered=list(rows)
        elif method=='lexical': ordered=sorted((k for k in scores if scores[k]>0),key=lambda k:(-scores[k],k))
        else:
            # Strong typed relations only; related links are excluded in adaptive mode.
            active=dict(seed_scores); frontier=list(active)
            for _ in range(budget.depth):
                nxt=[]
                for a in frontier:
                    for x,y,kind in edges:
                        if x!=a: continue
                        if steps>=budget.steps: break
                        steps+=1
                        if method=='adaptive' and kind not in {'depends','supports','contradicts','supersedes'}: continue
                        if y not in active:
                            active[y]=active[a]*.72; nxt.append(y)
                    if steps>=budget.steps: break
                frontier=nxt
                if not frontier or steps>=budget.steps: break
            ordered=sorted(active,key=lambda k:(-active[k],k))
            trace.append('expand')
        # Recheck eligibility immediately before emission. No model/network in lab.
        current=self.store.visible(scope,asof)
        ordered=[k for k in ordered if k in current]
        evidence=pack(current,ordered,budget)
        trace+=['verify','compose_evidence']
        return {'evidence':evidence,'status':'evidence' if evidence else 'abstain',
                'trace':trace,'edge_steps':steps,'context_chars':len(json.dumps(evidence,ensure_ascii=False,separators=(',',':'))),
                'llm_calls':0,'llm_tokens':0}
