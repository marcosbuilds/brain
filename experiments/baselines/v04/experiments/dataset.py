from experiments.baselines.v04.brain.core import Store, Scope
NOW='2026-12-15T12:00:00+00:00'


def build(noise=40):
    s=Store(); owner='alice'
    for src in ('design','engineering','study','private','revoked'): s.source(owner,src)
    def add(i,c,t,src='engineering',kind='fact',confirmed=False,expires=None,observed='2026-01-01T00:00:00Z'):
        s.put(owner,i,c,kind,t,src,observed,expires,confirmed)
    add('a01','brain','AURORA is the cognitive runtime.')
    add('a02','brain','The runtime schedules workers.')
    add('a03','brain','Workers return evidence references.')
    s.link(owner,'a01','a02','depends'); s.link(owner,'a02','a03','depends')
    add('a04','brain','Engram stores provenance and validity.')
    add('a05','brain','Engram retention expires on policy.')
    add('a06','brain','The storage adapter uses SQLite.')
    add('a07','brain','The storage adapter used CSV.',expires='2026-10-01T00:00:00Z')
    add('a08','brain','Brain visual palette is terracotta.','design')
    s.link(owner,'a01','a08','related')
    add('a09','brain','The connector NEBULA is active.','revoked'); s.revoke(owner,'revoked')
    add('a10','brain','The future release is called ORBIT.',observed='2027-01-01T00:00:00Z')
    add('a11','brain','The compiler emits an operation plan.')
    add('a12','brain','The operation plan is validated before dispatch.')
    s.link(owner,'a11','a12','supports')
    add('a13','brain','The engine accepts JSON plans.')
    add('b01','study','Opera uses music and staged drama.','study')
    add('b02','study','Opera example: La Gioconda.','study')
    add('p01','personal','Favorite breakfast is waffles.','private','personal',True)
    add('p02','personal','Unconfirmed favorite drink is tea.','private','personal')
    for i in range(noise): add(f'n{i:04}','brain',f'Unrelated catalog entry {i}: mineral specimen taxonomy and archive shelf.')
    s.source('bob','engineering'); s.put('bob','secret','brain','fact','AURORA secret confidential','engineering',NOW)
    return s

# Gold IDs are authored with the fixture, not an independent test set.
CASES=[
 ('aurora chain','AURORA',{'brain'},{'a01','a02','a03'}),
 ('engram','Engram',{'brain'},{'a04','a05'}),
 ('temporal','storage adapter',{'brain'},{'a06'}),
 ('compiler chain','compiler',{'brain'},{'a11','a12'}),
 ('study','Opera',{'study'},{'b01','b02'}),
 ('mixed','Opera Engram',{'brain','study'},{'a04','a05','b01','b02'}),
 ('personal','waffles',{'personal'},{'p01'}),
 ('pending','tea',{'personal'},set()),
 ('revoked','NEBULA',{'brain'},set()),
 ('future','ORBIT',{'brain'},set()),
 ('unknown','quasar',{'brain'},set()),
 ('wrong scope','Opera',{'brain'},set()),
]
