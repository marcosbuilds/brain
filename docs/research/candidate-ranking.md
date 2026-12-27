# Candidate selection graph (experimental)

`braincore.candidate_ranking.CandidateRanker` is a local CPU retrieval
component. It accepts the current query and candidate records supplied by the
caller. Each record can contain a primary text, independent semantic facets,
and scalar observed signals. The same interface applies to UI targets,
procedural steps, capabilities and text documents.

```python
from braincore.candidate_ranking import Candidate, CandidateRanker

ranker = CandidateRanker()  # create once and reuse in the process
result = ranker.rank(
    "Find the field for an address",
    [Candidate(
        "observed-17", "Search or address entry",
        facets={"role": "textbox", "accessible_name": "Search or address"},
        signals={"enabled": True, "visible": True},
    )],
    mode="rerank", limit=5,
)
```

## Computation

The encoder is the existing pinned multilingual MiniLM ONNX artifact described
in [semantic-context.md](semantic-context.md). It is run locally through
`CPUExecutionProvider`; no weights were trained for this component.

- `baseline` encodes one canonical string per candidate and sorts by cosine.
- `rerank` encodes the content and each supplied facet separately, plus a
  serialized view of observed signals. A deterministic ONNX graph applies the
  validity mask, takes the maximum cosine per candidate, returns the matching
  facet, and sorts the candidates with `TopK`. It reports the top score and
  the difference between the top two candidate scores.
- `off` returns `disabled` with no hits and does not load either graph. A
  caller's total-off ablation must omit retrieved context.

The decision graph is exported by
`scripts/build_candidate_ranker_onnx.py` to
`local/brain/models/candidate-ranking/candidate-selection.onnx`. Its SHA-256 is
`80849cdf1d4fb38784ae86997267d50d8cc4207dcb4aa7fff652b82656c14a79`. Its
operations are deterministic and contain no learned weights. The cosine score
is not a calibrated probability; the margin is a ranking gap, not confidence
that a control is correct.

Missing or altered model files produce `unavailable` and no hits. There is no
lexical or Python fallback. The ranker cannot resolve an ID, call a tool,
authorize an effect or confirm success. It returns only IDs that arrived in
the current request. The existing MiniLM adapter holds a bounded in-memory
vector cache; the candidate ranker sets it to 1,024 vectors for snapshots with
80+ candidates and several views. Cache keys are hashes of text; raw input is
not persisted by this component.

Only pass a candidate set the caller has already observed and filtered.
`limit` caps returned hits after scoring; it does not reduce encoder work on
the supplied inputs. Keep each candidate's content and facets useful to the
current task rather than passing full page dumps or unrelated interface text.
Repeated identical text shares one vector, including common role/state facets.

## Verification and evidence

From the Brain root with the project Python environment active:

```powershell
python -m pip install -r requirements-graph-export.txt
python -m scripts.build_candidate_ranker_onnx
python -m unittest tests.test_candidate_ranking -v
```

The focused suite verifies graph checksum, CPU provider, masked max, selected
view, candidate order, top-1 margin, one-candidate behavior, total-off without
inference, the real encoder path and candidate ID scoping. The LongMemEval-S
retrieval-only harness is `experiments/e31_candidate_ranking_longmemeval.py`;
it compares canonical cosine against independent session-turn views using
public benchmark evidence IDs. This is not browser action success or downstream
LLM quality. It uses no training data and its benchmark output is stored under
`local/brain/experiments/` without raw text.

No score should be assumed to improve on the baseline until the measured
retrieval result confirms it. A user supplied or current snapshot should also
be checked across visible and nonvisual candidate types before making broader
claims.

The timing-only probe `experiments/e32_candidate_ranker_cache.py` used a
synthetic 90-item snapshot with no success labels. On this Windows CPU host,
the cold request took 4.599 s including model load and artifact hashing; an
identical warm request took 5.8 ms, and a new query with the same candidate
vectors took 20.4 ms. The probe cached 94 unique vectors from 270 declared
candidate views plus queries because repeated role/state text shared cache
entries. These are host-specific process timings, not browser latency.

The one-example E31 inspection used the first record of the public
LongMemEval-S full-history split, with 53 session candidates and 550 turn
facets. Baseline recall-any@1 was 0; max-view recall-any@1 was 1. Mean-of-views
is included as an evaluator-only alternative. This is one English memory
question, not a holdout estimate, and does not establish a general retrieval
gain. The 25-example exploratory run was stopped before a report because its
CPU cost exceeded the reasonable diagnostic budget. No downstream LLM quality
was measured.
