# Semantic context retrieval (experimental)

`braincore.semantic_context.SemanticContext` provides reusable, local vector
ranking for arbitrary query and candidate text. It is an encoder and retrieval
component only: it does not plan, reason, learn from conversations, or replace
the configured NVIDIA model that generates language in this lab. It is not the
archived MSC memory-attribution experiment, whose trained component is a narrow
same-speaker attribution head.

## Contract and behavior

```python
from braincore.semantic_context import SemanticContext

semantic = SemanticContext()  # no model load yet
result = semantic.rank(
    "Como retomo o trabalho mantendo o contexto?",
    {"skill": "Reabrir uma tarefa em outra sessão com as decisões anteriores."},
    limit=5,
)
```

The result contains `status` (`ok` or `unavailable`), a model identifier with
the pinned revision, and `hits` with only candidate IDs and cosine scores.
Scores use normalized 384-dimensional ONNX embeddings and are sorted by score,
then ID for stable ties. The method does not apply keyword, site, phrase,
intent, or task-specific rules. It has no lexical fallback: missing or
corrupted artifacts produce `status: unavailable` with an error code.

The context object loads on its first non-empty request and should be reused
within the caller's process. A per-object LRU holds at most 128 float vectors
under SHA-256 keys; raw query and candidate strings are not cached or written
to disk. The cache is in memory only. Callers handling separate owners should
create separate instances and candidate sets.

## Model and artifacts

- Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
- ONNX source: [Qdrant model card at the pinned revision](https://huggingface.co/Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q/tree/faf4aa4225822f3bc6376869cb1164e8e3feedd0),
  revision `faf4aa4225822f3bc6376869cb1164e8e3feedd0`.
- License shown by the source model card: Apache-2.0.
- ONNX encoder: 235,052,644 bytes, SHA-256
  `634d0f66c29dc934c8fa72b8a4fe91dd4d420a22f1d82a241058d4316e659a99`.
- Tokenizer: 17,083,009 bytes, SHA-256
  `fa685fc160bbdbab64058d4fc91b60e62d207e8dc60b9af5c002c5ab946ded00`.
- Vector size: 384. FastEmbed describes this model as multilingual and
  truncating input at 128 tokens; no task-specific query prefixes are used.
- The complete tokenizer/config/ONNX set has expected size and SHA-256 values
  pinned in `braincore/semantic_artifacts.py`.

This is the existing local encoder already used in the Brain lab, not a new
training run. The runtime points to the pinned snapshot under
`local/brain/runtime/fastembed-cache/`, verifies file size and SHA-256, requests the
CPU execution provider, and sets FastEmbed's `local_files_only=True`. Runtime
inference does not contact the network. Model files, generated reports, and
local state stay in `local/`.

## Preparation and verification

From the Brain root, with the project Python environment active:

```powershell
python scripts\prepare_semantic_context.py
```

This command is an offline check. To explicitly fetch only the file allowlist
from the pinned public revision, use:

```powershell
python scripts\prepare_semantic_context.py --fetch
```

The dependency versions used for the adapter are pinned in
`requirements.txt` (`fastembed==0.10.0`, `onnxruntime==1.32.0`). Focused
tests and the full Brain suite are run from the Brain root with:

```powershell
python -m unittest tests.test_semantic_context -v
python -m unittest discover -s tests -q
```

## Evidence and limitations

Local verification used `project Python environment` and the CPU execution provider. The
artifact checker verified all five pinned files, including the 235,052,644-byte
ONNX graph and tokenizer hashes above. A real request returned 384-dimensional
embeddings. On this Windows host, the first request with three candidates took
2.37 s wall / 2.11 s process CPU, including artifact hashing and model load; a
repeat with all four texts cached took 0.0001 s. These are one-host timings,
not a performance guarantee. The local preparation command with `--fetch`
completed its pinned snapshot check; runtime itself uses no network.

A small Portuguese spot-check compared cosine ranking to a plain exact-token
Jaccard baseline (lowercased token sets with a fixed common-word stop list).
The cases are evaluation data only and are not present in runtime logic:

| Query area | Positive paraphrase score/rank | Hard negative score/rank | Other-topic separation |
| --- | --- | --- | --- |
| Retomar uma tarefa com contexto | 0.505, rank 2 | Contradição com palavras muito parecidas: 0.572, rank 1 | Calendário 0.237; cópia de arquivos 0.229; xadrez 0.155 |
| Xadrez e proteção do rei | 0.619, rank 1 | Uso de “rei” e “regras” em contexto legislativo: 0.245, rank 3 | Navegador 0.021; outra paráfrase de xadrez 0.514 |
| Agenda e avisos de reunião | 0.701, rank 1 | Cancelar e não avisar: 0.602, rank 2 | Refeição 0.375; catálogo 0.187 |

The lexical baseline ranked the hard negative first in all three queries. It
put the positive paraphrase below two less-relevant candidates in the chess
query and last in the agenda query. The vector model separated unrelated
topics well in these probes, but it did not resolve the first query's
contradiction and kept the negated agenda candidate fairly close.

An ONNX multilingual-E5-small retrieval model from the [official intfloat
repository at revision
`614241f622f53c4eeff9890bdc4f31cfecc418b3`](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3)
was also tried with generic query/passage prefixes. On the same probes,
unrelated candidates clustered around 0.82–0.86 cosine and the hard negative
still ranked first in the first and third queries, so it was not selected.
Its unused local cache remains under `local/brain/runtime/fastembed-cache/`; it is
not referenced by runtime code. This small check is not a benchmark or proof
of broad Portuguese quality.

The missing-model test points the component at an empty temporary root and
confirms an explicit `unavailable` result with no lexical fallback. Focused
tests: 5 passed. Full Brain suite: 155 tests ran, with one repeatable failure
outside this change in
`test_browser_observation.BrowserObservationTests.test_visual_selection_changes_revision_but_cursor_and_clock_noise_do_not`.

Similarity is a ranking signal, not a truth or contradiction detector. In
particular, this bi-encoder can rank a lexically close negation above a
positive paraphrase. These measurements do not establish general reasoning,
task planning, learning from experience, or production readiness.
