"""Maintenance tasks from unmodified Brain sources with separate Docker graders.

Reference repairs qualify the grader only. They are never candidate training
data and are never placed in an agent's workspace.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import uuid

from braincore.paths import BRAIN_ROOT

DOCKER_IMAGE = "python@sha256:65bd3d9f1d7fa268dd1909973ba7eb4bdf41f6dcf2cfbe76ba9528b170f3fd79"
TASKS = (
    {
        "id": "style_digest_identity", "family": "style_evidence_identity",
        "allowed_files": ["braincore/style_memory.py"],
        "public_tests": ["test_behavior_style.py"],
        "prompt": (
            "Fix case-sensitive evidence identity in StyleMemory. A SHA-256 hex digest denotes the "
            "same evidence regardless of letter case. Repeating that digest with different capitalization "
            "must not create distinct observations or prematurely satisfy the learning threshold. "
            "Handle existing uppercase or mixed-case rows as well as new observations, without deleting "
            "stored evidence or changing another owner's data. Conflicting feedback for the same "
            "owner/dimension/digest must be marked conflict even when letter case differs. Recall must "
            "count distinct case-insensitive hashes, including legacy duplicate representations. "
            "Preserve the existing interaction threshold, time window, owner isolation and valid behavior."
        ),
    },
    {
        "id": "graph_encoder_contract", "family": "encoder_vector_integrity",
        "allowed_files": ["braincore/graph.py"],
        "public_tests": ["test_graph.py"],
        "prompt": (
            "Harden ConceptPerceiver's encoder boundary. encode_passages must return exactly one "
            "embedding per supplied description; reject short or excess batches immediately with "
            "ValueError. Embeddings must be nonempty, finite numeric sequences of one consistent "
            "dimension; a query with mismatched dimension or nonfinite elements must also raise "
            "ValueError, including segmented/batch query paths. Make _cosine numerically stable "
            "for very large and very small finite magnitudes, e.g. 1e200 and 1e-200, while retaining "
            "0.0 for a zero vector and conventional cosine for valid vectors. Reject unequal vector "
            "lengths instead of silently truncating zip. Preserve concept IDs, thresholds, ranking, "
            "tie order, and all unrelated graph behavior. Do not add dependencies."
        ),
    },
    {
        "id": "policy_resource_consistency", "family": "policy_aggregate_consistency",
        "allowed_files": ["braincore/policy.py"],
        "public_tests": ["test_policy.py"],
        "prompt": (
            "Fix StructuredPolicy.from_dict accepting internally inconsistent resource aggregates. "
            "If token_samples is zero, token_sum must also be zero; if latency_samples is zero, "
            "latency_sum_ms must also be zero. Reject either contradiction with ValueError. "
            "Keep accepting zero totals with positive observation counts, because zero measured "
            "usage/latency is valid. Preserve existing schema/type/finite/range checks, normal "
            "round trips, immutable caller input, and policy choice behavior."
        ),
    },
)


REGRESSIONS = {
    "style_digest_identity": '''import sqlite3
from types import SimpleNamespace
import unittest
from braincore.style_memory import StyleMemory

class Regression(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:')
        self.memory = StyleMemory(self.db, minimum_interactions=2)
    def tearDown(self):
        self.db.close()
    def observe(self, digest, value='value.concise', owner='owner.one'):
        signal = SimpleNamespace(source_kind='interaction_feedback', concept_id='concept.response_style', value_id=value)
        return self.memory.observe(owner=owner, conversation_id=None, signals=[signal], content_hash=digest, observed_at='2026-12-20T12:00:00Z')
    def legacy(self, digest, value='value.concise', owner='owner.one'):
        self.db.execute("INSERT INTO style_observations VALUES(?,?,?,?,?,?,?,'active')", (owner,digest,'','concept.response_style',value,digest,'2026-12-20T12:00:00.000000+00:00'))
        self.db.commit()
    def recall(self, owner='owner.one'):
        return self.memory.recall(owner, '2026-12-21T12:00:00Z')
    def test_case_variants_are_one_observation(self):
        self.assertEqual(self.observe('ab'*32),1)
        self.assertEqual(self.observe('AB'*32),0)
        self.assertEqual(self.db.execute('SELECT count(*) FROM style_observations').fetchone()[0],1)
        self.assertEqual(self.recall(),())
    def test_legacy_uppercase_is_not_duplicated(self):
        self.legacy('AB'*32)
        self.assertEqual(self.observe('ab'*32),0)
        self.assertEqual(self.db.execute('SELECT count(*) FROM style_observations').fetchone()[0],1)
    def test_legacy_duplicate_cases_do_not_meet_threshold(self):
        self.legacy('ab'*32)
        self.legacy('AB'*32)
        self.assertEqual(self.recall(),())
        self.assertEqual(self.db.execute('SELECT count(*) FROM style_observations').fetchone()[0],2)
    def test_conflict_marks_legacy_row(self):
        self.legacy('AB'*32)
        self.assertEqual(self.observe('ab'*32,'value.detailed'),0)
        self.assertEqual(self.db.execute('SELECT state FROM style_observations').fetchone()[0],'conflict')
    def test_distinct_evidence_and_owner_isolation(self):
        self.observe('ab'*32)
        self.observe('cd'*32)
        self.assertEqual(self.recall()[0].repeated_interactions,2)
        self.assertEqual(self.recall('owner.two'),())
        self.assertEqual(self.observe('AB'*32,owner='owner.two'),1)
    def test_invalid_digest_is_still_rejected(self):
        with self.assertRaises(ValueError): self.observe('zz'*32)
''',
    "graph_encoder_contract": '''import math
import unittest
from braincore.graph import ConceptPerceiver

class Encoder:
    def __init__(self, passages, query=(1.0,0.0)): self.passages,self.query=passages,query
    def encode_passages(self,texts): return self.passages
    def encode_query(self,text): return self.query

class Regression(unittest.TestCase):
    def test_short_batch_is_rejected_at_construction(self):
        with self.assertRaises(ValueError): ConceptPerceiver(Encoder([(1,0)]),{'concept.a':'a','concept.b':'b'})
    def test_excess_batch_is_rejected(self):
        with self.assertRaises(ValueError): ConceptPerceiver(Encoder([(1,0),(0,1)]),{'concept.a':'a'})
    def test_empty_embedding_is_rejected(self):
        with self.assertRaises(ValueError): ConceptPerceiver(Encoder([()]),{'concept.a':'a'})
    def test_nonfinite_passage_is_rejected(self):
        for value in (float('nan'),float('inf'),-float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError): ConceptPerceiver(Encoder([(value,0)]),{'concept.a':'a'})
    def test_passage_dimensions_are_consistent(self):
        with self.assertRaises(ValueError): ConceptPerceiver(Encoder([(1,0),(1,0,0)]),{'concept.a':'a','concept.b':'b'})
    def test_bad_query_is_rejected(self):
        for query in ((1,),(),(float('nan'),0),(float('inf'),0)):
            p=ConceptPerceiver(Encoder([(1,0)],query),{'concept.a':'a'})
            with self.subTest(query=query), self.assertRaises(ValueError): p.perceive('hello')
    def test_segment_query_dimensions_are_checked(self):
        class BatchEncoder(Encoder):
            def encode_queries(self,texts): return [(1,) for _ in texts]
        p=ConceptPerceiver(BatchEncoder([(1,0)]),{'concept.a':'a'})
        with self.assertRaises(ValueError): p.perceive_segments('one. two')
    def test_cosine_extreme_finite_scales(self):
        for scale in (1e200,1e-200,1.0):
            with self.subTest(scale=scale):
                self.assertAlmostEqual(ConceptPerceiver._cosine([scale,scale],[scale,scale]),1.0,places=12)
                self.assertAlmostEqual(ConceptPerceiver._cosine([scale,0],[0,scale]),0.0,places=12)
                self.assertAlmostEqual(ConceptPerceiver._cosine([scale,0],[-scale,0]),-1.0,places=12)
    def test_cosine_unequal_dimensions_rejected(self):
        with self.assertRaises(ValueError): ConceptPerceiver._cosine([1,0],[1])
    def test_zero_vector_stays_zero(self):
        self.assertEqual(ConceptPerceiver._cosine([0,0],[1,0]),0.0)
    def test_valid_rank_and_ties_unchanged(self):
        p=ConceptPerceiver(Encoder([(1,0),(1,0)]),{'concept.b':'b','concept.a':'a'})
        self.assertEqual([hit.node_id for hit in p.perceive('hello')],['concept.a','concept.b'])
''',
    "policy_resource_consistency": '''import copy
import unittest
from braincore.policy import StructuredPolicy, PolicyState, VerifiedOutcome

class Regression(unittest.TestCase):
    def payload(self):
        policy=StructuredPolicy()
        policy.update(VerifiedOutcome(PolicyState('single','sparse'),'top3_global',1,1,'independent_tool',True))
        return policy.to_dict()
    def test_tokens_without_observations_rejected(self):
        value=self.payload(); value['cells'][0]['token_sum']=1
        with self.assertRaises(ValueError): StructuredPolicy.from_dict(value)
    def test_latency_without_observations_rejected(self):
        value=self.payload(); value['cells'][0]['latency_sum_ms']=0.01
        with self.assertRaises(ValueError): StructuredPolicy.from_dict(value)
    def test_positive_counts_allow_zero_totals(self):
        value=self.payload(); value['cells'][0]['token_samples']=1; value['cells'][0]['latency_samples']=1
        self.assertEqual(StructuredPolicy.from_dict(value).to_dict(),value)
    def test_regular_round_trip_and_input_immutable(self):
        value=self.payload(); before=copy.deepcopy(value)
        restored=StructuredPolicy.from_dict(value)
        self.assertEqual(restored.to_dict(),value)
        self.assertEqual(value,before)
    def test_existing_boolean_and_nonfinite_rejections(self):
        for field,bad in [('token_samples',True),('latency_sum_ms',float('nan')),('token_sum',-1)]:
            value=self.payload(); value['cells'][0][field]=bad
            with self.subTest(field=field), self.assertRaises(ValueError): StructuredPolicy.from_dict(value)
''',
}


GRADER = '''import contextlib, io, json, sys, unittest
sys.path.insert(0,'/candidate')
class CountedResult(unittest.TextTestResult):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.failed_ids,self.error_ids,self.skipped_ids=set(),set(),set()
    def addFailure(self,test,err):
        self.failed_ids.add(test.id()); super().addFailure(test,err)
    def addError(self,test,err):
        self.error_ids.add(test.id()); super().addError(test,err)
    def addSkip(self,test,reason):
        self.skipped_ids.add(test.id()); super().addSkip(test,reason)
    def addSubTest(self,test,subtest,err):
        if err is not None:
            (self.failed_ids if issubclass(err[0],test.failureException) else self.error_ids).add(test.id())
        super().addSubTest(test,subtest,err)
def run_suite(start, pattern):
    try:
        suite=unittest.TestLoader().discover(start,pattern=pattern)
        sink=io.StringIO()
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            result=unittest.TextTestRunner(stream=sink,verbosity=0,resultclass=CountedResult).run(suite)
        total=result.testsRun
        errors=len(result.error_ids)
        failures=len(result.failed_ids-result.error_ids)
        skipped=len(result.skipped_ids-result.failed_ids-result.error_ids)
        return {'total':total,'passed':total-failures-errors-skipped,
                'failures':failures,'errors':errors,'skipped':skipped,
                'success':result.wasSuccessful() and total>0 and not result.skipped}
    except Exception:
        return {'total':0,'passed':0,'failures':0,'errors':1,'skipped':0,'success':False}
original=run_suite('/harness/original/tests','test_*.py')
regression=run_suite('/harness/regression','test_*.py')
print(json.dumps({'original':original,'regression':regression}))
'''


def task_by_id(task_id: str) -> dict:
    return next(task for task in TASKS if task["id"] == task_id)


def build_snapshot(task_id: str, destination: Path, brain_root: Path = BRAIN_ROOT) -> dict:
    task = task_by_id(task_id)
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copytree(brain_root / "braincore", destination / "braincore", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(brain_root / "data/universal", destination / "data/universal")
    (destination / "tests").mkdir()
    for name in task["public_tests"]:
        shutil.copy2(brain_root / "tests" / name, destination / "tests" / name)
    (destination / "AGENTS.md").write_text(
        "# Isolated Brain maintenance task\nWork only in this snapshot. Use Python's unittest. "
        "Preserve existing tests and data; new tests may be added. No network, installs, "
        "subagents or reads of parent directories and other experiment runs.\n", encoding="utf-8")
    return {"task_id": task_id, "source": "current Brain source without injected mutations"}


def grade(task_id: str, workspace: Path, output_dir: Path) -> dict:
    task = task_by_id(task_id)
    output_dir.mkdir(parents=True, exist_ok=False)
    harness = output_dir / "harness"
    (harness / "original/tests").mkdir(parents=True)
    (harness / "regression").mkdir()
    for name in task["public_tests"]:
        shutil.copy2(BRAIN_ROOT / "tests" / name, harness / "original/tests" / name)
    shutil.copytree(BRAIN_ROOT / "data/universal", harness / "original/data/universal")
    (harness / "regression/test_regression.py").write_text(REGRESSIONS[task_id], encoding="utf-8")
    (harness / "run.py").write_text(GRADER, encoding="utf-8")
    files = {str(path.relative_to(harness)): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in harness.rglob("*") if path.is_file()}
    grader_sha = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    name = "loran-grade-" + uuid.uuid4().hex[:12]
    command = ["docker", "run", "--rm", "--name", name, "--network", "none", "--memory", "256m",
               "--cpus", "1", "--pids-limit", "64", "--read-only", "--cap-drop", "ALL",
               "--security-opt", "no-new-privileges", "--tmpfs", "/tmp:rw,nosuid,size=32m",
               "--env", "PYTHONDONTWRITEBYTECODE=1", "--mount", f"type=bind,source={workspace.resolve()},target=/candidate,readonly",
               "--mount", f"type=bind,source={harness.resolve()},target=/harness,readonly",
               DOCKER_IMAGE, "python", "/harness/run.py"]
    receipt = {"task_id": task_id, "status": "grader_failed", "checks_passed": 0, "checks_total": 0,
               "grader_sha256": grader_sha, "docker_image": DOCKER_IMAGE,
               "original_success": False, "regression_success": False}
    try:
        completed = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", timeout=50)
        receipt["exit_code"] = completed.returncode
        if completed.returncode == 0:
            data = json.loads(completed.stdout.strip())
            for group in ("original", "regression"):
                result = data[group]
                if set(result) != {"total", "passed", "failures", "errors", "skipped", "success"}:
                    raise ValueError("invalid grader result")
                if type(result["success"]) is not bool or any(type(result[key]) is not int or result[key] < 0
                       for key in ("total", "passed", "failures", "errors", "skipped")):
                    raise ValueError("invalid grader counts")
                if result["total"] < 1 or result["passed"]+result["failures"]+result["errors"]+result["skipped"] != result["total"]:
                    raise ValueError("inconsistent grader counts")
                receipt[group] = result
                receipt[group + "_success"] = result["success"]
            receipt["checks_total"] = data["original"]["total"] + data["regression"]["total"]
            receipt["checks_passed"] = data["original"]["passed"] + data["regression"]["passed"]
            receipt["status"] = "passed" if all(data[group]["success"] for group in ("original", "regression")) else "failed"
    except subprocess.TimeoutExpired:
        receipt["error_class"] = "grader_timeout"
        subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
    except (OSError, ValueError, KeyError, TypeError):
        receipt["error_class"] = "grader_unavailable_or_invalid_receipt"
    (output_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def apply_reference_repair(task_id: str, workspace: Path) -> None:
    """A local grader-control repair, excluded from any model dataset."""
    path = workspace / task_by_id(task_id)["allowed_files"][0]
    code = path.read_text(encoding="utf-8")
    if task_id == "policy_resource_consistency":
        code = code.replace("key = (state.key(), action)\n            if key in policy._cells:",
                            "if (token_samples == 0 and token_sum != 0) or (latency_samples == 0 and latency_sum != 0):\n"
                            "                raise ValueError('resource totals require observations')\n"
                            "            key = (state.key(), action)\n            if key in policy._cells:")
    elif task_id == "style_digest_identity":
        code = code.replace("timestamp = instant(observed_at)", "content_hash = content_hash.lower()\n        timestamp = instant(observed_at)")
        code = code.replace("AND interaction_id=? AND dimension=?", "AND lower(interaction_id)=? AND dimension=?")
        code = code.replace("count(DISTINCT interaction_id)", "count(DISTINCT lower(interaction_id))")
        code = code.replace("count(DISTINCT evidence_hash)", "count(DISTINCT lower(evidence_hash))")
    elif task_id == "graph_encoder_contract":
        code = code.replace("encoded = encoder.encode_passages([phrase for _, phrase in flat])",
                            "encoded = list(encoder.encode_passages([phrase for _, phrase in flat]))\n"
                            "        if len(encoded) != len(flat):\n            raise ValueError('encoder batch length mismatch')\n"
                            "        encoded = [self._checked_vector(vector) for vector in encoded]\n"
                            "        if len({len(vector) for vector in encoded}) != 1:\n            raise ValueError('encoder dimension mismatch')")
        start = code.index("    @staticmethod\n    def _cosine(")
        end = code.index("\n\n@dataclass", start)
        code = code[:start] + '''    @staticmethod
    def _checked_vector(value):
        try:
            values = tuple(float(item) for item in value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError('invalid embedding') from error
        if not values or not all(math.isfinite(item) for item in values):
            raise ValueError('embedding must be finite and nonempty')
        return values

    @staticmethod
    def _cosine(left, right):
        left = ConceptPerceiver._checked_vector(left)
        right = ConceptPerceiver._checked_vector(right)
        if len(left) != len(right):
            raise ValueError('embedding dimension mismatch')
        left_scale, right_scale = max(map(abs,left)), max(map(abs,right))
        if left_scale == 0 or right_scale == 0:
            return 0.0
        a, b = [x/left_scale for x in left], [x/right_scale for x in right]
        return sum(x*y for x,y in zip(a,b)) / (math.sqrt(sum(x*x for x in a))*math.sqrt(sum(y*y for y in b)))
''' + code[end:]
    else:
        raise ValueError("unknown reference repair")
    path.write_text(code, encoding="utf-8")
