"""Single trusted operator, immutable artifacts and a durable local checkpoint history."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import secrets
import sqlite3
import time
from threading import Lock

from .training_scratch import recover as recover_training_scratch
from .checkpoints import CheckpointPair, require_execution
from .evaluation import gains, instructions
from .evaluation.completion import SCORER as COMPLETION_SCORER


@dataclass(frozen=True)
class InterruptedSession:
    scope: str
    nonce: str
    generation: int
    live: str
    fallback: str | None


class RecoveryRequired(PermissionError):
    def __init__(self, session):
        super().__init__("interrupted serving session requires operator review")
        self.session = session


@dataclass(frozen=True)
class RecoveryApproval:
    session: InterruptedSession
    target: str


@dataclass(frozen=True)
class ReleaseEvidence:
    report: bytes
    approved_sha256: str
    inputs: bytes


def _digest(value):
    if type(value) is not str or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('expected lowercase SHA-256')
    return value


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError('duplicate release field')
        result[key] = value
    return result


def _validate(report, parent, candidate, scope, generation, inputs, *, complete=False):
    required = {'parent': parent, 'candidate': candidate, 'scope': scope,
                'generation': generation, 'inputs': inputs, 'consent': True,
                'redacted': True, 'independent': True, 'shadow_passed': True}
    fields = set(required) | {'expires', 'results'}
    if complete:
        fields.add('first_token')
    if type(report) is dict and "shadow_digest" in report:
        fields.add("shadow_digest")
        _digest(report["shadow_digest"])
    if type(report) is not dict or set(report) != fields:
        raise ValueError('invalid evidence fields')
    for k, v in required.items():
        if type(report[k]) is not type(v) or report[k] != v:
            raise ValueError('evidence binding failed')
    expiry = report['expires']
    if type(expiry) is not int or not time.time() < expiry < 2**63:
        raise ValueError('invalid expiry')
    summary = _validate_scores(report, complete=complete)
    if "shadow_digest" in report:
        summary["shadow_digest"] = report["shadow_digest"]
    return expiry, summary


def _validate_scores(report, *, complete):
    summary = _check_results(report['results'])
    if complete:
        first = report['first_token']
        starts = _check_results(first)
        for mode, groups in report['results'].items():
            for group, rows in groups.items():
                for answer, initial in zip(rows, first[mode][group], strict=True):
                    if any(a and not b for a,b in zip(answer,initial,strict=True)):
                        raise ValueError('answer requires a correct first token')
        summary['first_token'] = starts
    return summary


def _check_results(results):
    if type(results) is not dict or set(results) != {'plain','catalog'}:
        raise ValueError('missing context')
    summary = {}
    for context, panels in results.items():
        if type(panels) is not dict or set(panels) != {'repair','retention','held_out'}:
            raise ValueError('missing evaluation panel')
        summary[context] = {}
        for name, rows in panels.items():
            # One [parent pass, candidate pass] per case in frozen input order.
            if type(rows) is not list or not rows:
                raise ValueError('empty panel')
            wins = kept = 0
            for row in rows:
                if type(row) is not list or len(row)!=2 or any(type(x) is not bool for x in row):
                    raise ValueError('invalid paired result')
                before, after = row
                if before and not after:
                    raise ValueError('regression')
                wins += int(after and not before)
                kept += int(before)
            if not (kept if name=='retention' else wins):
                raise ValueError('insufficient evidence')
            summary[context][name] = [len(rows), kept, wins]
    return summary


class _Journal:
    def __init__(self, path, scope, initial):
        import fcntl
        if type(scope) is not str or not re.fullmatch('[A-Za-z0-9_-]{1,64}',scope):
            raise ValueError('invalid local scope')
        self.scope = scope
        # Evidence rejection can append outside the serving lock. Do not let
        # that transaction roll back a concurrent first submission's marker.
        self._writer = Lock()
        self.db = None
        path = Path(path).resolve()
        self.owner = os.open(str(path)+'.lock', os.O_RDWR|os.O_CREAT, 0o600)
        try:
            fcntl.flock(self.owner, fcntl.LOCK_EX|fcntl.LOCK_NB)
            if initial is not None:
                _digest(initial)
                os.close(os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600))
            self.db = sqlite3.connect(path.as_uri()+'?mode=rw', uri=True, check_same_thread=False)
            self.db.execute('PRAGMA synchronous=FULL')
            self.db.execute('PRAGMA fullfsync=ON')
            if initial is not None:
                with self.db:
                    self.db.execute('''CREATE TABLE history(
                        id INTEGER PRIMARY KEY, timestamp INTEGER, scope TEXT,
                        action TEXT, live TEXT, fallback TEXT, generation INTEGER,
                        evidence TEXT, inputs TEXT, expiry INTEGER, counts TEXT, reviewed TEXT)''')
                    self._append('initial',initial,None,1)
            row=self.db.execute('SELECT scope,live,fallback,generation FROM history ORDER BY id DESC LIMIT 1').fetchone()
            if not row or row[0]!=scope:
                raise PermissionError('missing release or scope mismatch')
            _,self.live,self.fallback,self.generation=row
            first = self.db.execute("SELECT scope,action,live,generation FROM history ORDER BY id LIMIT 1").fetchone()
            if not first or first[:2] != (scope, 'initial') or first[3] != 1:
                raise PermissionError('missing initial checkpoint')
            _digest(first[2])
            self.initial = first[2]
            # Existing journals have no batch identifiers. Never infer one from
            # aggregate scores or assume a prior rejection covers new evidence.
            self.db.execute("""CREATE TABLE IF NOT EXISTS rejected_batches(
                fingerprint TEXT PRIMARY KEY, history_id INTEGER NOT NULL
                REFERENCES history(id)) WITHOUT ROWID""")
            self.db.execute("""CREATE TABLE IF NOT EXISTS serving_session(
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), nonce TEXT NOT NULL)""")
            self.armed = False
        except BaseException:
            self.close()
            raise

    def begin_serving(self):
        # One durable write before any native submission, even if later writes fail.
        if not self.armed:
            with self._writer, self.db:
                entry = self.db.execute("INSERT INTO serving_session VALUES(1,?)", (secrets.token_hex(32),))
                if entry.rowcount != 1:
                    raise RuntimeError("serving session was not recorded")
            self.armed = True

    def end_serving(self):
        if self.armed:
            with self.db:
                self.db.execute("DELETE FROM serving_session")
            self.armed = False

    def recovery_target(self, approval):
        row = self.db.execute("SELECT nonce FROM serving_session").fetchone()
        if row is None:
            if approval is not None:
                raise PermissionError("stale recovery approval")
            return self.live
        session = InterruptedSession(self.scope, _digest(row[0]), self.generation,
                                     self.live, self.fallback)
        if approval is None:
            raise RecoveryRequired(session)
        if (type(approval) is not RecoveryApproval or type(approval.session) is not InterruptedSession
                or session != approval.session or type(approval.target) is not str
                or approval.target not in (self.live, self.fallback)):
            raise PermissionError("invalid recovery approval")
        return approval.target

    def close(self):
        if self.db is not None:
            self.db.close()
        os.close(self.owner)

    def rejected_batch(self, fingerprint):
        _digest(fingerprint)
        return self.db.execute(
            "SELECT 1 FROM rejected_batches WHERE fingerprint=?", (fingerprint,)
        ).fetchone() is not None

    def _append(self, action, live, fallback, generation, evidence=None, inputs=None, expiry=None, counts=None, reviewed=None, *, learning_expires=None, rejected_batch=None):
        with self._writer, self.db:
            entry = self.db.execute('INSERT INTO history VALUES(NULL,?,?,?,?,?,?,?,?,?,?,?)',
                            (time.time_ns(),self.scope,action,live,fallback,generation,
                             evidence,inputs,expiry,json.dumps(counts),reviewed))
            if entry.rowcount != 1:
                raise RuntimeError("release transition was not recorded")
            if action in ("recover_live", "recover_fallback"):
                if self.db.execute("DELETE FROM serving_session").rowcount != 1:
                    raise RuntimeError("interrupted session was not cleared")
            if rejected_batch is not None:
                _digest(rejected_batch)
                if generation != self.generation or live != self.live:
                    raise PermissionError("stale rejected batch")
                self.db.execute("INSERT INTO rejected_batches VALUES(?,?)",
                                (rejected_batch, entry.lastrowid))
            if action != "initial" and generation != self.generation:
                self.db.execute("DELETE FROM rejected_batches")
            if action == "activate":
                # Check after acquiring the SQLite writer lock. Raising here rolls
                # back the uncommitted row and leaves both serving slots untouched.
                now = time.time()
                if expiry <= now:
                    raise PermissionError("stale checkpoint evidence")
                if learning_expires is not None and (
                    type(learning_expires) not in (int, float)
                    or not math.isfinite(learning_expires)
                    or learning_expires <= now
                ):
                    raise PermissionError("expired learning authority")
        self.live,self.fallback,self.generation=live,fallback,generation

    def prior_obligations(self, parent):
        # A rollback selects the fallback's activation, never the rejected branch.
        row = self.db.execute(
            "SELECT counts FROM history WHERE action='activate' AND live=? "
            "ORDER BY id DESC LIMIT 1", (parent,)
        ).fetchone()
        if row is None:
            if parent != self.initial:
                raise ValueError("missing parent activation")
            return [], []
        counts = json.loads(row[0], object_pairs_hook=_unique)
        if type(counts) is not dict:
            raise ValueError("invalid activation summary")
        return counts.get(gains.KEY, []), counts.get(gains.DEMO, [])

    def prior_gains(self, parent, *, demonstrations=False):
        independent, demos = self.prior_obligations(parent)
        return demos if demonstrations else independent

    def evaluate(self,parent,candidate,evidence,*,execution=None):
        digest=None
        try:
            if type(evidence) is not ReleaseEvidence or type(evidence.report) is not bytes:
                raise ValueError('missing review')
            digest=sha256(evidence.report).hexdigest()
            if digest!=_digest(evidence.approved_sha256) or type(evidence.inputs) is not bytes or not evidence.inputs:
                raise ValueError('unapproved report')
            inputs=sha256(evidence.inputs).hexdigest()
            report=json.loads(evidence.report,object_pairs_hook=_unique)
            manifest=json.loads(evidence.inputs,object_pairs_hook=_unique)
            complete = type(manifest) is dict and 'completion' in manifest
            if complete and ('protocol' not in manifest or manifest.pop('completion') != COMPLETION_SCORER):
                raise ValueError('invalid completion protocol')
            expiry,counts=_validate(report,parent,candidate,self.scope,self.generation,inputs,complete=complete)
            # The automatic worker pins the full protocol in addition to prompt IDs.
            # Legacy manual journals can still consume their original two contexts.
            if type(manifest) is dict and 'protocol' in manifest:
                _digest(manifest.pop('protocol'))
            if type(manifest) is dict and "instruction_pairs" in manifest:
                indices = manifest.pop("instruction_pairs")
                instructions.validate_indices(indices, complete, report["results"])
                for groups in report["results"].values():
                    if not instructions.passed(instructions.summarize(indices, groups)):
                        raise ValueError("matched instruction failure")
            demos = type(manifest) is dict and gains.DEMO in manifest
            if demos:
                demo_bindings = manifest.pop(gains.DEMO)
            tracked = type(manifest) is dict and gains.KEY in manifest
            if tracked:
                bindings = manifest.pop(gains.KEY)
            if type(manifest) is not dict or set(manifest)!={'plain','catalog'}:
                raise ValueError('invalid input manifest')
            for context, panels in manifest.items():
                if type(panels) is not dict or set(panels)!=set(counts[context]):
                    raise ValueError('missing input panel')
                seen=set()
                for name,ids in panels.items():
                    if type(ids) is not list or len(ids)!=counts[context][name][0]:
                        raise ValueError('incomplete results')
                    for case in ids:
                        if _digest(case) in seen:
                            raise ValueError('repeated input')
                        seen.add(case)
            required, required_demos = self.prior_obligations(parent)
            if tracked:
                counts[gains.KEY] = gains.coverage(manifest, bindings, complete, required, report)
            elif required:
                raise ValueError("missing prior gain evidence")
            if demos:
                counts[gains.DEMO] = gains.coverage(
                    manifest, demo_bindings, complete, required_demos, report, demonstrations=True)
            elif required_demos:
                raise ValueError("missing prior demonstration evidence")
            if execution is not None:
                counts["execution"] = execution
            return digest,inputs,expiry,counts
        except (ValueError,RecursionError):
            self._append('reject',self.live,self.fallback,self.generation,digest,reviewed=candidate)
            raise PermissionError('checkpoint evidence rejected') from None

    def activate(self,parent,candidate,decision,*,learning_expires=None):
        if parent!=self.live or self.fallback is not None:
            raise PermissionError('stale checkpoint evidence')
        self._append('activate',candidate,parent,self.generation+1,*decision,reviewed=candidate,
                     learning_expires=learning_expires)

    def check_execution(self, slot):
        # A retirement, veto or rollback can follow the original approval.
        row = self.db.execute(
            "SELECT counts FROM history WHERE action='activate' AND live=? "
            "ORDER BY id DESC LIMIT 1", (slot.digest,)
        ).fetchone()
        if row:
            counts = json.loads(row[0], object_pairs_hook=_unique)
            if type(counts) is not dict:
                raise PermissionError("invalid execution record")
            # Legacy and manually reviewed releases may lack a precision binding.
            if "execution" in counts:
                require_execution(slot.engine, counts["execution"])

    def transition(self,action,live,other):
        if (live,other)!=(self.live,self.fallback):
            raise RuntimeError('release history mismatch')
        self._append(action,live if action=='retire' else other,None,self.generation+1)


def open_release(path, *, scope, artifacts, initial=None, recovery=None, **config):
    """Create once with a trusted initial SHA-256. Omit initial to recover."""
    if recovery is not None and initial is not None:
        raise ValueError("cannot recover a new journal")
    journal=_Journal(path,scope,initial)
    pair=None
    try:
        target = journal.recovery_target(recovery)
        pair=CheckpointPair(artifacts[target],_journal=journal,**config)
        if pair.active_digest!=target:
            raise ValueError('active checkpoint digest mismatch')
        journal.check_execution(pair._live)
        if target == journal.live and journal.fallback is not None:
            pair.stage(artifacts[journal.fallback],expected=journal.fallback)
            journal.check_execution(pair._other)
            pair._state='switched'
        recover_training_scratch(journal)
        if recovery is not None:
            # Commit review and consume the interruption together after validation.
            rollback = target != journal.live
            journal._append("recover_fallback" if rollback else "recover_live",
                            target, None if rollback else journal.fallback,
                            journal.generation + int(rollback), reviewed=journal.live)
        return pair
    except BaseException:
        if pair is None:
            journal.close()
        else:
            pair.close()
        raise
