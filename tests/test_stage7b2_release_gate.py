"""Windows cross-directory writer tests for the actual RG matrix entry gate."""

from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from base_station_fl import local_manual_approval as manual
from base_station_fl import stage7b2_release as release

from base_station_fl.stage7b2_release import MatrixBusy, release_arms, run_formal_matrix, run_serialized_jobs


def released_plan_fixture():
    """Minimal synthetic metadata for the reviewed Stage 7B-2 roster."""
    return {
        "scenarios": {"A": {}, "B": {}},
        "seeds": [7211, 7213, 7219, 7229, 7237],
        "arms": ["RB-B1-M0-AVG", "RB-B2-M0-AVG"],
        "formal_training_authorized": False,
        "planned_runs": 20,
        "formal_runs_completed": 0,
        "stage_7b3_authorized": False,
        "stage_7b4_authorized": False,
        "planned_opportunities_per_run": 100,
        "planned_clients_per_successful_opportunity": 7,
        "planned_sgd_steps_per_successful_opportunity": 560,
        "hard_communication_budget_bytes": 90_000_000_000,
    }


def _hash(value):
    return sha256(value.encode()).hexdigest()


def _wait_file(path, timeout=120):
    end = time.monotonic()+timeout
    while not path.exists():
        if time.monotonic()>end:
            raise TimeoutError(str(path))
        time.sleep(.025)


def actor(root, control, arm, token, mode):
    """Child fixture. Only an admitted callback can simulate a commit."""
    from base_station_fl.stage7b2_pf import Opportunity, OpportunityStore
    from base_station_fl.stage7b2_runner import single_writer
    # Preload the real lock implementation before the simultaneous start gate.
    del single_writer
    control.mkdir(parents=True,exist_ok=True)
    (control/f"{token}.ready").touch()
    if mode=="race":
        _wait_file(control/"start")
    answer = {}

    def prepare():
        (control/f"{token}.prepared").touch()

    def body(directory):
        (directory/"input_opened").touch(exist_ok=True)
        store = OpportunityStore(directory/"run.sqlite3",_hash(arm),_hash("v000"))
        created = False
        if store.lookup(1) is None:
            created = store.commit(Opportunity(1,"aggregated",_hash("v000"),_hash("v001"),_hash("fixture"),
                                                True,96,96,96),b"synthetic checkpoint")
        answer.update(created=created,records=store.records(),checkpoint_verified=store.resume_latest()[1]==b"synthetic checkpoint")
        (control/f"{token}.active").touch()
        if mode in ("normal_hold","crash_hold","race"):
            _wait_file(control/f"{token}.release")
        if mode=="crash_hold":
            os._exit(79)

    try:
        run_serialized_jobs(root,[(root/arm,body)],prepare=prepare)
    except MatrixBusy:
        print(json.dumps({"pid":os.getpid(),"result":"matrix_busy"}))
        return 75
    print(json.dumps({"pid":os.getpid(),"result":"admitted",**answer}))
    return 0


class MatrixScenarios:
    def __init__(self, test, parent):
        self.test=test
        self.root=parent/"matrix"
        self.control=parent/"control"
        self.children=[]

    def spawn(self, arm, token, mode):
        command=[sys.executable,"-B",str(Path(__file__).resolve()),"--actor",str(self.root),str(self.control),arm,token,mode]
        child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,encoding="utf-8",errors="replace",
                               env=os.environ|{"PYTHONIOENCODING":"utf-8","PYTHONDONTWRITEBYTECODE":"1"})
        self.children.append(child)
        return child

    def cleanup(self):
        for child in self.children:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=30)

    def finish(self,child,code):
        stdout,stderr=child.communicate(timeout=120)
        self.test.assertEqual(child.returncode,code,stderr)
        return {"pid":child.pid,"exit_code":child.returncode,"reported":json.loads(stdout) if stdout else None}

    def unchanged_denial(self,arm,token):
        self.test.assertFalse((self.root/arm).exists())
        self.test.assertFalse((self.control/f"{token}.prepared").exists())
        self.test.assertFalse((self.control/f"{token}.active").exists())
        return {"formal_input_opened":False,"writer_opened":False,"communication_bytes":0,"opportunity_commits":0}

    def ledger_count(self,arm):
        path=(self.root/arm/"run.sqlite3").resolve()
        with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as conn:
            return conn.execute("SELECT COUNT(*) FROM commits").fetchone()[0]

    def held_then_release(self,crash):
        leader=self.spawn("arm_A","A","crash_hold" if crash else "normal_hold")
        _wait_file(self.control/"A.active")
        contender=self.spawn("arm_B","B_blocked","immediate")
        blocked=self.finish(contender,75)
        no_effect=self.unchanged_denial("arm_B","B_blocked")
        (self.control/"A.release").touch()
        leader_result=self.finish(leader,79 if crash else 0)
        self.test.assertEqual(self.ledger_count("arm_A"),1)
        self.test.assertTrue((self.root/"writer.lock").exists())
        admitted=self.finish(self.spawn("arm_B","B_after","immediate"),0)
        self.test.assertEqual(self.ledger_count("arm_B"),1)
        result={"leader":leader_result,"contender":blocked,"blocked_effects":no_effect,"retry":admitted,"root_lock_file_remains":True}
        if crash:
            reopened=self.finish(self.spawn("arm_A","A_reopened","immediate"),0)
            self.test.assertFalse(reopened["reported"]["created"])
            self.test.assertTrue(reopened["reported"]["checkpoint_verified"])
            self.test.assertEqual(self.ledger_count("arm_A"),1)
            self.test.assertEqual(reopened["reported"]["records"][0]["cumulative_bytes"],96)
            result["crashed_arm_reopened"]=reopened
        return result

    def simultaneous(self):
        children=[self.spawn("arm_A","A","race"),self.spawn("arm_B","B","race")]
        roles=("A","B")
        for role in roles:
            _wait_file(self.control/f"{role}.ready")
        (self.control/"start").touch()
        end=time.monotonic()+120
        while all(child.poll() is None for child in children) and time.monotonic()<end:
            time.sleep(.025)
        losers=[i for i,child in enumerate(children) if child.poll() is not None]
        self.test.assertEqual(len(losers),1)
        loser=losers[0]
        winner=1-loser
        blocked=self.finish(children[loser],75)
        no_effect=self.unchanged_denial(f"arm_{roles[loser]}",roles[loser])
        _wait_file(self.control/f"{roles[winner]}.active")
        self.test.assertEqual(self.ledger_count(f"arm_{roles[winner]}"),1)
        self.test.assertTrue((self.control/f"{roles[winner]}.active").is_file())
        (self.control/f"{roles[winner]}.release").touch()
        admitted=self.finish(children[winner],0)
        return {"winner":admitted,"loser":blocked,"blocked_effects":no_effect,
                "simultaneous_start_gate":True,"accepted_writer_count":1}


class MatrixReleaseTests(unittest.TestCase):
    def scenario(self, name, check):
        evidence=os.environ.get("STAGE7B2_RG_LOCK_EVIDENCE_DIR")
        if evidence:
            parent=Path(evidence)/name
            parent.mkdir(parents=True,exist_ok=False)
        else:
            temporary=TemporaryDirectory(prefix="rg-lock-")
            self.addCleanup(temporary.cleanup)
            parent=Path(temporary.name)
        runner=MatrixScenarios(self,parent)
        self.addCleanup(runner.cleanup)
        observed=check(runner)
        with (parent/"result.json").open("x",encoding="utf-8") as output:
            json.dump(observed|{"platform":sys.platform,"worker_locks_supported":True},output,indent=2)
            output.write("\n")

    def test_matrix_contention_then_normal_process_release(self):
        self.scenario("normal_exit",lambda runner:runner.held_then_release(False))

    def test_windows_abnormal_exit_releases_locks_and_committed_arm_reopens(self):
        self.scenario("abnormal_exit",lambda runner:runner.held_then_release(True))

    def test_simultaneous_different_arm_paths_allow_one_writer(self):
        self.scenario("simultaneous",lambda runner:runner.simultaneous())

    def test_reviewed_matrix_is_precisely_twenty_jobs(self):
        roster=release_arms(released_plan_fixture())
        self.assertEqual(len(roster),20)
        self.assertEqual(len({stage.directory(Path("matrix")) for stage in roster}),20)
        self.assertEqual([sum(1 for row in roster if row.scenario==scene) for scene in ("A","B")],[10,10])

    def test_release_manifest_byte_change_is_rejected_before_parse(self):
        with TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "source-manifest.json"
            manifest.write_text('{"synthetic": true}', encoding="utf-8")
            approved = release.digest(manifest)
            manifest.write_text("changed after approval", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed after approval"):
                release._verify_release_sources(manifest, expected_sha256=approved)

    def test_unauthorized_request_stops_before_any_matrix_or_data_access(self):
        with (TemporaryDirectory() as temporary,
              patch.object(manual, "require_console", side_effect=ValueError("Live Windows console required")),
              patch.object(release, "_reviewed_plan") as plan,
              patch.object(release, "_read_frozen") as training_input,
              patch.object(release, "run_serialized_jobs") as writer):
            manifest = Path(temporary) / "unreadable-manifest.json"
            with self.assertRaisesRegex(ValueError, "Live Windows console"):
                run_formal_matrix("fixture", manifest)
            plan.assert_not_called()
            training_input.assert_not_called()
            writer.assert_not_called()
            self.assertFalse(manifest.exists())


if __name__=="__main__" and len(sys.argv)>1 and sys.argv[1]=="--actor":
    sys.exit(actor(Path(sys.argv[2]),Path(sys.argv[3]),*sys.argv[4:]))
