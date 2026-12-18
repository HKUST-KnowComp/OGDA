"""Offline construction with scripted visits (a fake run_agent): the Verifier's revised Schema and profile, its
corrections, Files that it drops, and the grouping of Files into families."""

import copy
import json
from pathlib import Path

import pytest

from ogda import construction as construction_module
from ogda.agent import Visit
from ogda.construction import ADDED_NOTE, BUCKET_NOTE, LEFT_OUT_NOTE, Construction, ConstructionConfig
from ogda.llm import LLMError, ScriptedClient
from ogda.ontology import OntologyStore
from ogda.prompts import GROUPER, VERIFIER

EMPTY = {"claims": [], "summary": "", "unresolved": []}
PROFILE = "One row per item. Read with pandas.read_csv(LAKE_ROOT / 'data.csv', nrows=2): 2 rows. " * 5


class Agents:
    """Scripted visits by kind. Each visit takes the next list of attempts; an attempt is an answer or a function of
    the task and the tools that returns one. An attempt that `validate` rejects is recorded as a correction and the
    next attempt follows; a visit whose attempts all fail ends without an answer. A Proposer visit in Schema
    enrichment without a script submits no Claims."""

    def __init__(self, grouper=(), proposer=(), verifier=()):
        self.script = {"grouper": list(grouper), "proposer": list(proposer), "verifier": list(verifier)}
        self.tasks = {"grouper": [], "proposer": [], "verifier": []}
        self.corrections = []

    def __call__(self, llm, *, role, instructions, task, validate, artifact_root, tools=(), **kwargs):
        kind = "grouper" if instructions == GROUPER else "verifier" if instructions == VERIFIER else "proposer"
        assert role == ("verifier" if kind == "verifier" else "proposer")
        task = json.loads(task)
        self.tasks[kind].append(task)
        if self.script[kind]:
            attempts = self.script[kind].pop(0)
        else:
            assert kind == "proposer" and task["stage"] == "schema_enrichment", f"Unscripted {kind} visit"
            attempts = [EMPTY]
        for attempt in attempts:
            answer = attempt(task, {t.name: t for t in tools}) if callable(attempt) else attempt
            try:
                validate(answer)
            except ValueError as error:
                self.corrections.append((kind, str(error)))
                continue
            return Visit(answer, 1, Path(artifact_root))
        return Visit(None, len(attempts), Path(artifact_root))


def run(tmp_path, agents, monkeypatch, files=None):
    """Start a construction of `files` (or resume one), with `agents` as run_agent, and run it."""
    monkeypatch.setattr(construction_module, "run_agent", agents)
    store = OntologyStore(tmp_path / "build" / "ontology")
    construction = Construction(store, ScriptedClient(lambda role, system, prompt: {"entries": []}),
                                ConstructionConfig(), scratch_root=tmp_path / "scratch", log_root=tmp_path / "build" / "logs")
    if files is not None:
        for name, text in files.items():
            (tmp_path / "source" / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / "source" / name).write_text(text)
        construction.start("lake", tmp_path / "source")
    return store, construction.run()


def events(tmp_path, name):
    lines = (tmp_path / "build" / "logs" / "construction.jsonl").read_text().splitlines()
    return [event for event in map(json.loads, lines) if event["event"] == name]


def grouping(*families):
    return {"families": [{"members": list(members), "reason": "One layout"} for members in families]}


def field(schema_id, column, dtype="string"):
    return {"id": f"{schema_id}.{column}", "name": column, "column": column, "dtype": dtype}


def proposal(tables, origin="inferred", documentation=(), dispositions=()):
    schema = {"id": "data", "description": "Items", "origin": origin, "documentation": list(documentation),
              "fields": [field("data", "id"), field("data", "value", "integer")]}
    mapped = [{"path": t["path"], "status": "mapped", "complete": True, "table_ids": [t["id"]]} for t in tables]
    return {"claims": [{"kind": "schema", "payload": {"schema": schema, "tables": tables}}], "summary": "Items",
            "unresolved": [], "file_dispositions": mapped + list(dispositions)}


def table(table_id, path, end_row=None):
    return {"id": table_id, "path": path, "header_row": 0, "start_row": 1, "end_row": end_row}


def verdict(change, status="verified", notes="Checked the Files"):
    """A Verifier answer for the one outstanding Claim: its payload passed through `change`, which may edit it."""
    def answer(task, tools):
        [claim] = task["claims"]
        payload = copy.deepcopy(claim["payload"])
        value = {"claim_id": claim["id"], "status": status, "notes": notes, "evidence_refs": []}
        revised = change(payload)
        if revised is not None:
            value["revised"] = revised
        return {"verdicts": [value]}
    return answer


def profiled(payload, **table_changes):
    payload["schema"]["profile"] = PROFILE
    for item in payload["tables"]:
        item.update(table_changes)
    return payload


DATA = {"data.csv": "id,value\n1,10\n2,20\nTotal,30\nSource: a survey\n"}


def test_the_verifier_revision_with_a_profile_and_a_corrected_end_row_is_applied(tmp_path, monkeypatch):
    agents = Agents(grouper=[[grouping(["data.csv"])]], proposer=[[proposal([table("data", "data.csv")])]],
                    verifier=[[verdict(lambda p: profiled(p, end_row=3), notes="Excluded the total and source rows")]])
    store, ontology = run(tmp_path, agents, monkeypatch, DATA)

    [family] = agents.tasks["proposer"][0]["families"]
    assert family["members"] == ["data.csv"] and family["scan"]["header"] == ["id", "value"]
    assert ontology.tables["data"].end_row == 3
    assert ontology.schemas["data"].profile == PROFILE
    [claim] = ontology.claims.values()
    assert claim.status == "verified" and claim.payload["tables"][0]["end_row"] == 3
    assert claim.payload["schema"]["profile"] == PROFILE
    [revised] = events(tmp_path, "claim_revised")
    assert revised["proposed"]["tables"][0]["end_row"] is None and revised["proposed"]["schema"]["profile"] == ""
    assert revised["revised"]["tables"][0]["end_row"] == 3 and revised["notes"] == "Excluded the total and source rows"
    assert ontology.metadata["progress"]["files"]["data.csv"]["status"] == "mapped"
    assert ontology.metadata["stop_reason"] == "converged"
    assert store.load().schemas["data"].profile == PROFILE  # Saved and readable at this format version.


def test_a_revision_without_tables_keeps_the_tables_of_the_claim(tmp_path, monkeypatch):
    def schema_only(payload):
        return {"schema": profiled(payload)["schema"]}

    agents = Agents(grouper=[[grouping(["data.csv"])]], proposer=[[proposal([table("data", "data.csv", end_row=3)])]],
                    verifier=[[verdict(schema_only)]])
    _, ontology = run(tmp_path, agents, monkeypatch, DATA)

    assert ontology.tables["data"].end_row == 3 and ontology.schemas["data"].profile == PROFILE
    assert ontology.metadata["progress"]["files"]["data.csv"]["status"] == "mapped"


def test_a_revision_submitted_before_a_crash_survives_the_resume(tmp_path, monkeypatch):
    def submit_then_crash(task, tools):
        tools["submit_verdicts"](verdicts=verdict(lambda p: profiled(p, end_row=3))(task, tools)["verdicts"])
        raise LLMError("provider down")

    agents = Agents(grouper=[[grouping(["data.csv"])]], proposer=[[proposal([table("data", "data.csv")])]],
                    verifier=[[submit_then_crash]])
    with pytest.raises(LLMError, match="provider down"):
        run(tmp_path, agents, monkeypatch, DATA)
    pending = OntologyStore(tmp_path / "build" / "ontology").load().metadata["progress"]["pending_iteration"]
    [saved] = pending["verdicts"].values()
    assert saved["revised"]["tables"][0]["end_row"] == 3

    resumed = Agents()
    _, ontology = run(tmp_path, resumed, monkeypatch)
    assert resumed.tasks["verifier"] == [] and resumed.tasks["grouper"] == []
    assert ontology.tables["data"].end_row == 3 and ontology.schemas["data"].profile == PROFILE
    assert ontology.metadata["progress"]["files"]["data.csv"]["status"] == "mapped"
    assert "pending_iteration" not in ontology.metadata["progress"]


def test_a_verified_schema_verdict_needs_a_revision_with_a_profile_also_for_a_declared_schema(tmp_path, monkeypatch):
    files = {**DATA, "README.md": "id: the item. value: its value in units.\n"}
    documentation = [{"path": "README.md", "status": "documentation", "reason": "Defines the Fields"}]
    agents = Agents(grouper=[[grouping(["data.csv"])]],
                    proposer=[[proposal([table("data", "data.csv", end_row=3)], origin="declared",
                                         documentation=["README.md"], dispositions=documentation)]],
                    verifier=[[verdict(lambda p: None), verdict(lambda p: p)]])
    _, ontology = run(tmp_path, agents, monkeypatch, files)

    [task] = agents.tasks["verifier"]
    assert [c["payload"]["schema"]["origin"] for c in task["claims"]] == ["declared"]
    [(_, missing), (_, empty)] = agents.corrections
    assert 'a verified schema Claim needs "revised"' in missing
    assert "schema.profile has 0 characters; write a finished profile of 400 to 6000" in empty
    [claim] = ontology.claims.values()
    assert claim.status == "pending" and "data" not in ontology.schemas
    assert ontology.metadata["stop_reason"] == "verification_incomplete"


def test_a_revision_that_fails_the_static_check_is_a_correction_and_is_not_applied(tmp_path, monkeypatch):
    def renamed(payload):
        payload["schema"]["fields"][1].update(id="data.amount", name="amount", column="amount")
        return profiled(payload)

    def new_table(payload):
        profiled(payload)["tables"][0]["id"] = "other"
        return payload

    agents = Agents(grouper=[[grouping(["data.csv"])]], proposer=[[proposal([table("data", "data.csv")])]],
                    verifier=[[verdict(renamed), verdict(new_table), verdict(lambda p: profiled(p, end_row=3))]])
    _, ontology = run(tmp_path, agents, monkeypatch, DATA)

    [(_, static), (_, ids)] = agents.corrections
    assert "correct revised and submit the verdict again" in static
    assert "header row 0 of data.csv has no columns ['amount']" in static
    assert "only Tables of the Claim with their id and path" in ids
    assert [f.column for f in ontology.schemas["data"].fields] == ["id", "value"]
    assert set(ontology.tables) == {"data"} and ontology.tables["data"].end_row == 3
    assert len(events(tmp_path, "claim_revised")) == 1


def test_a_file_that_the_verifier_drops_is_unresolved_not_mapped(tmp_path, monkeypatch):
    files = {"a.csv": "id,value\n1,10\n", "b.csv": "id,value\n2,20\n"}

    def drop_b(payload):
        payload["tables"] = [t for t in payload["tables"] if t["id"] != "tb"]
        return profiled(payload)

    agents = Agents(grouper=[[grouping(["*.csv"])]],
                    proposer=[[proposal([table("ta", "a.csv"), table("tb", "b.csv")])]],
                    verifier=[[verdict(drop_b, notes="b.csv counts other items")]])
    _, ontology = run(tmp_path, agents, monkeypatch, files)

    assert [f["members"] for f in agents.tasks["proposer"][0]["families"]] == [["a.csv", "b.csv"]]
    assert set(ontology.tables) == {"ta"}
    progress = ontology.metadata["progress"]["files"]
    assert progress["a.csv"] == {"status": "mapped", "complete": True, "table_ids": ["ta"]}
    assert progress["b.csv"] == {"status": "unresolved",
                                 "reason": "The Verifier dropped Table tb from Schema data: b.csv counts other items"}
    assert events(tmp_path, "claim_revised")[0]["dropped_tables"] == ["tb"]


def test_revisions_submitted_together_cannot_share_field_ids(tmp_path, monkeypatch):
    files = {"a.csv": "id,value\n1,10\n", "b.csv": "id,label\n1,x\n"}
    claims = [{"kind": "schema", "payload": {"schema": {"id": sid, "fields": [field(sid, "id"), field(sid, other)]},
                                             "tables": [table(sid, f"{sid}.csv")]}}
              for sid, other in (("a", "value"), ("b", "label"))]
    mapped = [{"path": f"{sid}.csv", "status": "mapped", "complete": True, "table_ids": [sid]} for sid in "ab"]

    def both(rename_b):
        def answer(task, tools):
            verdicts = []
            for claim in task["claims"]:
                payload = profiled(copy.deepcopy(claim["payload"]))
                if payload["schema"]["id"] == "a" or rename_b:
                    payload["schema"]["fields"][0]["id"] = "id"
                verdicts.append({"claim_id": claim["id"], "status": "verified", "notes": "Checked", "revised": payload})
            return {"verdicts": verdicts}
        return answer

    agents = Agents(grouper=[[grouping(["a.csv"], ["b.csv"])]],
                    proposer=[[{**EMPTY, "claims": claims, "file_dispositions": mapped}]],
                    verifier=[[both(rename_b=True), both(rename_b=False)]])
    _, ontology = run(tmp_path, agents, monkeypatch, files)

    [(_, correction)] = agents.corrections
    assert "Field ids ['id'] already belong to another Schema" in correction
    assert [f.id for f in ontology.schemas["a"].fields] == ["id", "a.value"]
    assert [f.id for f in ontology.schemas["b"].fields] == ["b.id", "b.label"]


def test_a_tables_claim_goes_to_the_verifier_only_while_its_schema_is_not_accepted(tmp_path, monkeypatch):
    files = {"a.csv": "id,value\n1,10\n", "b.csv": "id,value\n2,20\n", "sub/c.csv": "id,value\n3,30\n"}
    first = proposal([table("ta", "a.csv")])
    first["claims"].append({"kind": "tables", "payload": {"schema_id": "data", "tables": [table("tb", "b.csv")]}})
    first["file_dispositions"].append({"path": "b.csv", "status": "mapped", "complete": True, "table_ids": ["tb"]})
    later = {**EMPTY, "claims": [{"kind": "tables", "payload": {"schema_id": "data", "tables": [table("tc", "sub/c.csv")]}}],
             "file_dispositions": [{"path": "sub/c.csv", "status": "mapped", "complete": True, "table_ids": ["tc"]}]}

    def verify_both(task, tools):
        schema, tables = task["claims"]
        return {"verdicts": [
            {"claim_id": schema["id"], "status": "verified", "notes": "Checked",
             "revised": profiled(copy.deepcopy(schema["payload"]))},
            {"claim_id": tables["id"], "status": "verified", "notes": "Same layout as a.csv"}]}

    agents = Agents(grouper=[[grouping(["a.csv"], ["b.csv"], ["sub/c.csv"])]], proposer=[[first], [later]],
                    verifier=[[verify_both]])
    _, ontology = run(tmp_path, agents, monkeypatch, files)

    [task] = agents.tasks["verifier"]
    assert [claim["kind"] for claim in task["claims"]] == ["schema", "tables"]
    assert set(ontology.tables) == {"ta", "tb", "tc"}
    assert {item["status"] for item in ontology.metadata["progress"]["files"].values()} == {"mapped"}
    assert ontology.claims["claim-000003"].notes == construction_module.STATIC_NOTE


LAKE = {"x/2020.csv": "id,v\n1,2\n", "x/2021.csv": "id,v\n3,4\n", "y/2020.csv": "id,v\n5,6\n",
        "notes.txt": "Free text about the data.\n"}


def test_grouping_takes_glob_members_after_corrections_and_leaves_unlisted_files_single(tmp_path, monkeypatch):
    wrong = {"families": [{"members": ["*/2020.csv"], "reason": "r"}, {"members": ["x/*.csv"], "reason": "r"},
                          {"members": ["z/*.csv"], "reason": "r"}]}
    agents = Agents(grouper=[[wrong, grouping(["*/2020.csv", "x/2021.csv"])]], proposer=[[EMPTY], [EMPTY]])
    _, ontology = run(tmp_path, agents, monkeypatch, LAKE)

    [task] = agents.tasks["grouper"]
    assert task["files"] == 4
    assert [bucket["paths"] for bucket in task["buckets"]] == [["notes.txt"], ["x/2020.csv", "x/2021.csv"], ["y/2020.csv"]]
    assert task["buckets"][1] == {"files": 2, "paths": ["x/2020.csv", "x/2021.csv"], "suffix": ".csv", "delimiter": ",",
                                  "header_row": 0, "columns": 2, "header": ["id", "v"]}
    [(_, correction)] = agents.corrections
    assert "families[1]: Files already in families[0]: ['x/2020.csv'] (1 in all)" in correction
    assert "families[2]: 'z/*.csv' matches no Lake File" in correction
    csvs = ["x/2020.csv", "x/2021.csv", "y/2020.csv"]
    assert ontology.metadata["scan"]["families"] == [{"members": csvs, "reason": "One layout"},
                                                     {"members": ["notes.txt"], "reason": LEFT_OUT_NOTE}]
    visits = [[(f["members"], f["reason"]) for f in t["families"]] for t in agents.tasks["proposer"]]
    assert visits == [[(["notes.txt"], LEFT_OUT_NOTE)], [(csvs, "One layout")]]
    assert agents.tasks["proposer"][1]["families"][0]["scan"]["header"] == ["id", "v"]
    assert set(ontology.metadata["progress"]["files"]) == set(LAKE)


def test_an_unfinished_grouping_falls_back_to_buckets_and_a_resume_adds_new_files_as_singletons(tmp_path, monkeypatch):
    agents = Agents(grouper=[[{"families": "all"}]], proposer=[[EMPTY]] * 3)
    store, ontology = run(tmp_path, agents, monkeypatch, LAKE)

    buckets = [["notes.txt"], ["x/2020.csv", "x/2021.csv"], ["y/2020.csv"]]
    families = [{"members": members, "reason": BUCKET_NOTE} for members in buckets]
    assert ontology.metadata["scan"]["families"] == families
    assert [e["steps"] for e in events(tmp_path, "grouper_incomplete")] == [1]
    assert [[f["members"] for f in t["families"]] for t in agents.tasks["proposer"]] == [[m] for m in buckets]

    (store.lake_root / "z.csv").write_text("id,v\n7,8\n")  # A File that joins the Lake after the grouping.
    resumed = Agents(proposer=[[EMPTY]])
    _, ontology = run(tmp_path, resumed, monkeypatch)
    assert resumed.tasks["grouper"] == []
    assert ontology.metadata["scan"]["families"] == families + [{"members": ["z.csv"], "reason": ADDED_NOTE}]
    assert [[f["members"] for f in t["families"]] for t in resumed.tasks["proposer"]] == [[["z.csv"]]]
    assert ontology.metadata["stop_reason"] == "unresolved"
