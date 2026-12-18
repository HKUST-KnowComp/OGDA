"""Ossie mode: the default construction is unchanged, the Ossie prompts differ only by the ossie block, Claims carry a
checked ossie block that never enters the OGDA objects, and the exported documents validate against the pinned schemas."""

import copy
import json
from pathlib import Path

import pytest
import yaml

from ogda import construction as construction_module
from ogda.agent import Visit
from ogda.cli import main
from ogda.construction import Construction, ConstructionConfig
from ogda.llm import ScriptedClient
from ogda.ontology import Claim, Concept, Field, Link, Ontology, OntologyStore, Schema, Table
from ogda.ossie.construction import OssieConstruction
from ogda.ossie.export import export, validate, write
from ogda.ossie.prompts import PROPOSER_OSSIE, VERIFIER_OSSIE
from ogda.prompts import GROUPER, PROPOSER, VERIFIER

EMPTY = {"claims": [], "summary": "", "unresolved": []}
PROFILE = "One row per item. Read with pandas.read_csv(LAKE_ROOT / 'data.csv'): 2 rows, ids unique. " * 5
DATA = {"data.csv": "id,value\n1,10\n2,20\n"}
GROUPING = {"families": [{"members": ["data.csv"], "reason": "One layout"}]}
BLOCK = {"fields": {"data.id": {"datatype": "String", "synonyms": ["item"]},
                    "data.value": {"datatype": "Integer", "synonyms": []}}, "synonyms": ["item"], "primary_key": []}


def test_the_default_construction_keeps_the_ogda_prompts_and_format():
    assert ConstructionConfig().ontology_format == "ogda"
    assert Construction.proposer_instructions is PROPOSER and Construction.verifier_instructions is VERIFIER
    with pytest.raises(ValueError, match="ontology_format must be one of"):
        ConstructionConfig.from_dict({"ontology_format": "owl"})
    with pytest.raises(ValueError, match="builds construction.ontology_format 'ogda', not 'ossie'"):
        Construction(None, None, ConstructionConfig(ontology_format="ossie"), Path("s"), Path("l"))
    with pytest.raises(ValueError, match="builds construction.ontology_format 'ossie', not 'ogda'"):
        OssieConstruction(None, None, ConstructionConfig(), Path("s"), Path("l"))


def test_the_ossie_prompts_change_only_the_claim_forms_and_add_the_ossie_block():
    def removed(old, new):
        return [line for line in old.splitlines() if line not in new.splitlines()]

    assert removed(PROPOSER, PROPOSER_OSSIE) == [
        line for line in PROPOSER.splitlines()
        if line.startswith(("- The task supplies schema_ids", '  {"kind": "schema"', '  {"kind": "concept"'))]
    assert removed(VERIFIER, VERIFIER_OSSIE) == [
        line for line in VERIFIER.splitlines() if line.startswith(("Persist completed judgments", "A verified schema"))]
    for prompt in (PROPOSER_OSSIE, VERIFIER_OSSIE):
        assert "OSSIE OUTPUT" in prompt and '"DateTimeTz"' in prompt


class Agents:
    """Scripted visits, as in test_construction, told apart by the Ossie instructions."""

    def __init__(self, grouper=(), proposer=(), verifier=()):
        self.script = {"grouper": list(grouper) or [[GROUPING]], "proposer": list(proposer), "verifier": list(verifier)}
        self.corrections = []

    def __call__(self, llm, *, role, instructions, task, validate, artifact_root, tools=(), **kwargs):
        kind = ("grouper" if instructions == GROUPER else
                "verifier" if instructions in (VERIFIER, VERIFIER_OSSIE) else "proposer")
        task = json.loads(task)
        attempts = self.script[kind].pop(0) if self.script[kind] else [EMPTY]
        for attempt in attempts:
            answer = attempt(task, tools) if callable(attempt) else attempt
            try:
                validate(answer)
            except ValueError as error:
                self.corrections.append((kind, str(error)))
                continue
            return Visit(answer, 1, Path(artifact_root))
        return Visit(None, len(attempts), Path(artifact_root))


def build(tmp_path, agents, monkeypatch, ontology_format):
    monkeypatch.setattr(construction_module, "run_agent", agents)
    (tmp_path / "source").mkdir(exist_ok=True)
    for name, text in DATA.items():
        (tmp_path / "source" / name).write_text(text)
    root = tmp_path / ontology_format
    store = OntologyStore(root / "ontology")
    builder = OssieConstruction if ontology_format == "ossie" else Construction
    construction = builder(store, ScriptedClient(lambda role, system, prompt: {"entries": []}),
                           ConstructionConfig(ontology_format=ontology_format), scratch_root=root / "scratch",
                           log_root=root / "logs")
    construction.start("Demo Lake", tmp_path / "source")
    return store, construction.run()


def proposal(block=None):
    schema = {"id": "data", "description": "Items", "fields": [
        {"id": "data.id", "name": "id", "column": "id", "dtype": "string"},
        {"id": "data.value", "name": "value", "column": "value", "dtype": "integer"}]}
    payload = {"schema": schema, "tables": [{"id": "data", "path": "data.csv"}]}
    if block is not None:
        payload["ossie"] = block
    return {"claims": [{"kind": "schema", "payload": payload}], "summary": "Items", "unresolved": [],
            "file_dispositions": [{"path": "data.csv", "status": "mapped", "complete": True, "table_ids": ["data"]}]}


def verdict(block=None):
    def answer(task, tools):
        [claim] = task["claims"]
        revised = copy.deepcopy(claim["payload"])
        revised["schema"]["profile"] = PROFILE
        if block is None:
            revised.pop("ossie", None)
        else:
            revised["ossie"] = block
        return {"verdicts": [{"claim_id": claim["id"], "status": "verified", "notes": "Checked", "revised": revised}]}
    return answer


def test_ossie_mode_checks_the_block_keeps_it_out_of_the_schema_and_writes_valid_documents(tmp_path, monkeypatch):
    wrong_type = copy.deepcopy(BLOCK)
    wrong_type["fields"]["data.value"]["datatype"] = "Float"
    missing_key = {**BLOCK, "primary_key": ["data.code"]}
    revised = {**BLOCK, "primary_key": ["data.id"]}
    agents = Agents(proposer=[[proposal(), proposal(wrong_type), proposal(missing_key), proposal(BLOCK)]],
                    verifier=[[verdict(), verdict(revised)]])
    store, ontology = build(tmp_path, agents, monkeypatch, "ossie")

    messages = [message for _, message in agents.corrections]
    assert 'a schema Claim needs "ossie"' in messages[0]
    assert "datatype is 'Float'; a Field of dtype 'integer' takes one of ['Integer']" in messages[1]
    assert "primary_key names ['data.code'], which are no Field ids" in messages[2]
    assert 'a schema Claim needs "ossie"' in messages[3]  # The Verifier's revision needs its block too.
    [claim] = ontology.claims.values()
    assert claim.status == "verified" and claim.payload["ossie"]["primary_key"] == ["data.id"]

    plain = Agents(proposer=[[proposal()]], verifier=[[verdict()]])
    _, reference = build(tmp_path, plain, monkeypatch, "ogda")
    assert ontology.schemas == reference.schemas and ontology.tables == reference.tables

    root = store.root / "ossie"
    assert sorted(p.name for p in root.iterdir()) == ["export.json", "semantic_model.yaml"]
    model = yaml.safe_load((root / "semantic_model.yaml").read_text())
    validate({"semantic_model": model})
    [dataset] = model["datasets"]
    assert model["name"] == "demo_lake" and model["version"] == "0.3.0.dev0"
    assert dataset["source"] == "data.csv" and dataset["primary_key"] == ["id"]
    assert dataset["ai_context"] == {"instructions": PROFILE.strip(), "synonyms": ["item"]}
    assert [f["datatype"] for f in dataset["fields"]] == ["String", "Integer"]
    report = json.loads((root / "export.json").read_text())
    assert report["left_out"] == [{"object": "ontology and mapping", "reason": "The Ontology has no Concepts; Ossie needs one"}]


def test_a_build_started_in_ogda_mode_cannot_resume_in_ossie_mode(tmp_path, monkeypatch):
    store, _ = build(tmp_path, Agents(proposer=[[proposal()]], verifier=[[verdict()]]), monkeypatch, "ogda")
    construction = OssieConstruction(store, ScriptedClient(lambda *a: {}), ConstructionConfig(ontology_format="ossie"),
                                     scratch_root=tmp_path / "s", log_root=tmp_path / "l")
    with pytest.raises(ValueError, match="started without construction.ontology_format: ossie"):
        construction.run()


def field(schema_id, column, dtype="string", join_key=False):
    return Field(id=f"{schema_id}.{column}", name=column, column=column, dtype=dtype, join_key=join_key)


def lake(tmp_path) -> OntologyStore:
    """Orders and visits that repeat customers, a customer list, a workbook region, Concepts of both Ossie types."""
    store = OntologyStore(tmp_path / "ontology")
    files = {"orders.csv": "order id,customer\n1,a\n2,a\n3,b\n", "customers.csv": 'id,"Name ""nick"""\na,Ann\nb,Bob\n',
             "visits/2020.csv": "customer,day\na,1\nb,2\n", "visits/2021.csv": "customer,day\na,3\nb,4\n"}
    for name, text in files.items():
        (store.lake_root / name).parent.mkdir(parents=True, exist_ok=True)
        (store.lake_root / name).write_text(text)
    schemas = [
        Schema(id="orders", description="One row per order", fields=[field("orders", "order id", "integer"),
                                                                      field("orders", "customer", join_key=True)]),
        Schema(id="customers", description="One row per customer", origin="declared", documentation=["README.md"],
               profile="Customers, one row each.",
               fields=[field("customers", "id", join_key=True), field("customers", 'Name "nick"')]),
        Schema(id="visits", fields=[field("visits", "customer", join_key=True), field("visits", "day", "integer")]),
        Schema(id="Orders", description="A workbook region", fields=[field("Orders", "total", "number")]),
    ]
    tables = [Table(id="orders", schema_id="orders", path="orders.csv"),
              Table(id="customers", schema_id="customers", path="customers.csv"),
              Table(id="visits_2020", schema_id="visits", path="visits/2020.csv"),
              Table(id="visits_2021", schema_id="visits", path="visits/2021.csv"),
              Table(id="book", schema_id="Orders", path="book.xlsx", sheet="S1", header_row=2, start_row=3, end_row=9)]
    concepts = [Concept(id="customer", name="Customer"), Concept(id="person", name="Person"),
                Concept(id="currency", name="Currency", description="An ISO currency code")]
    links = [Link(id=f"l{n}", kind=kind, source=source, target=target) for n, (kind, source, target) in enumerate([
        ("field_link", "customers.id", "customer"), ("field_link", "orders.customer", "customer"),
        ("field_link", "visits.customer", "customer"), ("sub_concept_of", "customer", "person"),
        ("sub_concept_of", "currency", "person"), ("about", "orders", "customer"),
        ("mentions", "README.md", "customer"), ("instance_of", "Orders.total", "currency")])]
    block = {"fields": {"customers.id": {"datatype": "String", "synonyms": ["client"]},
                        'customers.Name "nick"': {"datatype": "String", "synonyms": []}},
             "synonyms": [], "primary_key": ["customers.id"]}
    claims = [Claim(id="c1", kind="schema", status="verified", payload={
                  "schema": schemas[1].model_dump(mode="json"), "tables": [], "ossie": block}),
              Claim(id="c2", kind="concept", status="accepted", payload={
                  "concept": concepts[2].model_dump(mode="json"), "ossie": {"type": "ValueType", "extends": "String"}})]
    store.save(Ontology(lake_id="Shop 2024", schemas={s.id: s for s in schemas}, tables={t.id: t for t in tables},
                        concepts={c.id: c for c in concepts}, links={l.id: l for l in links},
                        claims={c.id: c for c in claims}))
    return store


def test_the_export_maps_every_object_and_validates_against_the_pinned_schemas(tmp_path):
    store = lake(tmp_path)
    report = write(store)
    documents = {kind: yaml.safe_load((store.root / "ossie" / f"{kind}.yaml").read_text())
                 for kind in ("semantic_model", "ontology", "mapping")}
    validate(documents)
    model, ontology, mapping = documents["semantic_model"], documents["ontology"], documents["mapping"]

    datasets = {d["name"]: d for d in model["datasets"]}
    assert model["name"] == "shop_2024" and sorted(datasets) == ["customers", "orders", "orders_2", "visits"]
    assert datasets["orders"]["nonportable_extensions"][0]["data"]["schema_id"] == "Orders"  # "Orders" sorts first.
    customers = datasets["customers"]
    assert customers["primary_key"] == ["id"] and customers["fields"][0]["ai_context"] == {"synonyms": ["client"]}
    assert customers["fields"][1]["name"] == "name_nick" and customers["fields"][1]["expression"] == {"sql": '"Name ""nick"""'}
    assert datasets["orders_2"]["fields"][0]["expression"] == {"sql": '"order id"'}
    assert datasets["visits"]["source"] == "ogda:schema/visits"
    [book] = datasets["orders"]["nonportable_extensions"][0]["data"]["tables"]
    assert book == {"id": "book", "path": "book.xlsx", "sheet": "S1", "header_row": 2, "start_row": 3, "end_row": 9}
    assert datasets["orders"]["fields"][0]["datatype"] == "Float"  # number without an ossie block.

    joins = {(r["from"], r["to"], r["cardinality"]) for r in model["relationships"]}
    assert joins == {("orders_2", "customers", "ManyToOne"), ("visits", "customers", "ManyToOne")}
    assert {"object": "orders.customer = visits.customer", "reason": "Both keys repeat in the sampled Tables "
            "(many-to-many), which Ossie relationships cannot express"} in report["left_out"]

    concepts = {c["name"]: c for c in ontology["concepts"]}
    assert concepts["customer"]["type"] == "EntityType" and concepts["customer"]["extends"] == ["person"]
    assert concepts["currency"] == {"name": "currency", "type": "ValueType", "description": "An ISO currency code",
                                    "extends": ["String"], "annotations": {"ogda": {
                                        "concept_id": "currency", "name": "Currency", "instance_fields": ["Orders.total"]}}}
    assert concepts["customer"]["annotations"]["ogda"]["about_tables"] == ["orders"]
    assert concepts["customer"]["annotations"]["ogda"]["mentioned_in"] == ["README.md"]
    assert any(item["object"] == "l4" for item in report["left_out"])  # A ValueType cannot extend an EntityType.
    [customer] = mapping["concept_mappings"]
    assert customer == {"concept": "customer", "object_mappings": [
        {"expression": "customers.id"}, {"expression": "orders_2.customer"}, {"expression": "visits.customer"}]}
    assert mapping["semantic_model_ref"] == {"name": "shop_2024", "iri": "./semantic_model.yaml"}


def test_an_ontology_without_schemas_exports_nothing_and_invalid_output_is_refused(tmp_path):
    documents, report = export(Ontology(lake_id="empty"), tmp_path)
    assert documents == {} and "no Schemas" in report["left_out"][0]["reason"]
    with pytest.raises(ValueError, match="Invalid Ossie output"):
        validate({"semantic_model": {"version": "0.3.0.dev0", "name": "x", "datasets": []}})


def test_the_export_command_converts_an_existing_build(tmp_path, capsys):
    store = lake(tmp_path)
    main(["export", "--ontology", str(store.root)])
    printed = json.loads(capsys.readouterr().out)
    assert printed["counts"]["datasets"] == 4 and printed["counts"]["concepts"] == 3
    assert (store.root / "ossie" / "mapping.yaml").is_file()
