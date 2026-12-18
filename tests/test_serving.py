"""What the data agent is served: the Schema profile in get_schema and ground, and the construction prompts."""

from pathlib import Path

import ogda
from ogda import prompts
from ogda.data_agent import TaskGraph
from ogda.ontology import Field, Ontology, Schema, Table
from ogda.retrieval import retrieve, schema_detail


def test_ogda_is_imported_from_this_snapshot():
    assert Path(ogda.__file__).resolve().parent == Path(__file__).resolve().parents[1] / "ogda"


def test_schema_detail_shows_the_profile_before_the_fields_and_search_shows_the_description(tmp_path):
    schema = Schema(id="sales", description="One row per store and month", profile="Rows 3-14 are records.",
                    fields=[Field(id="sales.store", name="store", column="store")])
    ontology = Ontology(lake_id="lake", schemas={"sales": schema},
                        tables={"t": Table(id="t", schema_id="sales", path="sales.csv")})

    detail = schema_detail(ontology, "sales")
    keys = list(detail)
    assert keys[:3] == ["id", "description", "profile"] and keys.index("profile") < keys.index("fields")
    assert detail["profile"] == "Rows 3-14 are records." and detail["table_count"] == 1
    [summary] = retrieve(ontology, "store month")["schemas"]
    assert summary["description"] == "One row per store and month" and "profile" not in summary
    assert TaskGraph(ontology, tmp_path).ground("t")["schemas"] == [detail]
    assert "Profile: written by the construction Verifier" in prompts.DATA_AGENT


def test_construction_prompts_state_the_claim_forms_and_the_profile_cap():
    assert '{"kind": "schema", "payload": {"schema": {...}, "tables": [{...}]}}' in prompts.PROPOSER
    assert f"at least {prompts.PROFILE_MIN_CHARS}" in prompts.VERIFIER
    assert f"at most {prompts.PROFILE_CHARS} characters" in prompts.VERIFIER and prompts.PROFILE_CHARS == 6000
    assert '"revised": {"schema": {...}, "tables": [{...}]}' in prompts.VERIFIER
