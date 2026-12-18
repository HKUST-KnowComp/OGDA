"""Ossie mode: construction with the Ossie prompts, which keeps each Claim's checked `ossie` block and writes the
Ossie documents when a run ends. Everything else is the OGDA construction."""

from __future__ import annotations

from pathlib import Path

from ..construction import Construction
from ..ontology import Ontology
from .blocks import parse_concept_block, parse_schema_block
from .export import SCHEMA_COMMIT, SPEC_VERSION, write
from .prompts import PROPOSER_OSSIE, VERIFIER_OSSIE


class OssieConstruction(Construction):
    ontology_format = "ossie"
    proposer_instructions = PROPOSER_OSSIE
    verifier_instructions = VERIFIER_OSSIE

    def start(self, lake_id: str, source: Path, exclude: list[str] = (), stripped_keys: list[str] = ()) -> Ontology:
        ontology = super().start(lake_id, source, exclude, stripped_keys)
        ontology.metadata["ossie"] = {"spec_version": SPEC_VERSION, "schema_commit": SCHEMA_COMMIT}
        self.store.save(ontology)
        return ontology

    def run(self) -> Ontology:
        if "ossie" not in self.store.load().metadata:
            raise ValueError(f"{self.store.path} was started without construction.ontology_format: ossie, so its Claims "
                             "carry no ossie blocks; resume it in that format or start a new build")
        ontology = super().run()
        write(self.store, ontology)
        return ontology

    def _parse_claim(self, item: dict) -> tuple[str, dict]:
        kind, payload = super()._parse_claim(item)
        if kind == "schema":
            payload["ossie"] = parse_schema_block(item["payload"].get("ossie"), payload["schema"])
        elif kind == "concept" and (block := parse_concept_block(item["payload"].get("ossie"))) is not None:
            payload["ossie"] = block
        return kind, payload
