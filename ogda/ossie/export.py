"""Write an OGDA Ontology as Apache Ossie documents: a semantic model, an ontology and the mapping between them.

`ontology.json` stays the Harness; these documents are an output. What Ossie cannot hold (file regions, OGDA ids, Link
kinds without an Ossie counterpart) travels in OGDA `nonportable_extensions` and `annotations`, and every object left out
is listed in `export.json` with the reason."""

from __future__ import annotations

import json
import re
from itertools import combinations
from pathlib import Path

import yaml

from ..claims import key_values
from ..ontology import Ontology, OntologyStore
from .blocks import COMPATIBLE

SPEC_VERSION = "0.3.0.dev0"
SCHEMA_COMMIT = "3b324c072294e011abe5c6550325c5036ccb19d6"  # apache/ossie commit of the files in schemas/.
VENDOR = "OGDA"
SCHEMAS = Path(__file__).with_name("schemas")
UPSTREAM = "https://raw.githubusercontent.com/apache/ossie/main/"
DOCUMENTS = {"semantic_model": "ossie-schema.json", "ontology": "ontology.json", "mapping": "mapping.json"}
PLAIN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def identifier(text: str) -> str:
    """A lower-case Ossie name: other characters become `_`, and a leading digit gets a `_` prefix."""
    name = re.sub(r"_+", "_", re.sub(r"[^a-z0-9]", "_", text.strip().lower())).strip("_") or "unnamed"
    return f"_{name}" if name[0].isdigit() else name


class Names:
    """Unique Ossie names in one namespace: a second `name` becomes `name_2`, and so on."""

    def __init__(self):
        self.used: set[str] = set()

    def __call__(self, text: str) -> str:
        base = name = identifier(text)
        number = 1
        while name in self.used:
            number += 1
            name = f"{base}_{number}"
        self.used.add(name)
        return name


def sql_identifier(column: str) -> str:
    """The column as an OSSIE_SQL identifier: plain when it can be, else double-quoted with quotes doubled."""
    return column if PLAIN.fullmatch(column) else '"' + column.replace('"', '""') + '"'


def extension(**data) -> list[dict]:
    return [{"vendor_name": VENDOR, "data": data}]


def ai_context(instructions: str = "", synonyms: list[str] = ()) -> dict:
    context = {"instructions": instructions.strip(), "synonyms": list(synonyms)}
    return {key: value for key, value in context.items() if value}


def accepted_blocks(ontology: Ontology, kind: str) -> dict[str, dict]:
    """The `ossie` block of the latest accepted Claim of each Schema or Concept id."""
    blocks = {}
    for claim in ontology.claims.values():
        if claim.kind == kind and claim.status in {"verified", "accepted"} and claim.payload.get("ossie") is not None:
            blocks[claim.payload[kind]["id"]] = claim.payload["ossie"]
    return blocks


def cardinality(from_values: list[list[str]], to_values: list[list[str]]) -> str | None:
    """ManyToOne, OneToOne or OneToMany from whether each side's sampled key values repeat; None when both repeat."""
    unique = [len(values) == len(set(values)) for values in ([v for t in side for v in t] for side in (from_values, to_values))]
    return {(False, True): "ManyToOne", (True, True): "OneToOne", (True, False): "OneToMany"}.get(tuple(unique))


def export(ontology: Ontology, lake_root: Path) -> tuple[dict[str, dict], dict]:
    """The Ossie documents of `ontology` by kind (no ontology or mapping without Concepts, nothing without Schemas) and
    the report: counts, the pinned schema commit and each object left out with its reason."""
    left_out: list[dict] = []
    report = {"spec_version": SPEC_VERSION, "schema_commit": SCHEMA_COMMIT, "counts": {}, "left_out": left_out}
    if not ontology.schemas:
        left_out.append({"object": ontology.lake_id, "reason": "The Ontology has no Schemas; Ossie needs a dataset"})
        return {}, report
    schema_blocks, concept_blocks = accepted_blocks(ontology, "schema"), accepted_blocks(ontology, "concept")
    model_name = identifier(ontology.lake_id)
    dataset_names, field_names = Names(), {}  # field_names: Field id -> (dataset name, field name).
    datasets = []
    for schema in sorted(ontology.schemas.values(), key=lambda s: s.id):
        block = schema_blocks.get(schema.id, {})
        name, names = dataset_names(schema.id), Names()
        tables = sorted((t for t in ontology.tables.values() if t.schema_id == schema.id), key=lambda t: t.id)
        fields = []
        for field in schema.fields:
            field_names[field.id] = (name, names(field.name or field.column))
            details = block.get("fields", {}).get(field.id, {})
            item = {"name": field_names[field.id][1], "expression": {"sql": sql_identifier(field.column)},
                    "description": field.description,
                    "datatype": details.get("datatype") or COMPATIBLE.get(field.dtype, ("String",))[0],
                    "ai_context": ai_context(synonyms=details.get("synonyms", [])),
                    "nonportable_extensions": extension(field_id=field.id, column=field.column, dtype=field.dtype,
                                                        join_key=field.join_key)}
            fields.append({key: value for key, value in item.items() if value != "" and value != {}})
        dataset = {"name": name, "source": tables[0].path if len(tables) == 1 else f"ogda:schema/{schema.id}",
                   "primary_key": [field_names[field_id][1] for field_id in block.get("primary_key", [])],
                   "description": schema.description,
                   "ai_context": ai_context(schema.profile, block.get("synonyms", [])), "fields": fields,
                   "nonportable_extensions": extension(
                       schema_id=schema.id, origin=schema.origin, documentation=schema.documentation,
                       tables=[t.model_dump(mode="json", exclude={"schema_id"}) for t in tables])}
        datasets.append({key: value for key, value in dataset.items() if value not in ("", {}, [])})

    fields_by_id, relationships, relationship_names = ontology.fields(), [], Names()
    keys: dict[str, list[str]] = {}  # Concept id -> its join_key Fields.
    for link in sorted(ontology.links.values(), key=lambda link: link.id):
        if link.kind == "field_link" and link.source in fields_by_id and fields_by_id[link.source].join_key:
            keys.setdefault(link.target, []).append(link.source)
    for concept_id, field_ids in sorted(keys.items()):
        for first, second in combinations(sorted(set(field_ids)), 2):
            (first_dataset, _), (second_dataset, _) = field_names[first], field_names[second]
            if first_dataset == second_dataset:
                continue
            try:
                values = {f: key_values(f, ontology, lake_root) for f in (first, second)}
            except (OSError, UnicodeDecodeError, ValueError):  # A pruned or unreadable Lake copy.
                values = {first: [], second: []}
            if not values[first] or not values[second]:
                left_out.append({"object": f"{first} = {second}", "reason": "No readable tabular Table to measure "
                                 "the cardinality of this join"})
                continue
            measured = cardinality(values[first], values[second])
            if measured is None:
                left_out.append({"object": f"{first} = {second}", "reason": "Both keys repeat in the sampled Tables "
                                 "(many-to-many), which Ossie relationships cannot express"})
                continue
            source, target = (second, first) if measured == "OneToMany" else (first, second)
            (from_dataset, from_field), (to_dataset, to_field) = field_names[source], field_names[target]
            relationships.append({
                "name": relationship_names(f"{from_dataset}_{from_field}_to_{to_dataset}"), "from": from_dataset,
                "to": to_dataset, "from_columns": [from_field], "to_columns": [to_field],
                "cardinality": "ManyToOne" if measured == "OneToMany" else measured,
                "nonportable_extensions": extension(concept_id=concept_id, measured_on="the first sampled Tables of "
                                                    "each Schema, as the construction join check samples them")})

    model = {"version": SPEC_VERSION, "name": model_name,
             "description": f"The Ontology of the Lake {ontology.lake_id}, built by OGDA", "datasets": datasets}
    if relationships:
        model["relationships"] = relationships
    documents = {"semantic_model": model}
    report["counts"] = {"datasets": len(datasets), "fields": sum(len(d.get("fields", [])) for d in datasets),
                        "relationships": len(relationships)}
    if not ontology.concepts:
        left_out.append({"object": "ontology and mapping", "reason": "The Ontology has no Concepts; Ossie needs one"})
        return documents, report

    concept_names = Names()
    names = {concept_id: concept_names(ontology.concepts[concept_id].name or concept_id)
             for concept_id in sorted(ontology.concepts)}
    kinds = {concept_id: concept_blocks.get(concept_id, {"type": "EntityType"}) for concept_id in names}
    notes: dict[str, dict[str, list[str]]] = {concept_id: {} for concept_id in names}
    parents: dict[str, list[str]] = {concept_id: [] for concept_id in names}
    mappings: dict[str, list[dict]] = {}
    for link in sorted(ontology.links.values(), key=lambda link: link.id):
        if link.target not in names:
            continue
        if link.kind == "field_link" and link.source in field_names:
            dataset, field = field_names[link.source]
            mappings.setdefault(link.target, []).append({"expression": f"{dataset}.{field}"})
        elif link.kind == "sub_concept_of" and link.source in names:
            if kinds[link.source]["type"] == kinds[link.target]["type"]:
                parents[link.source].append(names[link.target])
            else:
                left_out.append({"object": link.id, "reason": f"{kinds[link.source]['type']} {link.source} cannot "
                                 f"extend {kinds[link.target]['type']} {link.target}"})
        else:
            key = {"field_link": "linked_fields", "instance_of": "instance_fields", "about": "about_tables",
                   "mentions": "mentioned_in", "sub_concept_of": "sub_concepts"}[link.kind]
            notes[link.target].setdefault(key, []).append(link.source)
    concepts = []
    for concept_id, name in names.items():
        concept = ontology.concepts[concept_id]
        extends = ([kinds[concept_id]["extends"]] if kinds[concept_id]["type"] == "ValueType" else []) + parents[concept_id]
        item = {"name": name, "type": kinds[concept_id]["type"], "description": concept.description,
                "extends": list(dict.fromkeys(extends)),
                "annotations": {"ogda": {"concept_id": concept_id, "name": concept.name, **notes[concept_id]}}}
        concepts.append({key: value for key, value in item.items() if value not in ("", [])})
    ontology_document = {"version": SPEC_VERSION, "name": f"{model_name}_ontology",
                         "description": f"The Concepts of the Lake {ontology.lake_id}, built by OGDA",
                         "concepts": concepts}
    mapping = {"version": SPEC_VERSION, "name": f"{model_name}_mapping",
               "description": "Fields of the semantic model whose values are instances of each Concept (OGDA field_link)",
               "ontology_ref": {"name": ontology_document["name"], "iri": "./ontology.yaml"},
               "semantic_model_ref": {"name": model_name, "iri": "./semantic_model.yaml"},
               "concept_mappings": [{"concept": names[concept_id], "object_mappings": items}
                                    for concept_id, items in sorted(mappings.items())]}
    documents.update(ontology=ontology_document, mapping=mapping)
    report["counts"].update(concepts=len(concepts), concept_mappings=len(mapping["concept_mappings"]))
    return documents, report


def validator(kind: str):
    """A JSON Schema validator for one kind of Ossie document, resolving upstream references to the pinned files."""
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource

    resources = []
    for path in ("core-spec/ossie-schema.json", "ontology/ontology.json", "ontology/mapping.json"):
        contents = json.loads((SCHEMAS / Path(path).name).read_text())
        resource = Resource.from_contents(contents)
        resources += [(UPSTREAM + path, resource), (contents["$id"], resource)]
    schema = json.loads((SCHEMAS / DOCUMENTS[kind]).read_text())
    return Draft202012Validator(schema, registry=Registry().with_resources(resources))


def validate(documents: dict[str, dict]) -> None:
    """Raise ValueError when a document does not validate against its pinned Ossie schema."""
    problems = [f"{kind}: {'/'.join(map(str, error.absolute_path))}: {error.message}"
                for kind, document in documents.items() for error in validator(kind).iter_errors(document)]
    if problems:
        raise ValueError("Invalid Ossie output:\n" + "\n".join(problems))


def write(store: OntologyStore, ontology: Ontology | None = None) -> dict:
    """Validate and write the Ossie documents of a build to `<ontology dir>/ossie/`; return the report."""
    ontology = ontology or store.load()
    documents, report = export(ontology, store.lake_root)
    validate(documents)
    root = store.root / "ossie"
    root.mkdir(parents=True, exist_ok=True)
    for kind in DOCUMENTS:
        path = root / f"{kind}.yaml"
        if kind in documents:
            path.write_text(yaml.safe_dump(documents[kind], sort_keys=False, allow_unicode=True, width=1_000_000))
        else:
            path.unlink(missing_ok=True)
    (root / "export.json").write_text(json.dumps(report, indent=2))
    return report
