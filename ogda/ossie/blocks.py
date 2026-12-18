"""The `ossie` block of a Claim: what Apache Ossie needs that the OGDA Schema or Concept does not hold."""

from __future__ import annotations

DATATYPES = ("String", "Integer", "Decimal", "Float", "Boolean", "Date", "Time", "DateTime", "DateTimeTz", "Opaque")
# The Ossie datatypes that agree with each OGDA dtype; the first is the export default without an `ossie` block.
COMPATIBLE = {"string": ("String", "Time", "Opaque"), "integer": ("Integer",), "number": ("Float", "Decimal"),
              "boolean": ("Boolean",), "date": ("Date",), "datetime": ("DateTime", "DateTimeTz")}
VALUE_TYPE_BASES = ("Boolean", "Date", "DateTime", "Decimal", "Float", "Integer", "String")  # Ossie built-in value types.
CONCEPT_TYPES = ("EntityType", "ValueType")


def strings(value, where: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{where} must be a list of nonempty strings")
    if len(set(value)) != len(value):
        raise ValueError(f"{where} lists a value twice")
    return [item.strip() for item in value]


def parse_schema_block(block, schema: dict) -> dict:
    """Check a schema Claim's `ossie` block against its parsed Schema and return it normalized. Raise ValueError."""
    if not isinstance(block, dict):
        raise ValueError('In this build a schema Claim needs "ossie": {"fields": {...}, "synonyms": [...], '
                         '"primary_key": [...]} beside "schema" and "tables"')
    unknown = set(block) - {"fields", "synonyms", "primary_key"}
    if unknown:
        raise ValueError(f"ossie has unknown keys {sorted(unknown)}; use fields, synonyms and primary_key")
    dtypes = {field["id"]: field["dtype"] for field in schema["fields"]}
    given = block.get("fields")
    if not isinstance(given, dict):
        raise ValueError("ossie.fields must map each Field id of the Schema to {\"datatype\", \"synonyms\"}")
    problems = []
    if missing := sorted(set(dtypes) - set(given)):
        problems.append(f"ossie.fields lacks Fields {missing}")
    if extra := sorted(set(given) - set(dtypes)):
        problems.append(f"ossie.fields names {extra}, which are no Fields of Schema {schema['id']}")
    fields = {}
    for field_id in dtypes:
        entry = given.get(field_id)
        if entry is None:
            continue
        if not isinstance(entry, dict) or set(entry) - {"datatype", "synonyms"}:
            problems.append(f'ossie.fields[{field_id!r}] must be {{"datatype": ..., "synonyms": [...]}}')
            continue
        allowed = COMPATIBLE.get(dtypes[field_id], DATATYPES)
        if entry.get("datatype") not in allowed:
            problems.append(f"ossie.fields[{field_id!r}].datatype is {entry.get('datatype')!r}; a Field of dtype "
                            f"{dtypes[field_id]!r} takes one of {list(allowed)}")
            continue
        try:
            synonyms = strings(entry.get("synonyms", []), f"ossie.fields[{field_id!r}].synonyms")
        except ValueError as error:
            problems.append(str(error))
            continue
        fields[field_id] = {"datatype": entry["datatype"], "synonyms": synonyms}
    try:
        synonyms = strings(block.get("synonyms", []), "ossie.synonyms")
        primary_key = strings(block.get("primary_key", []), "ossie.primary_key")
    except ValueError as error:
        problems.append(str(error))
        synonyms, primary_key = [], []
    if outside := [field_id for field_id in primary_key if field_id not in dtypes]:
        problems.append(f"ossie.primary_key names {outside}, which are no Field ids of Schema {schema['id']}")
    if problems:
        raise ValueError("; ".join(problems))
    return {"fields": fields, "synonyms": synonyms, "primary_key": primary_key}


def parse_concept_block(block) -> dict | None:
    """Check a concept Claim's optional `ossie` block and return it normalized (None when absent). Raise ValueError."""
    if block is None:
        return None
    if not isinstance(block, dict) or block.get("type") not in CONCEPT_TYPES:
        raise ValueError('ossie must be {"type": "EntityType"} or {"type": "ValueType", "extends": a built-in type}')
    if block["type"] == "EntityType":
        if set(block) != {"type"}:
            raise ValueError('An EntityType ossie block is {"type": "EntityType"}')
        return {"type": "EntityType"}
    if set(block) != {"type", "extends"} or block["extends"] not in VALUE_TYPE_BASES:
        raise ValueError(f'A ValueType ossie block is {{"type": "ValueType", "extends": one of {list(VALUE_TYPE_BASES)}}}')
    return {"type": "ValueType", "extends": block["extends"]}
