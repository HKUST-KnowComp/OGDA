"""The Proposer and Verifier instructions of Ossie mode: the OGDA instructions with the `ossie` block added.

Each prompt is derived from its OGDA counterpart with `replaced`, so the shared text stays the same. The Grouper,
Experience and Data agent instructions are not changed."""

from ..prompts import ONTOLOGY_MODEL, PROPOSER, VERIFIER, line_of, replaced
from .blocks import VALUE_TYPE_BASES
from .export import SPEC_VERSION

OSSIE_MODEL = f"""OSSIE OUTPUT
This build also writes the Ontology as Apache Ossie {SPEC_VERSION} documents: each Schema becomes an Ossie dataset, each Field a dataset field, each Concept an ontology concept, and two join_key Fields of different Schemas that link to one Concept become an Ossie relationship. Ossie needs facts that the Schema does not hold, so each schema Claim payload, and each revised payload, carries "ossie" beside "schema" and "tables":
  {{"fields": {{"<Field id>": {{"datatype": ..., "synonyms": [...]}}}}, "synonyms": [...], "primary_key": ["<Field id>", ...]}}
- "fields" has one entry for every Field of the Schema.
- datatype is one of "String", "Integer", "Decimal", "Float", "Boolean", "Date", "Time", "DateTime", "DateTimeTz", "Opaque", and agrees with the Field's dtype. string: "String", "Time" (a time of day without a date) or "Opaque" (values outside these types, such as geometries or encoded binary). integer: "Integer". number: "Decimal" (exact base-10 amounts, such as money) or "Float" (measured or computed quantities). boolean: "Boolean". date: "Date". datetime: "DateTime" (no timezone) or "DateTimeTz" (the values or the Documentation give an offset or timezone).
- synonyms are other names for a Field, or for what one record of the Schema is, that the Documentation, the column labels or the code lists of the Files use, such as the long label of a coded column. Never invent them; use [] when there are none.
- primary_key lists the Fields whose values together identify one record across all Files of the Schema. Give it only after code showed those values are unique and nonempty; otherwise use [].
- A concept Claim payload may carry "ossie" beside "concept": {{"type": "EntityType"}}, the default, for a kind of thing with its own identity, such as a household or a station; or {{"type": "ValueType", "extends": one of {", ".join(f'"{base}"' for base in VALUE_TYPE_BASES)}}} for a kind of value, such as a currency code or a year.
"""

ONTOLOGY_MODEL_OSSIE = ONTOLOGY_MODEL + OSSIE_MODEL

PROPOSER_OSSIE = replaced(
    PROPOSER,
    (ONTOLOGY_MODEL, ONTOLOGY_MODEL_OSSIE),
    ('{"kind": "schema", "payload": {"schema": {...}, "tables": [{...}]}}',
     '{"kind": "schema", "payload": {"schema": {...}, "tables": [{...}], "ossie": {...}}}'),
    ('{"kind": "concept", "payload": {"concept": {...}}}',
     '{"kind": "concept", "payload": {"concept": {...}, "ossie": {...}}} ("ossie" is optional here)'),
    ("Generate Concepts and Links, including shared meanings across Schemas.",
     "Generate Concepts and Links, including shared meanings across Schemas. Link join_key Fields of different Schemas to one Concept only when their values identify the same things, since each such pair becomes an Ossie relationship."),
)

VERIFIER_OSSIE = replaced(
    VERIFIER,
    (ONTOLOGY_MODEL, ONTOLOGY_MODEL_OSSIE),
    (line_of(VERIFIER, "- the Tables: ") + "\n",
     line_of(VERIFIER, "- the Tables: ") + "\n"
     + "- the Ossie block, the payload's \"ossie\" (OSSIE OUTPUT below): one entry for each Field that you keep, with the datatype that the parsed values show and the synonyms that the Documentation or the Files give; primary_key only after code in this visit printed that its Fields are unique and nonempty over the Files you measured, else [].\n"),
    ('"revised": {"schema": {...}, "tables": [{...}]}', '"revised": {"schema": {...}, "tables": [{...}], "ossie": {...}}'),
    ('the whole Schema with its "profile", and the Tables that you keep;',
     'the whole Schema with its "profile", its "ossie" block, and the Tables that you keep;'),
)
