from typing import Any
from pymongo import ASCENDING, IndexModel
from pymongo.errors import DuplicateKeyError

_INDEXED_COLLECTIONS: set[tuple[str, str]] = set()


def build_sim_signature(doc: dict[str, Any]) -> dict[str, float]:
    """Extract normalized (length, width, substrate_height) from a simulation doc."""
    req = doc.get("request", doc)
    patch = req.get("patch", {})
    substrate = req.get("substrate", {})

    return {
        "length": round(float(patch["length"]), 6),
        "width": round(float(patch["width"]), 6),
        "substrate_height": round(float(substrate["thickness"]), 6),
    }


async def _ensure_unique_index(collection) -> None:
    """Create a unique index only after verifying no null signature keys exist."""
    key = (collection.database.name, collection.name)
    if key in _INDEXED_COLLECTIONS:
        return

    has_null_sig = await collection.find_one(
        {
            "$or": [
                {"signature.length": None},
                {"signature.width": None},
                {"signature.substrate_height": None},
            ]
        },
        {"_id": 1},
    )
    if has_null_sig is not None:
        return

    index_spec = [
        ("signature.length", ASCENDING),
        ("signature.width", ASCENDING),
        ("signature.substrate_height", ASCENDING),
    ]
    await collection.create_indexes(
        [IndexModel(index_spec, name="uniq_patch_dimensions", unique=True)]
    )
    _INDEXED_COLLECTIONS.add(key)


async def insert_one_unique(collection, doc: dict[str, Any]) -> bool:
    """Insert doc only if (length, width, thickness) is unique; otherwise do nothing."""
    signature = build_sim_signature(doc)

    # Check both normalized `signature` and legacy nested `request` fields
    existing = await collection.find_one(
        {
            "$or": [
                {"signature": signature},
                {
                    "request.patch.length": signature["length"],
                    "request.patch.width": signature["width"],
                    "request.substrate.thickness": signature["substrate_height"],
                },
            ]
        },
        {"_id": 1},
    )
    if existing is not None:
        return False

    await _ensure_unique_index(collection)

    doc_to_insert = {**doc, "signature": signature}
    try:
        await collection.insert_one(doc_to_insert)
        return True
    except DuplicateKeyError:
        return False