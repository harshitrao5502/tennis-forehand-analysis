import json
import math
from pathlib import Path

import jsonschema
import numpy as np

SCHEMA_DIR = Path(__file__).resolve().parent.parent / "schemas"


class OutputExistsError(FileExistsError):
    pass


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError("NaN/inf is not allowed in exported JSON; use null with an explicit status instead")
        return obj
    if isinstance(obj, Path):
        return str(obj)
    return obj


def prepare_run_dir(path, overwrite=False):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise OutputExistsError(f"Output directory {path} already exists and is not empty. Use a new run id or pass --overwrite after confirming.")
    path.mkdir(parents=True, exist_ok=True)
    return path


def check_writable(path, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise OutputExistsError(f"{path} already exists. Refusing to overwrite without --overwrite.")
    return path


def validate(document, schema_name):
    with open(SCHEMA_DIR / schema_name, "r", encoding="utf-8") as fh:
        schema = json.load(fh)
    jsonschema.validate(document, schema)


def write_json(path, document, overwrite=False, schema_name=None):
    path = check_writable(path, overwrite)
    doc = to_jsonable(document)
    if schema_name:
        validate(doc, schema_name)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False)
    tmp.replace(path)
    return path
