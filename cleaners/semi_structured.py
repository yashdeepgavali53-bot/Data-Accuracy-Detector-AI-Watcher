import json
import xml.etree.ElementTree as ET
import pandas as pd


def parse_semi_structured(file_bytes: bytes, file_ext: str):
    """Validates JSON/XML syntax, detects schema drift, and flattens into a DataFrame."""
    schema_errors = []
    raw_text = file_bytes.decode("utf-8", errors="replace").strip()

    if not raw_text:
        return (
            None,
            [{
                "Row": 0,
                "Location": "File Start",
                "Issue": "Empty file uploaded",
                "Action Taken": "Stopped processing",
            }],
        )

    if file_ext == "json":
        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as e:
            return (
                None,
                [{
                    "Row": e.lineno,
                    "Location": f"Line {e.lineno}, Col {e.colno}",
                    "Issue": f"Broken JSON syntax: {e.msg}",
                    "Action Taken": "Fix JSON syntax before cleaning",
                }],
            )

        records = data if isinstance(data, list) else [data]
        if not records or not all(isinstance(r, dict) for r in records):
            return (
                None,
                [{
                    "Row": 1,
                    "Location": "JSON Root",
                    "Issue": "JSON must contain an object or list of objects",
                    "Action Taken": "Stopped processing",
                }],
            )

        # Detect Schema Drift (keys present in some records but missing in others)
        all_keys = set().union(*(r.keys() for r in records))
        for idx, rec in enumerate(records, start=1):
            missing = all_keys - set(rec.keys())
            if missing:
                schema_errors.append({
                    "Row": idx,
                    "Location": f"Record {idx}",
                    "Issue": (
                        f"Schema drift — missing keys: {', '.join(sorted(missing))}"
                    ),
                    "Action Taken": "Auto-filled missing keys with NaN",
                })

        df = pd.json_normalize(records)
        return df, schema_errors

    elif file_ext == "xml":
        try:
            root = ET.fromstring(raw_text)
        except ET.ParseError as e:
            line_num = e.position[0] if hasattr(e, "position") else 1
            return (
                None,
                [{
                    "Row": line_num,
                    "Location": f"XML Line {line_num}",
                    "Issue": f"Malformed XML syntax: {e}",
                    "Action Taken": "Fix XML tags before cleaning",
                }],
            )

        records = []
        all_tags = set()
        for elem in root:
            row_dict = {child.tag: child.text for child in elem}
            records.append(row_dict)
            all_tags.update(row_dict.keys())

        if not records:
            return (
                None,
                [{
                    "Row": 1,
                    "Location": "XML Root",
                    "Issue": "No child records found inside root tag",
                    "Action Taken": "Stopped processing",
                }],
            )

        for idx, rec in enumerate(records, start=1):
            missing = all_tags - set(rec.keys())
            if missing:
                schema_errors.append({
                    "Row": idx,
                    "Location": f"Record {idx}",
                    "Issue": (
                        f"Schema drift — missing tags: {', '.join(sorted(missing))}"
                    ),
                    "Action Taken": "Auto-filled missing tags with NaN",
                })

        df = pd.DataFrame(records)
        return df, schema_errors

    return None, schema_errors