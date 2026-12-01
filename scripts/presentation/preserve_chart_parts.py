"""Keep the original native charts and workbook bytes after a text-only edit."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path)
parser.add_argument("draft", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
if args.output.resolve() in {args.source.resolve(), args.draft.resolve()}:
    raise SystemExit("Output must be a separate new file")

def is_chart(name):
    return name.startswith(("ppt/charts/", "ppt/slides/charts/", "ppt/embeddings/"))

with ZipFile(args.source) as source, ZipFile(args.draft) as draft:
    preserved = {name: source.read(name) for name in source.namelist() if is_chart(name)}
    chart_names = {name for name in preserved if name.endswith(".xml") and "/_rels/" not in name}
    draft_charts = {name for name in draft.namelist() if is_chart(name) and name.endswith(".xml") and "/_rels/" not in name}
    if chart_names != draft_charts or len(chart_names) != 2:
        raise SystemExit("The draft no longer has the same two native chart parts")
    if sum(name.endswith(".xlsx") for name in preserved) != 2:
        raise SystemExit("Expected the two original editable chart workbooks")

    ct_name = "[Content_Types].xml"
    ns = "http://schemas.openxmlformats.org/package/2006/content-types"
    ET.register_namespace("", ns)
    content_types = ET.fromstring(draft.read(ct_name))
    keys = {(node.tag, node.get("Extension"), node.get("PartName")) for node in content_types}
    for node in ET.fromstring(source.read(ct_name)):
        key = (node.tag, node.get("Extension"), node.get("PartName"))
        relevant = node.get("Extension") == "xlsx" or is_chart(node.get("PartName", "").lstrip("/"))
        if relevant and key not in keys:
            content_types.append(node)
            keys.add(key)
    with ZipFile(args.output, "x") as output:
        for info in draft.infolist():
            if is_chart(info.filename):
                continue
            data = ET.tostring(content_types, encoding="utf-8", xml_declaration=True) if info.filename == ct_name else draft.read(info.filename)
            output.writestr(info, data)
        for name, data in preserved.items():
            output.writestr(source.getinfo(name), data)

with ZipFile(args.output) as output:
    if any(output.read(name) != data for name, data in preserved.items()):
        raise SystemExit("Original chart/workbook bytes were not preserved")
print(json.dumps({"preserved_parts": len(preserved), "original_workbooks": 2,
                  "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest()}))
