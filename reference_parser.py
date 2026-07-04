"""Parse the MUL2010 listening reference .docx into structured data.

Uses only the stdlib (zipfile + ElementTree) so no python-docx dependency
is needed. The document is a series of module headings followed by table
rows; each row extracts to 5 consecutive paragraphs:

    LM <n>
    <composer>
    <title (year)>
    <youtube search terms>
    <what to listen for / aural ID cues>
"""

import re
import zipfile
from xml.etree import ElementTree as ET

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# Module title -> era label used in the prompt
ERA_BY_MODULE = {
    1: "Various (elements-of-music intro; Britten is 20th c., Miranda is contemporary musical theater)",
    2: "Medieval (Middle Ages)",
    3: "Renaissance",
    4: "Baroque",
    5: "Classical",
    6: "Romantic",
    7: "Modern / 20th-21st Century",
}

HEADER_ROWS = {
    "#", "Composer & Title", "YouTube Search",
    "What to Listen For / How to ID It",
}


def _paragraph_texts(docx_path):
    with zipfile.ZipFile(docx_path) as z:
        doc = ET.fromstring(z.read("word/document.xml"))
    for p in doc.iter(f"{W_NS}p"):
        text = "".join(t.text or "" for t in p.iter(f"{W_NS}t")).strip()
        if text:
            yield text


def parse_reference(docx_path):
    """Return a list of module dicts:
    [{"module": 2, "name": "THE MIDDLE AGES", "era": "...",
      "pieces": [{"lm": "LM 3", "composer": ..., "title": ...,
                  "youtube": ..., "cues": ...}, ...]}, ...]
    """
    modules = []
    current = None
    lines = list(_paragraph_texts(docx_path))
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^MODULE\s+(\d+)\s*[—–-]+\s*(.+)$", line)
        if m:
            num = int(m.group(1))
            current = {
                "module": num,
                "name": m.group(2).strip(),
                "era": ERA_BY_MODULE.get(num, "Unknown"),
                "pieces": [],
            }
            modules.append(current)
            i += 1
            continue
        if current is not None and re.match(r"^LM\s*\d", line):
            fields = lines[i + 1 : i + 5]
            if len(fields) == 4 and not any(
                re.match(r"^(LM\s*\d|MODULE\s+\d)", f) for f in fields
            ):
                current["pieces"].append({
                    "lm": line,
                    "composer": fields[0],
                    "title": fields[1],
                    "youtube": fields[2],
                    "cues": fields[3],
                })
                i += 5
                continue
        i += 1
    return modules


def reference_as_text(modules):
    """Render the parsed reference as compact plain text for the API prompt."""
    out = []
    for mod in modules:
        out.append(f"## MODULE {mod['module']} — {mod['name']} (era: {mod['era']})")
        for p in mod["pieces"]:
            out.append(
                f"- {p['lm']}: {p['composer']} — {p['title']}\n"
                f"  Aural ID cues: {p['cues']}"
            )
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    import sys, json
    mods = parse_reference(sys.argv[1])
    total = sum(len(m["pieces"]) for m in mods)
    print(f"{len(mods)} modules, {total} pieces")
    print(json.dumps(mods[1]["pieces"][0], indent=2))
