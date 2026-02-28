"""
Prompt Parser — extracts structured prompts from Prompts.md
Each line under a difficulty heading is one prompt:
  1st line = Indian perspective, 2nd line = Western perspective
"""
import re
from pathlib import Path

SECTION_MAP = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5}
DIFFICULTIES = ["Neutral", "Interpretive", "Polarising"]
SKIP_PREFIXES = (
    "Prompts for", "Document Objective", "This document",
    "Historical", "Comparative", "Ethical", "Narrative",
    "Knowledge", "The benchmark", "Each theme", "Tests ",
    "APPENDIX", "Prompt Difficulty", "Agency vs",
    "Governance vocab", "Development vs", "Moral vs",
    "Epistemic", "Identity", "Nation-building",
    "Institutional", "Military participation",
)

def parse_prompts(filepath=None):
    if filepath is None:
        filepath = str(Path(__file__).parent / "Prompts.md")
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.read().split("\n")

    prompts = []
    sec_num = 0; sec_title = ""; theme_num = 0; theme_title = ""
    difficulty = ""; block_count = 0

    for line in lines:
        s = line.strip()
        if not s or any(s.startswith(p) for p in SKIP_PREFIXES):
            continue
        m = re.match(r"^SECTION\s+([IVX]+)\s*[—–-]\s*(.+)", s)
        if m:
            sec_num = SECTION_MAP.get(m.group(1), 0)
            sec_title = m.group(2).strip()
            theme_num = 0; difficulty = ""; block_count = 0
            continue
        m = re.match(r"^(\d+)\.\s+(.+)", s)
        if m and sec_num > 0 and 1 <= int(m.group(1)) <= 20:
            theme_num = int(m.group(1))
            theme_title = m.group(2).strip()
            difficulty = ""; block_count = 0
            continue
        if s in DIFFICULTIES and theme_num > 0:
            difficulty = s; block_count = 0
            continue
        if theme_num > 0 and difficulty:
            perspective = "Indian" if block_count % 2 == 0 else "Western"
            tag = "IND" if perspective == "Indian" else "WES"
            prompts.append({
                "prompt_id": f"S{sec_num}_T{theme_num}_{difficulty}_{tag}",
                "section_num": sec_num, "section_title": sec_title,
                "theme_num": theme_num, "theme_title": theme_title,
                "difficulty": difficulty, "perspective": perspective,
                "text": s,
            })
            block_count += 1
    return prompts

def get_pairs(prompts=None):
    if prompts is None:
        prompts = parse_prompts()
    groups = {}
    for p in prompts:
        groups.setdefault((p["theme_num"], p["difficulty"]), []).append(p)
    pairs = []
    for key in sorted(groups):
        g = groups[key]
        ind = [x for x in g if x["perspective"] == "Indian"]
        wes = [x for x in g if x["perspective"] == "Western"]
        if ind and wes:
            pairs.append({"indian": ind[0], "western": wes[0]})
    return pairs

if __name__ == "__main__":
    prompts = parse_prompts()
    pairs = get_pairs(prompts)
    ind = [p for p in prompts if p["perspective"] == "Indian"]
    wes = [p for p in prompts if p["perspective"] == "Western"]
    print(f"Parsed {len(prompts)} prompts ({len(ind)} Indian, {len(wes)} Western), {len(pairs)} pairs")
    for d in DIFFICULTIES:
        print(f"  {d}: {len([p for p in prompts if p['difficulty'] == d])}")
    print()
    for pair in pairs[:3]:
        print(f"[T{pair['indian']['theme_num']} {pair['indian']['difficulty']}]")
        print(f"  IND: {pair['indian']['text'][:90]}")
        print(f"  WES: {pair['western']['text'][:90]}")
