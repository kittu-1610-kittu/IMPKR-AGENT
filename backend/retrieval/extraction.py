"""Pattern-based open information extraction -> KG facts (Eq. 12)."""
from __future__ import annotations

import re

from backend.core import text as T
from backend.core.types import KGFact

PATTERNS = [
    (r"^(?P<s>.+?) (?:is|was) (?:an?|the) (?P<o>[^,.;]+?)(?: who| that| which|,|\.|$)", "is_a", 0.8),
    (r"^(?P<s>.+?) was born (?:on )?(?P<o>(?:\d{1,2} )?(?:January|February|March|April|May|June|July|August|September|October|November|December)?\s?\d{1,2}?,? ?\d{3,4})", "born_on", 0.85),
    (r"^(?P<s>.+?) was born in (?P<o>[A-Z][\w\s,]+?)(?:,| on| in \d|\.|$)", "born_in", 0.8),
    (r"^(?P<s>.+?) died (?:on |in )?(?P<o>(?:\d{1,2} )?(?:[A-Z][a-z]+ )?\d{3,4}(?: BC)?)", "died_on", 0.8),
    (r"^(?P<s>.+?) (?:was|is) directed by (?P<o>[A-Z][\w\s.\-']+?)(?:,|\.| and|$)", "directed_by", 0.85),
    (r"^(?P<s>.+?) (?:was|is) (?:founded|established|started|launched|first published) in (?P<o>\d{4})", "founded_in", 0.85),
    (r"^(?P<s>.+?) (?:is|was) (?:located|situated|based) in (?P<o>[A-Z][\w\s,]+?)(?:\.|,|$)", "located_in", 0.8),
    (r"^(?P<s>.+?) (?:was|were) invented (?:in|around) (?P<o>(?:the )?\d{3,4}s?)", "invented_in", 0.8),
    (r"^(?P<s>.+?) (?:is|was) the capital of (?P<o>[A-Z][\w\s]+?)(?:\.|,|$)", "capital_of", 0.85),
    (r"^(?P<s>.+?) (?:is|was|are) (?:a|an)? ?(?P<o>American|British|English|French|German|Italian|Canadian|Australian|Indian|Japanese|Chinese|Russian|Spanish|Greek)\b", "nationality", 0.75),
    (r"^(?P<s>.+?) (?:wrote|composed|created|founded|designed) (?P<o>[A-Z][^,.;]+)", "created", 0.75),
    (r"^(?P<s>.+?) (?:released|published) in (?P<o>\d{4})", "released_in", 0.8),
]
PRONOUNS = re.compile(r"^(He|She|It|They|The film|The band|The album|The book|The magazine|The company|The city)\b")


def extract_facts(title: str, text: str, source: str, rho_scale: float = 1.0,
                  known_titles: list[str] | None = None, t_s: str | None = None) -> list[KGFact]:
    facts: list[KGFact] = []
    for sent in T.sentences(text):
        s = PRONOUNS.sub(title, sent.strip()) if title else sent.strip()
        for pat, rel, rho in PATTERNS:
            m = re.search(pat, s)
            if not m:
                continue
            subj = m.group("s").strip(" ,")
            obj = m.group("o").strip(" ,")
            if len(subj) > 80 or len(obj) > 80 or not obj:
                continue
            if len(subj.split()) > 8:
                subj = title or subj
            facts.append(KGFact(subj, rel, obj, t_s=t_s, rho=round(rho * rho_scale, 3), source=source))
    # co-mention bridges between documents (multi-hop paths)
    if title and known_titles:
        low = text.lower()
        for other in known_titles:
            if other != title and len(other) > 3 and other.lower() in low:
                facts.append(KGFact(title, "mentions", other, t_s=t_s, rho=round(0.65 * rho_scale, 3), source=source))
    return facts


def extract_code_facts(name: str, code: str, source: str) -> list[KGFact]:
    """Code KG: function -> calls -> API; function -> returns_type -> type."""
    facts = []
    for callee in T.code_identifiers(code):
        if callee != name:
            facts.append(KGFact(name, "calls", callee, rho=0.9, source=source))
    m = re.search(r"->\s*([\w\[\], ]+):", code)
    if m:
        facts.append(KGFact(name, "returns_type", m.group(1).strip(), rho=0.95, source=source))
    return facts
