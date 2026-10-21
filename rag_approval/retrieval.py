"""Small, deterministic TF-IDF retrieval and conservative extractive grounding."""

import hashlib
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def retrieve_passages(question: str, directory: Path, top_k: int = 4) -> dict:
    """Rank Markdown body paragraphs by cosine TF-IDF, ties by passage ID."""
    passages = []
    for path in sorted(directory.glob("*.md")):
        body = "\n".join(line for line in path.read_text(encoding="utf-8").splitlines()
                         if not line.startswith("#"))
        for index, paragraph in enumerate(re.split(r"\n\s*\n", body)):
            if paragraph.strip():
                text = " ".join(paragraph.split())
                digest = hashlib.sha256(text.encode()).hexdigest()[:12]
                passages.append({"id": f"{path.stem}-{index}-{digest}",
                                 "source": path.name, "text": text})
    if not passages:
        raise ValueError("Knowledge directory contains no Markdown passages")
    documents = [p["source"] + " " + p["text"] for p in passages]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(documents)
    scores = (matrix @ vectorizer.transform([question]).T).toarray().ravel()
    for passage, score in zip(passages, scores):
        passage["score"] = float(score)
    ranked = sorted(passages, key=lambda p: (-p["score"], p["id"]))[:top_k]
    # This is a deliberately closed-domain demonstration, not a general entailment model.
    domain = {"eu", "europe", "hosted", "hosting", "location", "regions", "logs", "log",
              "retention", "retained", "backup", "backups", "training", "train", "security",
              "encrypted", "encryption", "support", "escalation"}
    # Unknown requested fields (phone number, cipher, certifications, guarantees...)
    # fail closed even when the question also contains a familiar domain keyword.
    stopwords = set("a an the is are do does can could would will be been being of in on at "
                    "to for from by with and or not no it its we you your our their that this "
                    "what which where when how why whether long many much please tell me about".split())
    policy_words = set(tokens(" ".join(documents)))
    question_words = {"europe", "european", "region", "regions", "location", "locations",
                      "log", "backup", "retention", "train", "training", "used", "use", "uses",
                      "store", "stored", "storage", "hosting", "hosted", "customer", "customers"}
    qt = set(tokens(question))
    unknown = qt - stopwords - policy_words - question_words
    supported = bool(qt & domain) and not unknown and ranked[0]["score"] > 0
    return {"supported": supported, "passages": ranked,
            "reason": "Evidence found" if supported else "Question is outside the supplied policies"}


def draft_from_evidence(evidence: dict) -> tuple[str, list[str]]:
    """Make an extractive draft; every complete sentence carries a passage ID."""
    if not evidence["supported"]:
        raise ValueError("Cannot draft an unsupported answer")
    passages = [p for p in evidence["passages"] if p["score"] > 0]
    answer = "\n".join(f"{sentence} [{p['id']}]"
                       for p in passages for sentence in sentences(p["text"]))
    return answer, [p["id"] for p in passages]


def validate_draft(answer: str, citation_ids: list[str], evidence: dict) -> None:
    """Require exact supported sentences and a complete, unique citation set."""
    if not evidence["supported"] or not answer.strip():
        raise ValueError("A supported nonempty answer is required")
    sources = {p["id"]: set(sentences(p["text"])) for p in evidence["passages"]}
    seen = set()
    for line in answer.strip().splitlines():
        match = re.fullmatch(r"(.+?) \[([^\[\]]+)\]", line.strip())
        if not match or match[2] not in sources or match[1] not in sources[match[2]]:
            raise ValueError("Each answer line must exactly match one cited evidence sentence")
        seen.add(match[2])
    if len(set(citation_ids)) != len(citation_ids) or seen != set(citation_ids):
        raise ValueError("Citation IDs must exactly match the answer's unique citations")
