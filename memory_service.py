"""Persistent cross-session patient memory extraction and retrieval."""

from __future__ import annotations

import re
from typing import Any

from backend.database import HospitalDatabase

INSURANCE_PATTERNS = [
    (r"\b(?:blue\s*cross|bcbs|blue\s*shield)\b", "BlueCross BlueShield"),
    (r"\baetna\b", "Aetna"),
    (r"\bunited\s*health(?:care)?|uhc\b", "UnitedHealthcare"),
    (r"\bcigna\b", "Cigna"),
    (r"\bhumana\b", "Humana"),
    (r"\bmedicare\b", "Medicare"),
    (r"\bmedicaid\b", "Medicaid"),
    (r"\btricare\b", "TRICARE"),
    (r"\b(?:no\s+insurance|uninsured|self[\s-]?pay|paying\s+out\s+of\s+pocket)\b", "Self-Pay / Uninsured"),
]

LANGUAGE_PATTERNS = [
    "English",
    "Tamil",
    "Hindi",
    "Spanish",
    "Mandarin",
    "French",
    "Gujarati",
    "Malayalam",
    "Swedish",
    "Korean",
]

DEPARTMENT_KEYWORDS = {
    "cardiology": "Cardiology & Heart Care",
    "heart": "Cardiology & Heart Care",
    "neurology": "Neurology & Stroke Center",
    "migraine": "Neurology & Stroke Center",
    "orthopedics": "Orthopedics & Joint Replacement",
    "orthopedic": "Orthopedics & Joint Replacement",
    "knee": "Orthopedics & Joint Replacement",
    "pediatrics": "Pediatrics & Neonatology",
    "pediatric": "Pediatrics & Neonatology",
    "child": "Pediatrics & Neonatology",
    "oncology": "Oncology & Infusion Center",
    "cancer": "Oncology & Infusion Center",
    "maternity": "Obstetrics, Gynecology & Maternity",
    "obstetrics": "Obstetrics, Gynecology & Maternity",
    "gynecology": "Obstetrics, Gynecology & Maternity",
    "pregnancy": "Obstetrics, Gynecology & Maternity",
    "general medicine": "General & Internal Medicine",
}

DOCTOR_NAMES = [
    "Dr. Elena Vance",
    "Dr. Arjun Kapoor",
    "Dr. Marcus Chen",
    "Dr. Lucia Alvarez",
    "Dr. Vikram Patel",
    "Dr. Claire Miller",
    "Dr. Priya Nair",
    "Dr. Samuel Wright",
    "Dr. Sofia Morales",
    "Dr. Amara Okafor",
    "Dr. Daniel Brooks",
    "Dr. Hannah Lindqvist",
    "Dr. David Kim",
]


class MemoryService:
    """Extracts, stores, and retrieves persistent patient memories."""

    def __init__(self, db: HospitalDatabase) -> None:
        self.db = db

    def process_message(self, patient_id: str, message: str) -> dict[str, Any]:
        """Extract durable facts or forget commands from a patient's message.

        Returns a dict with ``added`` (list of saved memories) and ``deleted_count``.
        """
        added: list[dict[str, Any]] = []
        deleted_count = 0
        text = message.strip()
        lower = text.lower()

        # 1. Explicit "forget ..." command
        forget_match = re.match(
            r"^(?:please\s+)?forget\s+(?:that\s+|my\s+)?(.+?)[.!?]*$",
            lower,
        )
        if forget_match:
            keyword = forget_match.group(1).strip()
            if keyword in {"everything", "all", "all memories", "my profile"}:
                for mem in self.db.list_memories(patient_id):
                    if self.db.delete_memory(mem["id"], patient_id):
                        deleted_count += 1
            else:
                deleted_count = self.db.delete_memories_matching(patient_id, keyword)
            return {"added": added, "deleted_count": deleted_count}

        # 2. Explicit "remember that ..." / "note that ..." command
        remember_match = re.search(
            r"(?:please\s+)?(?:remember|keep in mind|note)\s+(?:that\s+)?([^.!?\n]+)",
            text,
            flags=re.IGNORECASE,
        )
        if remember_match:
            note = remember_match.group(1).strip()
            if len(note) >= 4:
                key_slug = re.sub(r"[^a-z0-9]+", "_", note.lower())[:36].strip("_")
                added.append(
                    self.db.upsert_memory(
                        patient_id=patient_id,
                        category="explicit_note",
                        fact_key=f"note_{key_slug}",
                        fact_value=note,
                        source_message=text,
                        confidence=0.98,
                    )
                )

        # 3. Patient name ("my name is X" / "call me X")
        name_match = re.search(
            r"\b(?:my name is|call me)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b",
            text,
        )
        if name_match:
            added.append(
                self.db.upsert_memory(
                    patient_id=patient_id,
                    category="patient_profile",
                    fact_key="patient_name",
                    fact_value=name_match.group(1).strip(),
                    source_message=text,
                    confidence=0.95,
                )
            )

        # 4. Insurance provider
        for pattern, label in INSURANCE_PATTERNS:
            if re.search(pattern, lower):
                added.append(
                    self.db.upsert_memory(
                        patient_id=patient_id,
                        category="insurance",
                        fact_key="insurance_provider",
                        fact_value=label,
                        source_message=text,
                        confidence=0.95,
                    )
                )
                break

        # 5. Language preference
        detected_lang = None
        if re.search(r"[\u0B80-\u0BFF]", text) or re.search(r"\btamil\b", lower):
            detected_lang = "Tamil"
        elif re.search(r"[\u0900-\u097F]", text) or re.search(r"\bhindi\b", lower):
            detected_lang = "Hindi"
        else:
            for lang in LANGUAGE_PATTERNS:
                if re.search(
                    rf"\b(?:speak|prefer|need|looking for|in)\s+(?:a\s+)?{lang.lower()}\b|\b{lang.lower()}[-\s]?speaking\b",
                    lower,
                ):
                    detected_lang = lang
                    break
        if detected_lang:
            added.append(
                self.db.upsert_memory(
                    patient_id=patient_id,
                    category="preference",
                    fact_key="preferred_language",
                    fact_value=detected_lang,
                    source_message=text,
                    confidence=0.92,
                )
            )

        # 6. Schedule / visit format preference
        if re.search(r"\b(?:prefer|only available|need)\s+(?:an?\s+)?mornings?\b|\bmorning\s+appointments?\b", lower):
            added.append(
                self.db.upsert_memory(
                    patient_id=patient_id,
                    category="preference",
                    fact_key="schedule_preference",
                    fact_value="Prefers morning appointments",
                    source_message=text,
                    confidence=0.9,
                )
            )
        elif re.search(r"\b(?:prefer|only available|need)\s+(?:an?\s+)?(?:evening|afternoon)s?\b|\b(?:evening|afternoon)\s+appointments?\b", lower):
            added.append(
                self.db.upsert_memory(
                    patient_id=patient_id,
                    category="preference",
                    fact_key="schedule_preference",
                    fact_value="Prefers afternoon/evening appointments",
                    source_message=text,
                    confidence=0.9,
                )
            )
        elif re.search(r"\b(?:prefer|need)\s+(?:a\s+)?weekend\b|\bsaturday\s+appointments?\b|\bsunday\s+appointments?\b", lower):
            added.append(
                self.db.upsert_memory(
                    patient_id=patient_id,
                    category="preference",
                    fact_key="schedule_preference",
                    fact_value="Prefers weekend appointments",
                    source_message=text,
                    confidence=0.88,
                )
            )

        if re.search(r"\b(?:prefer|want|need)\s+(?:a\s+)?(?:telemedicine|video\s+visit|virtual\s+consult)\b", lower):
            added.append(
                self.db.upsert_memory(
                    patient_id=patient_id,
                    category="preference",
                    fact_key="visit_mode",
                    fact_value="Interested in telemedicine / video consultations",
                    source_message=text,
                    confidence=0.88,
                )
            )

        # 7. Accessibility & mobility needs
        if re.search(r"\bwheelchair|mobility\s+scooter|walker|mobility\s+aid\b", lower):
            added.append(
                self.db.upsert_memory(
                    patient_id=patient_id,
                    category="accessibility",
                    fact_key="mobility_support",
                    fact_value="Needs wheelchair / mobility assistance on campus",
                    source_message=text,
                    confidence=0.94,
                )
            )
        if re.search(r"\b(?:asl|sign\s+language|hearing\s+impaired|deaf)\b", lower):
            added.append(
                self.db.upsert_memory(
                    patient_id=patient_id,
                    category="accessibility",
                    fact_key="communication_support",
                    fact_value="Needs ASL / hearing accessibility support",
                    source_message=text,
                    confidence=0.94,
                )
            )

        # 8. Allergy mention
        allergy_match = re.search(
            r"\ballergic\s+to\s+([a-zA-Z0-9\s,-]{2,40}?)(?:[.!?;]|$|\band\b)",
            lower,
        )
        if allergy_match:
            allergen = allergy_match.group(1).strip()
            added.append(
                self.db.upsert_memory(
                    patient_id=patient_id,
                    category="clinical_note",
                    fact_key="allergy_note",
                    fact_value=f"Reported allergy: {allergen}",
                    source_message=text,
                    confidence=0.92,
                )
            )

        # 9. Doctor or department interest
        for doc_name in DOCTOR_NAMES:
            last_name = doc_name.split()[-1].lower()
            if doc_name.lower() in lower or re.search(rf"\bdr\.?\s+{last_name}\b", lower):
                added.append(
                    self.db.upsert_memory(
                        patient_id=patient_id,
                        category="care_interest",
                        fact_key="preferred_doctor",
                        fact_value=doc_name,
                        source_message=text,
                        confidence=0.86,
                    )
                )
                break

        for kw, dept_name in DEPARTMENT_KEYWORDS.items():
            if re.search(rf"\b{re.escape(kw)}\b", lower):
                added.append(
                    self.db.upsert_memory(
                        patient_id=patient_id,
                        category="care_interest",
                        fact_key="department_interest",
                        fact_value=dept_name,
                        source_message=text,
                        confidence=0.82,
                    )
                )
                break

        # Deduplicate by memory id while preserving order
        seen_ids: set[str] = set()
        unique_added: list[dict[str, Any]] = []
        for item in added:
            if item["id"] not in seen_ids:
                seen_ids.add(item["id"])
                unique_added.append(item)

        return {"added": unique_added, "deleted_count": deleted_count}

    def get_relevant_memories(
        self, patient_id: str, query: str, limit: int = 6
    ) -> list[dict[str, Any]]:
        """Return persistent memories most relevant to the current query plus core profile facts."""
        memories = self.db.list_memories(patient_id)
        if not memories:
            return []

        query_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        core_categories = {"patient_profile", "insurance", "accessibility", "preference"}

        scored: list[tuple[float, dict[str, Any]]] = []
        for mem in memories:
            mem_tokens = set(
                re.findall(
                    r"[a-z0-9]+",
                    f"{mem['category']} {mem['fact_key']} {mem['fact_value']}".lower(),
                )
            )
            overlap = len(query_tokens & mem_tokens)
            score = overlap * 2.0
            if mem["category"] in core_categories:
                score += 1.5
            if mem["category"] == "explicit_note":
                score += 1.2
            score += float(mem.get("confidence", 0.8)) * 0.5
            scored.append((score, mem))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [mem for _, mem in scored[:limit]]
