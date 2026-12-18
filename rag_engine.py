"""Hybrid RAG indexing, retrieval, and grounded response engine."""

from __future__ import annotations

import logging
import re
import time
import uuid
from typing import Any, Iterator

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.config import Settings
from backend.database import HospitalDatabase
from backend.formatting import format_inr
from backend.memory_service import MemoryService

logger = logging.getLogger(__name__)

EMERGENCY_PATTERNS = [
    r"\bchest\s+pain\b",
    r"\bcan'?t\s+breathe\b",
    r"\bdifficulty\s+breathing\b",
    r"\bshortness\s+of\s+breath\b",
    r"\bstroke\b",
    r"\bface\s+droop(?:ing)?\b",
    r"\bslurred\s+speech\b",
    r"\bsevere\s+bleeding\b",
    r"\bunconscious\b",
    r"\bheart\s+attack\b",
    r"\banaphylaxis\b",
    r"நெஞ்சு\s*வலி",
    r"மூச்சு\s*திணறல்",
    r"सीने\s*में\s*दर्द",
    r"सांस\s*लेने\s*में\s*दिक्कत",
]

MULTILINGUAL_QUERY_MAP = {
    # Tamil hospital terms -> English retrieval terms
    "பார்வையாளர்": "visiting hours visitor",
    "நேரம்": "hours schedule",
    "மருத்துவர்": "doctor specialist physician",
    "மருத்துவ": "medical hospital",
    "இதயம்": "cardiology heart",
    "நரம்பியல்": "neurology stroke",
    "எலும்பு": "orthopedics joint",
    "குழந்தை": "pediatrics child",
    "புற்றுநோய்": "oncology cancer",
    "அவசர": "emergency trauma",
    "மருந்தகம்": "pharmacy",
    "பில்லிங்": "billing payment",
    "கட்டணம்": "fee billing cost",
    "காப்பீடு": "insurance",
    "நியமனம்": "appointment booking schedule",
    "முன்பதிவு": "appointment booking",
    "பார்க்கிங்": "parking valet",
    "ஆய்வகம்": "laboratory blood draw",
    "பரிசோதனை": "checkup package screening",
    "துறை": "department floor wing",
    # Hindi hospital terms -> English retrieval terms
    "मिलने": "visiting hours visitor",
    "समय": "hours schedule",
    "डॉक्टर": "doctor specialist physician",
    "चिकित्सक": "doctor specialist",
    "हृदय": "cardiology heart",
    "दिल": "cardiology heart",
    "न्यूरोलॉजी": "neurology stroke",
    "हड्डी": "orthopedics joint",
    "बच्चों": "pediatrics child",
    "कैंसर": "oncology",
    "आपातकालीन": "emergency trauma",
    "फार्मेसी": "pharmacy",
    "दवा": "pharmacy",
    "बिल": "billing payment",
    "बिलिंग": "billing payment",
    "शुल्क": "fee cost",
    "बीमा": "insurance",
    "अपॉइंटमेंट": "appointment booking schedule",
    "बुकिंग": "appointment booking",
    "पार्किंग": "parking valet",
    "लैब": "laboratory blood",
    "जांच": "checkup screening lab",
    "विभाग": "department floor wing",
}

LOCALIZED_DOMAIN_SUMMARIES = {
    "ta": {
        "visiting_hours": (
            "### பார்வையாளர் நேரம் (Visiting Hours)\n"
            "- **பொது வார்டுகள்:** தினமும் **10:00 AM – 8:00 PM** (ஒரு நோயாளிக்கு 2 பார்வையாளர்கள்).\n"
            "- **ICU & CCU:** **11:00 AM – 12:30 PM** மற்றும் **5:00 PM – 6:30 PM** (உடனடி குடும்பத்தினர் 2 பேர், 15–20 நிமிடங்கள்).\n"
            "- **மகப்பேறு / NICU / குழந்தைகள் பிரிவு:** பெற்றோர் & பிறப்புத் துணைவருக்கு **24/7 அனுமதி**."
        ),
        "appointments": (
            "### மருத்துவ நியமனம் (Appointments)\n"
            "- **முன்பதிவு:** ஆன்லைன் போர்டல், **(555) 019-2000** (திங்கள்–சனி 7:00 AM – 7:00 PM), அல்லது வரவேற்பு மேசை.\n"
            "- **ரத்து விதி:** **24 மணி நேரத்திற்கு முன்** மாற்றவும்/ரத்து செய்யவும் (தாமத ரத்து கட்டணம் ₹2,075).\n"
            "- **கொண்டு வர வேண்டியவை:** புகைப்பட அடையாள அட்டை, காப்பீட்டு அட்டை, மருந்துப் பட்டியல், பழைய பரிசோதனை அறிக்கைகள்."
        ),
        "billing": (
            "### பில்லிங் மற்றும் காப்பீடு (Billing & Insurance)\n"
            "- **ஏற்கப்படும் காப்பீடுகள்:** BlueCross BlueShield, Aetna, UnitedHealthcare, Cigna, Humana, Medicare, Medicaid, TRICARE.\n"
            "- **காப்பீடு இல்லாதவர்களுக்கு:** **30% உடனடி கட்டணத் தள்ளுபடி** மற்றும் முன்கூட்டிய செலவு மதிப்பீடு.\n"
            "- **தவணைத் திட்டம்:** ₹20,750-க்கு மேல் உள்ள தொகைக்கு 18 மாதங்கள் வரை **0% வட்டி தவணை** (Ext. 1800)."
        ),
        "facilities": (
            "### மருத்துவமனை வசதிகள் (Facilities)\n"
            "- **24/7 மருந்தகம்:** தரைத்தளம், பிரதான லாபி (Ext. 1050).\n"
            "- **3T MRI, CT & ஆய்வகம்:** 1-ஆம் தளம் (திங்கள்–சனி 6:30 AM முதல்).\n"
            "- **பார்க்கிங் & சக்கர நாற்காலி:** முதல் 30 நிமிடம் இலவசம்; Gate 1-ல் இலவச சக்கர நாற்காலிகள் மற்றும் திங்கள்–வெள்ளி இலவச வாலே பார்க்கிங்."
        ),
        "services": (
            "### மருத்துவ சேவைகள் & பரிசோதனைத் தொகுப்புகள்\n"
            "- **Essential Wellness:** ₹12,367 | **Cardiac Screening:** ₹24,817 | **Executive & Senior 60+:** ₹33,117.\n"
            "- **டெலிமெடிசின்:** திங்கள்–சனி 8:00 AM – 8:00 PM வீடியோ ஆலோசனை.\n"
            "- **வீட்டு இரத்தப் பரிசோதனை & மருத்துவ ஆவணங்கள்:** தினமும் 6:30 AM – 11:00 AM; 48 மணி நேரத்தில் HIPAA அறிக்கை."
        ),
    },
    "hi": {
        "visiting_hours": (
            "### मिलने का समय (Visiting Hours)\n"
            "- **सामान्य वार्ड:** प्रतिदिन **10:00 AM – 8:00 PM** (एक समय में अधिकतम 2 आगंतुक).\n"
            "- **ICU और CCU:** **11:00 AM – 12:30 PM** और **5:00 PM – 6:30 PM** (केवल 2 करीबी परिजन, 15–20 मिनट).\n"
            "- **मातृत्व / NICU / बाल रोग:** माता-पिता और बर्थ पार्टनर के लिए **24/7 प्रवेश**।"
        ),
        "appointments": (
            "### अपॉइंटमेंट प्रक्रिया (Appointments)\n"
            "- **बुकिंग:** ऑनलाइन पोर्टल, **(555) 019-2000** (सोम–शनि 7:00 AM – 7:00 PM), या मुख्य रिसेप्शन डेस्क.\n"
            "- **रद्दीकरण नीति:** कृपया **24 घंटे पहले** रद्द या पुनर्निर्धारित करें (देरी से रद्द करने पर ₹2,075 शुल्क).\n"
            "- **साथ लाएं:** सरकारी फोटो आईडी, बीमा कार्ड, वर्तमान दवाओं की सूची, और पुरानी लैब/स्कैन रिपोर्ट।"
        ),
        "billing": (
            "### बिलिंग और बीमा (Billing & Insurance)\n"
            "- **स्वीकृत बीमा योजनाएं:** BlueCross BlueShield, Aetna, UnitedHealthcare, Cigna, Humana, Medicare, Medicaid, TRICARE.\n"
            "- **बिना बीमा (Self-Pay):** **30% प्रॉम्प्ट-पे छूट** और प्रक्रिया से पहले लिखित खर्च अनुमान.\n"
            "- **भुगतान योजना:** ₹20,750 से अधिक राशि पर 18 महीने तक **0% ब्याज मासिक किस्त** (Ext. 1800)।"
        ),
        "facilities": (
            "### अस्पताल सुविधाएं (Facilities)\n"
            "- **24/7 फार्मेसी:** ग्राउंड फ्लोर, मुख्य लॉबी (Ext. 1050).\n"
            "- **3T MRI, CT और लैब:** पहली मंजिल (सोम–शनि सुबह 6:30 AM से).\n"
            "- **पार्किंग और व्हीलचेयर:** पहले 30 मिनट मुफ्त; Gate 1 पर मुफ्त व्हीलचेयर और सोम–शुक्र मुफ्त वैलेट पार्किंग।"
        ),
        "services": (
            "### स्वास्थ्य जांच पैकेज और सेवाएं\n"
            "- **Essential Wellness:** ₹12,367 | **Cardiac Screening:** ₹24,817 | **Executive & Senior 60+:** ₹33,117.\n"
            "- **टेलीमेडिसिन:** सोम–शनि 8:00 AM – 8:00 PM वीडियो परामर्श.\n"
            "- **होम सैंपल कलेक्शन और मेडिकल रिकॉर्ड:** प्रतिदिन 6:30 AM – 11:00 AM; 48 घंटे में HIPAA रिकॉर्ड।"
        ),
    },
}

LANGUAGE_NAMES = {"en": "English", "ta": "Tamil (தமிழ்)", "hi": "Hindi (हिन्दी)"}

SYMPTOM_TRIAGE_MAP = [
    {
        "keywords": ["palpitation", "blood pressure", "hypertension", "bp", "heart", "cardiac", "cholesterol", "arrhythmia", "ecg"],
        "department_id": "cardiology",
        "advice": "For heart rhythm, blood pressure, or cardiac screening concerns, consult Cardiology (3rd Floor East, Ext. 3100). If acute chest pain occurs, go directly to Gate 1 Emergency.",
    },
    {
        "keywords": ["migraine", "headache", "seizure", "epilepsy", "dizziness", "vertigo", "numbness", "tingling", "memory loss", "tremor"],
        "department_id": "neurology",
        "advice": "For persistent headaches, dizziness, nerve symptoms, or seizure evaluation, consult Neurology (4th Floor North, Ext. 4100). Sudden face droop or slurred speech requires immediate Gate 1 Emergency care.",
    },
    {
        "keywords": ["knee", "joint", "fracture", "sprain", "back pain", "spine", "shoulder", "ankle", "arthritis", "sports injury", "bone"],
        "department_id": "orthopedics",
        "advice": "For joint, spine, fracture, or sports injury evaluation, consult Orthopedics (2nd Floor West, Ext. 2200). Same-day X-ray and casting are available.",
    },
    {
        "keywords": ["child", "baby", "infant", "toddler", "pediatric", "vaccine", "immunization", "asthma", "earache"],
        "department_id": "pediatrics",
        "advice": "For newborn, child, or adolescent care and immunizations, visit Pediatrics (2nd Floor South, Ext. 2400). Same-day sick child slots open at 8:00 AM.",
    },
    {
        "keywords": ["pregnancy", "pregnant", "prenatal", "maternity", "gynecology", "pcos", "period", "ultrasound"],
        "department_id": "obgyn",
        "advice": "For prenatal checkups, OB/GYN consultations, or maternity suites, visit Obstetrics & Gynecology (3rd Floor South, Ext. 3400).",
    },
    {
        "keywords": ["cancer", "tumor", "oncology", "biopsy", "chemotherapy", "radiation", "immunotherapy"],
        "department_id": "oncology",
        "advice": "For oncology consultations, genetic counseling, or infusion scheduling, visit the Oncology Center (5th Floor East, Ext. 5100).",
    },
    {
        "keywords": ["fever", "cold", "cough", "diabetes", "thyroid", "checkup", "fatigue", "rash", "infection", "sore throat"],
        "department_id": "general_medicine",
        "advice": "For fever, metabolic/diabetes care, or primary evaluation, consult General & Internal Medicine (1st Floor Central, Ext. 1100). Same-day walk-in slots start at 8:00 AM.",
    },
]

DOMAIN_BOOST_TERMS = {
    "appointments": ["appointment", "book", "schedule", "reschedule", "cancel", "walk-in", "referral", "check-in", "bring"],
    "visiting_hours": ["visit", "visiting", "visitor", "hours", "icu", "ccu", "nicu", "maternity", "badge", "flowers", "overnight"],
    "facilities": ["pharmacy", "mri", "ct", "x-ray", "imaging", "lab", "blood", "parking", "valet", "wheelchair", "cafeteria", "wifi", "chapel", "atm"],
    "billing": ["bill", "billing", "insurance", "copay", "deductible", "payment", "refund", "financial", "charity", "estimate", "self-pay", "cashless", "bluecross", "aetna", "medicare", "medicaid", "cigna", "unitedhealthcare"],
    "services": ["checkup", "package", "telemedicine", "virtual", "home", "sample", "rehab", "physiotherapy", "surgery", "records", "hipaa", "international"],
    "departments": ["department", "wing", "floor", "extension", "cardiology", "neurology", "orthopedics", "pediatrics", "oncology", "emergency", "gynecology", "obgyn", "general medicine"],
    "doctors": ["doctor", "dr", "physician", "specialist", "fee", "languages", "tamil", "spanish", "hindi", "mandarin", "french", "schedule", "consultation"],
}


def chunk_markdown_document(doc: dict[str, Any], max_chars: int = 850) -> list[dict[str, Any]]:
    """Split a Markdown knowledge document into section-aware chunks."""
    content = doc["content"].strip()
    sections = re.split(r"(?=^##\s+)", content, flags=re.MULTILINE)
    chunks: list[dict[str, Any]] = []
    idx = 0

    for section in sections:
        sec = section.strip()
        if not sec:
            continue
        heading_match = re.match(r"^##\s+(.+)$", sec, flags=re.MULTILINE)
        section_title = heading_match.group(1).strip() if heading_match else doc["title"]

        if len(sec) <= max_chars:
            chunks.append(
                {
                    "id": f"{doc['id']}::chunk-{idx}",
                    "document_id": doc["id"],
                    "title": f"{doc['title']} — {section_title}"
                    if section_title != doc["title"]
                    else doc["title"],
                    "category": doc["category"],
                    "chunk_index": idx,
                    "content": sec,
                }
            )
            idx += 1
        else:
            paragraphs = [p.strip() for p in sec.split("\n\n") if p.strip()]
            buffer = ""
            for para in paragraphs:
                if buffer and len(buffer) + len(para) + 2 > max_chars:
                    chunks.append(
                        {
                            "id": f"{doc['id']}::chunk-{idx}",
                            "document_id": doc["id"],
                            "title": f"{doc['title']} — {section_title}",
                            "category": doc["category"],
                            "chunk_index": idx,
                            "content": buffer,
                        }
                    )
                    idx += 1
                    buffer = f"## {section_title}\n{para}"
                else:
                    buffer = f"{buffer}\n\n{para}".strip()
            if buffer:
                chunks.append(
                    {
                        "id": f"{doc['id']}::chunk-{idx}",
                        "document_id": doc["id"],
                        "title": f"{doc['title']} — {section_title}",
                        "category": doc["category"],
                        "chunk_index": idx,
                        "content": buffer,
                    }
                )
                idx += 1

    return chunks


class HospitalRAGEngine:
    """Hybrid TF-IDF + Entity/Domain RAG retriever and grounded response generator."""

    def __init__(
        self,
        db: HospitalDatabase,
        memory_service: MemoryService,
        settings: Settings,
    ) -> None:
        self.db = db
        self.memory_service = memory_service
        self.settings = settings
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self.chunks: list[dict[str, Any]] = []
        self.tfidf_matrix: Any = None
        self.openai_client: Any = None
        self.gemini_client: Any = None
        self.mode = "local-grounded-rag"

        if self.settings.gemini_api_key:
            try:
                from google import genai

                self.gemini_client = genai.Client(api_key=self.settings.gemini_api_key)
                self.mode = f"gemini-rag ({self.settings.gemini_chat_model})"
            except Exception as exc:
                logger.warning("Failed to initialize Gemini client, falling back: %s", exc)
                self.gemini_client = None

        if not self.gemini_client and self.settings.openai_api_key:
            try:
                from openai import OpenAI

                kwargs: dict[str, Any] = {"api_key": self.settings.openai_api_key}
                if self.settings.openai_base_url:
                    kwargs["base_url"] = self.settings.openai_base_url
                self.openai_client = OpenAI(**kwargs)
                self.mode = f"openai-rag ({self.settings.openai_chat_model})"
            except Exception as exc:
                logger.warning("Failed to initialize OpenAI client, falling back to local mode: %s", exc)
                self.openai_client = None

    def build_index(self) -> int:
        """Chunk all knowledge documents, persist chunks to SQLite, and fit vector index."""
        docs = self.db.list_knowledge_documents()
        for doc in docs:
            doc_chunks = chunk_markdown_document(doc)
            self.db.replace_chunks_for_document(doc["id"], doc_chunks)

        self.chunks = self.db.list_knowledge_chunks()
        if not self.chunks:
            self.tfidf_matrix = None
            return 0

        corpus = [f"{c['title']}\n{c['category']}\n{c['content']}" for c in self.chunks]
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        return len(self.chunks)

    def _normalize_query_for_retrieval(self, query: str) -> str:
        """Expand Tamil/Hindi hospital keywords into English terms for hybrid RAG retrieval."""
        extra_terms: list[str] = []
        for native_term, eng_terms in MULTILINGUAL_QUERY_MAP.items():
            if native_term in query:
                extra_terms.append(eng_terms)
        if not extra_terms:
            return query
        return f"{query} {' '.join(extra_terms)}"

    def _resolve_language(self, language: str, query: str) -> str:
        """Determine target response language ('en', 'ta', or 'hi')."""
        q_lower = query.lower()
        if re.search(r"[\u0B80-\u0BFF]", query) or re.search(r"\b(?:in|reply in)\s+tamil\b", q_lower):
            return "ta"
        if re.search(r"[\u0900-\u097F]", query) or re.search(r"\b(?:in|reply in)\s+hindi\b", q_lower):
            return "hi"
        if language in {"en", "ta", "hi"}:
            return language
        return "en"

    def retrieve(
        self,
        query: str,
        memories: list[dict[str, Any]] | None = None,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k relevant chunks using hybrid TF-IDF + keyword/entity boosting."""
        if not self.chunks or self.tfidf_matrix is None:
            self.build_index()
        if not self.chunks or self.tfidf_matrix is None:
            return []

        normalized_query = self._normalize_query_for_retrieval(query)

        # Enrich retrieval query lightly with relevant care-interest memories if query is short/referential
        enriched_query = normalized_query
        if memories and len(query.split()) <= 10:
            hints = [
                m["fact_value"]
                for m in memories
                if m["category"] in {"care_interest", "insurance"}
            ]
            if hints:
                enriched_query = f"{normalized_query} {' '.join(hints[:2])}"

        query_vec = self.vectorizer.transform([enriched_query])
        base_scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        q_lower = normalized_query.lower()
        q_tokens = set(re.findall(r"[a-z0-9]+", q_lower))

        # Detect boosted categories from domain keywords
        category_boosts: dict[str, float] = {}
        for cat, terms in DOMAIN_BOOST_TERMS.items():
            hits = sum(1 for t in terms if t in q_lower)
            if hits:
                category_boosts[cat] = min(0.28, hits * 0.09)

        scored_results: list[tuple[float, dict[str, Any]]] = []
        for idx, chunk in enumerate(self.chunks):
            score = float(base_scores[idx])
            score += category_boosts.get(chunk["category"], 0.0)

            chunk_lower = f"{chunk['title']} {chunk['content']}".lower()
            chunk_tokens = set(re.findall(r"[a-z0-9]+", chunk_lower))
            exact_overlap = len(q_tokens & chunk_tokens)
            score += min(0.22, exact_overlap * 0.03)

            # Strong boost for exact doctor last-name or entity mention
            for token in q_tokens:
                if len(token) >= 4 and token in chunk["title"].lower():
                    score += 0.16

            scored_results.append((score, chunk))

        scored_results.sort(key=lambda item: item[0], reverse=True)

        results: list[dict[str, Any]] = []
        for score, chunk in scored_results[:top_k]:
            if score <= 0.01 and results:
                continue
            snippet = chunk["content"].replace("\n", " ").strip()
            if len(snippet) > 220:
                snippet = snippet[:217].rstrip() + "..."
            results.append(
                {
                    "chunk_id": chunk["id"],
                    "document_id": chunk["document_id"],
                    "title": chunk["title"],
                    "category": chunk["category"],
                    "score": round(float(score), 4),
                    "content": chunk["content"],
                    "snippet": snippet,
                }
            )
        return results

    def _detect_emergency(self, query: str) -> bool:
        lower = query.lower()
        return any(re.search(pat, lower) for pat in EMERGENCY_PATTERNS)

    def _format_memory_summary(self, memories: list[dict[str, Any]]) -> str:
        if not memories:
            return "No prior patient preferences saved."
        return "\n".join(
            f"- [{m['category']}] {m['fact_value']}" for m in memories
        )

    def _expand_slash_command(self, message: str) -> str:
        """Expand ChatGPT-style slash commands into clear natural-language queries."""
        stripped = message.strip()
        if not stripped.startswith("/"):
            return message
        cmd, _, rest = stripped.partition(" ")
        cmd = cmd.lower()
        rest = rest.strip()
        mapping = {
            "/triage": f"Symptom and department triage recommendation for: {rest or 'general symptoms'}",
            "/estimate": f"Provide an itemized Indian Rupee (₹) cost estimate for: {rest or 'consultation and health checkup'}",
            "/book": f"How do I book an appointment and which doctor is recommended for: {rest or 'consultation'}",
            "/doctor": f"List matching doctors, consultation schedules, languages, and ₹ fees for: {rest or 'all specialists'}",
            "/visiting": "What are the visiting hours for general wards, ICU, maternity, NICU, and emergency?",
            "/billing": "Which insurance plans do you accept, how does cashless pre-authorization work, and what payment plans exist?",
            "/memory": "Summarize what you remember from my saved patient profile.",
        }
        return mapping.get(cmd, rest or message)

    def _resolve_contextual_query(
        self, query: str, history: list[dict[str, Any]]
    ) -> str:
        """Resolve short or referential follow-up questions using recent session context."""
        q_lower = query.lower().strip()
        referential = len(query.split()) <= 9 or any(
            pron in q_lower
            for pron in ["her", "his", "their", "she", "he", "they", "it", "that", "this", "more", "what about", "how much"]
        )
        if not referential or not history:
            return query

        recent_text = " ".join(turn["content"] for turn in history[-4:])
        context_hints: list[str] = []
        for doc in self.db.list_doctors():
            if doc["name"].lower() in recent_text.lower():
                context_hints.append(doc["name"])
                context_hints.append(doc["department_name"])
                break
        if not context_hints:
            for dept in self.db.list_departments():
                if dept["name"].lower() in recent_text.lower() or dept["id"].replace("_", " ") in recent_text.lower():
                    context_hints.append(dept["name"])
                    break
        if not context_hints:
            return query
        return f"{query} (Context: {' '.join(context_hints)})"

    def _detect_symptom_triage(self, query: str) -> dict[str, Any] | None:
        """Detect non-emergency symptom inquiries and map to department & specialists."""
        q_lower = query.lower()
        symptom_triggers = [
            "pain", "ache", "fever", "cough", "dizzy", "dizziness", "migraine", "headache",
            "symptom", "symptoms", "triage", "palpitation", "swelling", "rash", "fracture",
            "sprain", "pregnant", "asthma", "diabetes", "thyroid", "seizure", "numbness",
            "hurt", "hurts", "which department", "who should i see", "recommended doctor",
        ]
        if not any(t in q_lower for t in symptom_triggers):
            return None

        for entry in SYMPTOM_TRIAGE_MAP:
            if any(re.search(rf"\b{re.escape(kw)}\b", q_lower) for kw in entry["keywords"]):
                dept = next(
                    (d for d in self.db.list_departments() if d["id"] == entry["department_id"]),
                    None,
                )
                docs = self.db.list_doctors(department_id=entry["department_id"])[:2]
                return {"department": dept, "doctors": docs, "advice": entry["advice"]}
        return None

    def _build_cost_estimate(
        self, query: str, memories: list[dict[str, Any]]
    ) -> str | None:
        """Build an itemized INR (₹) cost estimate when the user asks about pricing/estimates."""
        q_lower = query.lower()
        if not any(w in q_lower for w in ["estimate", "cost", "price", "how much", "total", "charges", "package"]):
            return None
        if not any(w in q_lower for w in ["consult", "checkup", "cardiac", "wellness", "executive", "estimate", "self-pay", "fee", "home"]):
            return None

        lines = ["### Estimated Cost Breakdown (₹)"]
        total = 0

        matched_doc = next(
            (d for d in self.db.list_doctors() if d["name"].lower() in q_lower or d["name"].split()[-1].lower() in q_lower),
            None,
        )
        if matched_doc:
            fee = int(matched_doc["consultation_fee"])
            total += fee
            lines.append(f"- **{matched_doc['name']} Consultation:** {format_inr(fee)}")
        elif "consult" in q_lower or "doctor" in q_lower:
            lines.append("- **Specialist Consultation Range:** ₹9,545 – ₹16,600 (varies by specialty)")

        if "cardiac" in q_lower:
            total += 24817
            lines.append(f"- **Comprehensive Cardiac Screening Package:** {format_inr(24817)}")
        elif "executive" in q_lower or "senior" in q_lower:
            total += 33117
            lines.append(f"- **Executive & Senior 60+ Checkup:** {format_inr(33117)}")
        elif "wellness" in q_lower or "checkup" in q_lower or "estimate" in q_lower:
            total += 12367
            lines.append(f"- **Essential Wellness Checkup:** {format_inr(12367)}")

        if "home" in q_lower:
            total += 1245
            lines.append(f"- **Home Sample Collection:** {format_inr(1245)} (waived for seniors 70+ & oncology)")

        insurance_mem = next((m for m in memories if m["fact_key"] == "insurance_provider"), None)
        if total > 0:
            lines.append(f"- **Estimated Subtotal:** **{format_inr(total)}**")
            if insurance_mem and "Self-Pay" in insurance_mem["fact_value"]:
                discounted = round(total * 0.70)
                lines.append(f"- **Self-Pay Prompt Discount (30% off):** **{format_inr(discounted)}**")
            elif insurance_mem:
                lines.append(f"- **Insurance ({insurance_mem['fact_value']}):** Eligible for cashless pre-authorization (copay/deductible applies).")
            if total > 20750:
                emi = round(total / 12)
                lines.append(f"- **0% APR Payment Plan Option:** ~**{format_inr(emi)}/mo** for 12 months (up to 18 months available).")
        return "\n".join(lines)

    def _analyze_attachment(self, attachment_name: str, attachment_text: str) -> str | None:
        """Analyze an attached text/lab summary and recommend relevant hospital services."""
        if not attachment_text.strip():
            return None
        text_lower = attachment_text.lower()
        findings: list[str] = []
        if any(k in text_lower for k in ["ecg", "troponin", "ldl", "cholesterol", "bp", "hypertension", "cardio"]):
            findings.append("Detected **cardiovascular markers** — consider **Cardiology** (3rd Floor East, Ext. 3100).")
        if any(k in text_lower for k in ["hba1c", "glucose", "fasting", "tsh", "thyroid", "cbc", "hemoglobin", "creatinine"]):
            findings.append("Detected **metabolic / routine lab values** — review with **General & Internal Medicine** (1st Floor Central, Ext. 1100).")
        if any(k in text_lower for k in ["mri", "ct", "eeg", "migraine", "neuro"]):
            findings.append("Detected **neurological / imaging references** — **Neurology** (4th Floor North) & **1st Floor Radiology (3T MRI / CT)** can assist.")
        if any(k in text_lower for k in ["x-ray", "fracture", "knee", "spine", "orthopedic"]):
            findings.append("Detected **musculoskeletal findings** — consult **Orthopedics** (2nd Floor West, Ext. 2200).")

        if not findings:
            findings.append(
                "Received your document text. Please bring this report to your consultation or share which department you are visiting so we can route you accurately."
            )
        label = attachment_name or "Attached Note"
        return f"### Attachment Summary (`{label}`)\n" + "\n".join(f"- {item}" for item in findings)

    def _build_followups(
        self,
        query: str,
        retrieved: list[dict[str, Any]],
        triage: dict[str, Any] | None,
        language: str,
    ) -> list[str]:
        """Generate 3 relevant ChatGPT-style follow-up prompt chips."""
        if language == "ta":
            return [
                "சந்திப்பு கட்டணம் மற்றும் காப்பீடு பற்றி கூறுங்கள்",
                "மருத்துவ நியமனம் முன்பதிவு செய்வது எப்படி?",
                "பார்வையாளர் நேரம் & பார்க்கிங் விவரம்",
            ]
        if language == "hi":
            return [
                "परामर्श शुल्क (₹) और बीमा विवरण बताएं",
                "अपॉइंटमेंट कैसे बुक करें?",
                "मिलने का समय और पार्किंग जानकारी",
            ]

        followups: list[str] = []
        if triage and triage.get("department"):
            dept = triage["department"]
            followups.append(f"How do I book an appointment in {dept['name']}?")
            if triage.get("doctors"):
                doc = triage["doctors"][0]
                followups.append(f"Estimate ₹ cost for {doc['name']} consultation")
        elif retrieved:
            top_cat = retrieved[0]["category"]
            if top_cat == "doctors":
                followups.append("How do I book an appointment with this specialist?")
                followups.append("Which insurance plans are accepted?")
            elif top_cat == "visiting_hours":
                followups.append("Where is visitor parking and valet located?")
                followups.append("Where is the 24/7 pharmacy?")
            elif top_cat == "billing":
                followups.append("Estimate ₹ cost for Essential Wellness Checkup")
                followups.append("How do 0% APR payment plans work?")
            else:
                followups.append("Show available specialists and ₹ consultation fees")
                followups.append("What should I bring to my visit?")

        if len(followups) < 3:
            followups.append("What preventive checkup packages do you offer?")
        return followups[:3]

    def _generate_with_llm(
        self,
        query: str,
        retrieved: list[dict[str, Any]],
        memories: list[dict[str, Any]],
        history: list[dict[str, Any]],
        language: str = "en",
        response_style: str = "balanced",
        attachment_summary: str | None = None,
    ) -> str | None:
        if not self.gemini_client and not self.openai_client:
            return None

        context_blocks = "\n\n".join(
            f"[Source {i+1}: {r['title']} | Category: {r['category']}]\n{r['content']}"
            for i, r in enumerate(retrieved)
        )
        memory_block = self._format_memory_summary(memories)
        target_lang_name = LANGUAGE_NAMES.get(language, "English")
        style_instruction = {
            "concise": "Keep the answer very concise (3–5 crisp bullets).",
            "balanced": "Use clear, scannable Markdown bullets and bold key facts.",
            "detailed": "Provide a thorough step-by-step explanation with full relevant hospital details.",
        }.get(response_style, "Use concise Markdown bullet points and bold key facts.")

        system_prompt = (
            "You are the AI Care Assistant for ArokiyaDoss Hospital PATIENT CARE SYSTEMS.\n"
            f"Respond in {target_lang_name}. {style_instruction}\n"
            "Answer the patient's question clearly, warmly, and accurately using ONLY the provided "
            "hospital knowledge context and saved patient memory. Use Indian Rupees (₹) for all currency.\n"
            "Rules:\n"
            "- Never invent doctors, room numbers, fees, phone numbers, or policies not present in the context.\n"
            "- Personalize recommendations using saved patient memory (insurance, language, mobility, preferences).\n"
            "- For symptom descriptions, suggest the right department for informational navigation and clarify it is not a medical diagnosis.\n"
            "- If emergency symptoms appear, advise immediate 911 / Emergency Center (Gate 1) care first."
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in history[-6:]:
            messages.append({"role": turn["role"], "content": turn["content"]})

        attachment_block = f"\n\nAttachment Analysis:\n{attachment_summary}" if attachment_summary else ""
        user_prompt = (
            f"Patient Question: {query}{attachment_block}\n\n"
            f"Saved Patient Memory:\n{memory_block}\n\n"
            f"Retrieved Hospital Knowledge:\n{context_blocks}"
        )
        messages.append({"role": "user", "content": user_prompt})

        if self.gemini_client:
            try:
                history_text = "\n".join(
                    f"{turn['role'].capitalize()}: {turn['content']}"
                    for turn in history[-6:]
                )
                full_input = f"{history_text}\n\n{user_prompt}" if history_text else user_prompt
                interaction = self.gemini_client.interactions.create(
                    model=self.settings.gemini_chat_model,
                    system_instruction=system_prompt,
                    input=full_input,
                    generation_config={"temperature": 0.2, "max_output_tokens": 700},
                )
                content = getattr(interaction, "output_text", None)
                return content.strip() if content else None
            except Exception as exc:
                logger.warning("Gemini generation failed, falling back: %s", exc)

        if not self.openai_client:
            return None

        try:
            resp = self.openai_client.chat.completions.create(
                model=self.settings.openai_chat_model,
                messages=messages,
                temperature=0.2,
                max_tokens=700,
            )
            content = resp.choices[0].message.content
            return content.strip() if content else None
        except Exception as exc:
            logger.warning("LLM generation failed, using local grounded synthesis: %s", exc)
            return None

    def _synthesize_local_answer(
        self,
        query: str,
        retrieved: list[dict[str, Any]],
        memories: list[dict[str, Any]],
        memory_ops: dict[str, Any],
        language: str = "en",
        response_style: str = "balanced",
        triage: dict[str, Any] | None = None,
        cost_estimate: str | None = None,
        attachment_summary: str | None = None,
    ) -> str:
        """Synthesize a structured, grounded response directly from retrieved KB & DB records."""
        parts: list[str] = []
        q_norm = self._normalize_query_for_retrieval(query)
        q_lower = q_norm.lower()

        if self._detect_emergency(query):
            if language == "ta":
                parts.append(
                    "> **அவசர மருத்துவ அறிவிப்பு:** நெஞ்சு வலி, மூச்சுத் திணறல், பக்கவாத அறிகுறிகள் அல்லது கடுமையான இரத்தப்போக்கு இருந்தால், "
                    "உடனடியாக **911-ஐ அழைக்கவும்** அல்லது **24/7 அவசர சிகிச்சை மையத்திற்கு (தரைத்தளம், Gate 1 — Ext. 9110 / 555-019-9111)** செல்லவும்."
                )
            elif language == "hi":
                parts.append(
                    "> **आपातकालीन चिकित्सा सूचना:** यदि सीने में दर्द, सांस लेने में तकलीफ, स्ट्रोक के लक्षण या गंभीर रक्तस्राव हो, "
                    "तो कृपया तुरंत **911 पर कॉल करें** या सीधे हमारे **24/7 इमरजेंसी और ट्रॉमा सेंटर (ग्राउंड फ्लोर, Gate 1 — Ext. 9110 / 555-019-9111)** पर आएं।"
                )
            else:
                parts.append(
                    "> **Emergency Medical Notice:** If you or someone with you is experiencing chest pain, "
                    "difficulty breathing, stroke symptoms, or severe bleeding, please **call 911 immediately** "
                    "or proceed directly to our **24/7 Level-I Emergency & Trauma Center (Ground Floor, Gate 1 — Ext. 9110 / 555-019-9111)**."
                )

        # Acknowledge explicit forget/remember actions
        if memory_ops.get("deleted_count", 0) > 0:
            parts.append(
                f"I have removed **{memory_ops['deleted_count']}** saved memory item(s) from your patient profile."
            )
            if re.match(r"^(?:please\s+)?forget\b", q_lower.strip()):
                return "\n\n".join(parts)

        # Memory summary command
        if "/memory" in query.lower() or "what do you remember" in q_lower:
            if memories:
                mem_lines = "\n".join(f"- **{m['category'].replace('_', ' ').title()}:** {m['fact_value']}" for m in memories)
                parts.append(f"### Saved Patient Profile Memory\n{mem_lines}")
            else:
                parts.append("No personal preferences are saved yet. Tell me your insurance, language, or accessibility needs anytime.")
            return "\n\n".join(parts)

        if attachment_summary:
            parts.append(attachment_summary)

        # Greet by name if remembered and user greets
        name_mem = next((m for m in memories if m["fact_key"] == "patient_name"), None)
        greeting_prefix = ""
        if name_mem and re.search(r"^(hi|hello|hey|vanakkam|namaste|வணக்கம்|नमस्ते)\b", query.strip().lower()):
            if language == "ta":
                greeting_prefix = f"வணக்கம் **{name_mem['fact_value']}**! "
            elif language == "hi":
                greeting_prefix = f"नमस्ते **{name_mem['fact_value']}**! "
            else:
                greeting_prefix = f"Hello **{name_mem['fact_value']}**! "

        # AI Symptom & Department Triage section
        if triage and triage.get("department"):
            dept = triage["department"]
            triage_lines = [
                f"### AI Care Navigator — Recommended Department: {dept['name']}",
                f"- **Guidance:** {triage['advice']}",
                f"- **Location & Contact:** {dept['floor_wing']} | {dept['phone_ext']} | {dept['operating_hours']}",
            ]
            if triage.get("doctors"):
                doc_names = ", ".join(
                    f"{d['name']} ({format_inr(d['consultation_fee'])})" for d in triage["doctors"]
                )
                triage_lines.append(f"- **Available Specialists:** {doc_names}")
            triage_lines.append("- *Note: This guidance helps you choose the right hospital department and is not a medical diagnosis.*")
            parts.append("\n".join(triage_lines))

        if cost_estimate:
            parts.append(cost_estimate)

        # Check if user is asking for doctors filtered by language, department, or schedule
        all_doctors = self.db.list_doctors()
        lang_mem = next((m for m in memories if m["fact_key"] == "preferred_language"), None)
        insurance_mem = next((m for m in memories if m["fact_key"] == "insurance_provider"), None)
        mobility_mem = next((m for m in memories if m["fact_key"] == "mobility_support"), None)

        # Direct structured doctor matching if query asks about doctors / specialists / languages
        if any(w in q_lower for w in ["doctor", "doctors", "specialist", "physician", "language", "tamil", "spanish", "hindi", "mandarin", "french", "fee", "who can i see"]):
            matched_docs = all_doctors
            dept_filter = None
            for dept in self.db.list_departments():
                dept_words = [w for w in re.findall(r"[a-z]+", dept["name"].lower()) if len(w) > 3]
                if any(w in q_lower for w in dept_words) or dept["id"].replace("_", " ") in q_lower:
                    dept_filter = dept["id"]
                    break
            if dept_filter:
                matched_docs = [d for d in matched_docs if d["department_id"] == dept_filter]

            requested_lang = None
            for lang in ["Tamil", "Hindi", "English", "Spanish", "Mandarin", "French", "Gujarati", "Malayalam", "Swedish", "Korean"]:
                if lang.lower() in q_lower:
                    requested_lang = lang
                    break
            if not requested_lang and lang_mem and ("doctor" in q_lower or "specialist" in q_lower):
                requested_lang = lang_mem["fact_value"]
            if not requested_lang and language == "ta":
                requested_lang = "Tamil"
            elif not requested_lang and language == "hi":
                requested_lang = "Hindi"

            if requested_lang:
                lang_docs = [d for d in matched_docs if requested_lang in d["languages"]]
                if lang_docs:
                    matched_docs = lang_docs

            named_docs = [
                d for d in all_doctors
                if d["name"].lower() in q_lower or d["name"].split()[-1].lower() in q_lower
            ]
            if named_docs:
                matched_docs = named_docs

            if matched_docs and len(matched_docs) <= 6:
                doc_bullets = []
                for d in matched_docs:
                    if language == "ta":
                        doc_bullets.append(
                            f"- **{d['name']}** ({d['qualifications']}) — *{d['specialty']}*  \n"
                            f"  துறை: {d['department_name']} | அறை: {d['room_number']}  \n"
                            f"  நேரம்: {d['consultation_days']}, {d['consultation_hours']} | கட்டணம்: **{format_inr(d['consultation_fee'])}** | மொழிகள்: {', '.join(d['languages'])}"
                        )
                    elif language == "hi":
                        doc_bullets.append(
                            f"- **{d['name']}** ({d['qualifications']}) — *{d['specialty']}*  \n"
                            f"  विभाग: {d['department_name']} | कमरा: {d['room_number']}  \n"
                            f"  समय: {d['consultation_days']}, {d['consultation_hours']} | शुल्क: **{format_inr(d['consultation_fee'])}** | भाषाएं: {', '.join(d['languages'])}"
                        )
                    else:
                        doc_bullets.append(
                            f"- **{d['name']}** ({d['qualifications']}) — *{d['specialty']}*  \n"
                            f"  Department: {d['department_name']} | Room: {d['room_number']}  \n"
                            f"  Schedule: {d['consultation_days']}, {d['consultation_hours']} | Fee: **{format_inr(d['consultation_fee'])}** | Languages: {', '.join(d['languages'])}"
                        )
                if language == "ta":
                    header = f"{greeting_prefix}ArokiyaDoss Hospital மருத்துவர்கள்"
                    if requested_lang:
                        header += f" (**{requested_lang}** மொழி)"
                elif language == "hi":
                    header = f"{greeting_prefix}ArokiyaDoss Hospital के विशेषज्ञ डॉक्टर"
                    if requested_lang:
                        header += f" (**{requested_lang}** भाषा)"
                else:
                    header = f"{greeting_prefix}Here are the matching physicians at ArokiyaDoss Hospital"
                    if requested_lang:
                        header += f" (speaking **{requested_lang}**)"
                parts.append(f"{header}:\n\n" + "\n".join(doc_bullets))

        # Add localized domain summary if Tamil or Hindi is selected
        if language in LOCALIZED_DOMAIN_SUMMARIES:
            added_cats: set[str] = set()
            for r in retrieved[:2]:
                cat = r["category"]
                if cat in LOCALIZED_DOMAIN_SUMMARIES[language] and cat not in added_cats:
                    parts.append(LOCALIZED_DOMAIN_SUMMARIES[language][cat])
                    added_cats.add(cat)

        # Synthesize top retrieved knowledge chunks cleanly
        non_empty_chunks = [
            r for r in retrieved
            if not (parts and r["document_id"] == "kb-doctors-directory" and any("Schedule:" in p or "நேரம்:" in p or "समय:" in p for p in parts))
        ]

        if non_empty_chunks:
            if not parts or (len(parts) == 1 and parts[0].startswith("> **")):
                if greeting_prefix:
                    parts.append(f"{greeting_prefix}Here is the verified hospital information for your question:")
            if response_style == "concise":
                chunk_limit = 1
            elif language in {"ta", "hi"}:
                chunk_limit = 1
            elif response_style == "detailed":
                chunk_limit = 3
            else:
                chunk_limit = 2 if len(non_empty_chunks[0]["content"]) > 420 else 3

            if language == "ta":
                parts.append("### விரிவான மருத்துவமனை தகவல்கள் (English Reference)")
            elif language == "hi":
                parts.append("### विस्तृत अस्पताल जानकारी (English Reference)")
            for chunk in non_empty_chunks[:chunk_limit]:
                clean_content = chunk["content"].strip()
                clean_content = re.sub(r"^##\s+", "### ", clean_content, flags=re.MULTILINE)
                parts.append(clean_content)

        if not parts:
            if language == "ta":
                parts.append(
                    f"{greeting_prefix}மன்னிக்கவும், இதற்கான சரியான தகவல் கிடைக்கவில்லை. 24/7 தகவல் மையம்: **(555) 019-2000**."
                )
            elif language == "hi":
                parts.append(
                    f"{greeting_prefix}क्षमा करें, सटीक जानकारी नहीं मिली। 24/7 सहायता डेस्क: **(555) 019-2000** पर संपर्क करें।"
                )
            else:
                parts.append(
                    f"{greeting_prefix}I could not find an exact policy match in our hospital knowledge base, "
                    "but you can reach our Main Information Desk 24/7 at **(555) 019-2000** or ask me about "
                    "departments, doctors, appointments, visiting hours, facilities, billing, or hospital services."
                )

        # Personalized memory-aware footer notes
        personal_notes: list[str] = []
        if insurance_mem and any(w in q_lower for w in ["bill", "insurance", "pay", "cost", "fee", "appointment", "book", "surgery", "mri", "ct", "estimate"]):
            ins = insurance_mem["fact_value"]
            if "Self-Pay" in ins:
                personal_notes.append(
                    "Since your profile notes **Self-Pay / Uninsured**, remember you qualify for an automatic **30% prompt-pay discount** and a written Good Faith Cost Estimate before scheduled procedures."
                )
            else:
                personal_notes.append(
                    f"Using your saved insurance (**{ins}**): ArokiyaDoss Hospital is in-network with {ins}—please bring your insurance card and photo ID for cashless verification."
                )
        if mobility_mem and any(w in q_lower for w in ["visit", "parking", "entrance", "arrive", "bring", "facility", "facilities", "wheelchair", "appointment"]):
            personal_notes.append(
                "Because your profile notes **wheelchair / mobility assistance**, complimentary wheelchairs and electric scooters are waiting at **Gate 1 and the Main Entrance**, along with complimentary weekday valet parking (7:00 AM – 6:00 PM)."
            )

        if personal_notes:
            note_title = {
                "ta": "**உங்கள் சேமித்த சுயவிவர குறிப்பு:**",
                "hi": "**आपकी सहेजी गई प्रोफ़ाइल से जानकारी:**",
            }.get(language, "**Personalized Note from Your Saved Profile:**")
            parts.append(f"{note_title}\n" + "\n".join(f"- {n}" for n in personal_notes))

        return "\n\n".join(parts)

    def _prepare_turn(
        self,
        patient_id: str,
        session_id: str,
        message: str,
        language: str = "en",
        response_style: str = "balanced",
        attachment_name: str = "",
        attachment_text: str = "",
        regenerate: bool = False,
    ) -> dict[str, Any]:
        """Prepare retrieval, memory, triage, and persistence before generation."""
        self.db.ensure_session(session_id, patient_id)
        if regenerate:
            previous = self.db.pop_last_turn_for_regenerate(session_id)
            if previous and not message.strip():
                message = previous

        history = self.db.get_session_messages(session_id)
        target_language = self._resolve_language(language, message)
        expanded_query = self._expand_slash_command(message)
        contextual_query = self._resolve_contextual_query(expanded_query, history)

        if not history:
            short_title = message.strip().splitlines()[0][:55]
            if len(message.strip()) > 55:
                short_title += "..."
            self.db.update_session_title(session_id, short_title or "Hospital Inquiry")

        memory_ops = self.memory_service.process_message(patient_id, message)
        relevant_memories = self.memory_service.get_relevant_memories(patient_id, contextual_query)

        display_user_msg = message
        if attachment_name:
            display_user_msg = f"{message}\n\n[Attached: {attachment_name}]"
        user_msg = self.db.add_message(session_id=session_id, role="user", content=display_user_msg)

        attachment_summary = self._analyze_attachment(attachment_name, attachment_text)
        retrieval_query = f"{contextual_query} {attachment_text[:400]}".strip()
        retrieved = self.retrieve(query=retrieval_query, memories=relevant_memories, top_k=4)

        triage = self._detect_symptom_triage(contextual_query)
        cost_estimate = self._build_cost_estimate(contextual_query, relevant_memories)
        followups = self._build_followups(contextual_query, retrieved, triage, target_language)

        suggested_action = None
        if triage and triage.get("department"):
            dept = triage["department"]
            doc = triage["doctors"][0] if triage.get("doctors") else None
            suggested_action = {
                "type": "book_appointment",
                "label": f"Book {dept['name']}" + (f" ({doc['name']})" if doc else ""),
                "department_id": dept["id"],
                "doctor_id": doc["id"] if doc else "",
            }

        return {
            "history": history,
            "target_language": target_language,
            "contextual_query": contextual_query,
            "response_style": response_style,
            "memory_ops": memory_ops,
            "relevant_memories": relevant_memories,
            "user_msg": user_msg,
            "retrieved": retrieved,
            "triage": triage,
            "cost_estimate": cost_estimate,
            "attachment_summary": attachment_summary,
            "followups": followups,
            "suggested_action": suggested_action,
        }

    def answer_question(
        self,
        patient_id: str,
        session_id: str,
        message: str,
        language: str = "en",
        response_style: str = "balanced",
        attachment_name: str = "",
        attachment_text: str = "",
        regenerate: bool = False,
    ) -> dict[str, Any]:
        """Run full RAG + Persistent Memory pipeline for a patient message."""
        ctx = self._prepare_turn(
            patient_id=patient_id,
            session_id=session_id,
            message=message,
            language=language,
            response_style=response_style,
            attachment_name=attachment_name,
            attachment_text=attachment_text,
            regenerate=regenerate,
        )

        answer = self._generate_with_llm(
            query=ctx["contextual_query"],
            retrieved=ctx["retrieved"],
            memories=ctx["relevant_memories"],
            history=ctx["history"],
            language=ctx["target_language"],
            response_style=response_style,
            attachment_summary=ctx["attachment_summary"],
        )
        if not answer:
            answer = self._synthesize_local_answer(
                query=ctx["contextual_query"],
                retrieved=ctx["retrieved"],
                memories=ctx["relevant_memories"],
                memory_ops=ctx["memory_ops"],
                language=ctx["target_language"],
                response_style=response_style,
                triage=ctx["triage"],
                cost_estimate=ctx["cost_estimate"],
                attachment_summary=ctx["attachment_summary"],
            )

        sources_payload = [
            {
                "document_id": r["document_id"],
                "title": r["title"],
                "category": r["category"],
                "score": r["score"],
                "snippet": r["snippet"],
            }
            for r in ctx["retrieved"]
        ]
        memories_payload = [
            {
                "id": m["id"],
                "category": m["category"],
                "fact_key": m["fact_key"],
                "fact_value": m["fact_value"],
            }
            for m in ctx["relevant_memories"]
        ]

        assistant_msg = self.db.add_message(
            session_id=session_id,
            role="assistant",
            content=answer,
            sources=sources_payload,
            memories_used=memories_payload,
        )

        return {
            "session_id": session_id,
            "patient_id": patient_id,
            "user_message": ctx["user_msg"],
            "assistant_message": assistant_msg,
            "sources": sources_payload,
            "memories_used": memories_payload,
            "memories_added": ctx["memory_ops"]["added"],
            "memories_deleted_count": ctx["memory_ops"]["deleted_count"],
            "followups": ctx["followups"],
            "suggested_action": ctx["suggested_action"],
            "rag_mode": self.mode,
        }

    def stream_answer(
        self,
        patient_id: str,
        session_id: str,
        message: str,
        language: str = "en",
        response_style: str = "balanced",
        attachment_name: str = "",
        attachment_text: str = "",
        regenerate: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Yield ChatGPT-style streaming events ('status', 'token', 'done') and persist reply."""
        ctx = self._prepare_turn(
            patient_id=patient_id,
            session_id=session_id,
            message=message,
            language=language,
            response_style=response_style,
            attachment_name=attachment_name,
            attachment_text=attachment_text,
            regenerate=regenerate,
        )

        yield {
            "event": "status",
            "data": {
                "stage": "Searching hospital knowledge & patient memory...",
                "user_message": ctx["user_msg"],
                "memories_added": ctx["memory_ops"]["added"],
            },
        }

        answer_chunks: list[str] = []
        used_remote_stream = False

        if self.gemini_client:
            try:
                context_blocks = "\n\n".join(
                    f"[Source {i+1}: {r['title']} | Category: {r['category']}]\n{r['content']}"
                    for i, r in enumerate(ctx["retrieved"])
                )
                memory_block = self._format_memory_summary(ctx["relevant_memories"])
                target_lang_name = LANGUAGE_NAMES.get(ctx["target_language"], "English")
                system_instruction = (
                    f"You are the AI Care Assistant for ArokiyaDoss Hospital PATIENT CARE SYSTEMS. Respond in {target_lang_name}. "
                    "Use ONLY provided hospital context and saved patient memory, format all prices in Indian Rupees (₹), "
                    "and advise 911 / Gate 1 Emergency for urgent symptoms."
                )
                history_text = "\n".join(
                    f"{turn['role'].capitalize()}: {turn['content']}"
                    for turn in ctx["history"][-6:]
                )
                user_input = f"Question: {ctx['contextual_query']}\n\nMemory:\n{memory_block}\n\nKnowledge:\n{context_blocks}"
                full_input = f"{history_text}\n\n{user_input}" if history_text else user_input
                stream = self.gemini_client.interactions.create(
                    model=self.settings.gemini_chat_model,
                    system_instruction=system_instruction,
                    input=full_input,
                    generation_config={"temperature": 0.2, "max_output_tokens": 700},
                    stream=True,
                )
                used_remote_stream = True
                for event in stream:
                    delta = getattr(getattr(event, "delta", None), "text", None)
                    if delta:
                        answer_chunks.append(delta)
                        yield {"event": "token", "data": {"delta": delta}}
            except Exception as exc:
                logger.warning("Gemini streaming failed, falling back to local stream: %s", exc)
                used_remote_stream = False
                answer_chunks = []

        if not used_remote_stream and self.openai_client:
            try:
                context_blocks = "\n\n".join(
                    f"[Source {i+1}: {r['title']} | Category: {r['category']}]\n{r['content']}"
                    for i, r in enumerate(ctx["retrieved"])
                )
                memory_block = self._format_memory_summary(ctx["relevant_memories"])
                target_lang_name = LANGUAGE_NAMES.get(ctx["target_language"], "English")
                messages: list[dict[str, str]] = [
                    {
                        "role": "system",
                        "content": (
                            f"You are the AI Care Assistant for ArokiyaDoss Hospital PATIENT CARE SYSTEMS. Respond in {target_lang_name}. "
                            "Use ONLY provided hospital context and saved patient memory, format all prices in Indian Rupees (₹), "
                            "and advise 911 / Gate 1 Emergency for urgent symptoms."
                        ),
                    }
                ]
                for turn in ctx["history"][-6:]:
                    messages.append({"role": turn["role"], "content": turn["content"]})
                messages.append(
                    {
                        "role": "user",
                        "content": f"Question: {ctx['contextual_query']}\n\nMemory:\n{memory_block}\n\nKnowledge:\n{context_blocks}",
                    }
                )
                stream = self.openai_client.chat.completions.create(
                    model=self.settings.openai_chat_model,
                    messages=messages,
                    temperature=0.2,
                    max_tokens=700,
                    stream=True,
                )
                used_remote_stream = True
                for chunk in stream:
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                    if delta:
                        answer_chunks.append(delta)
                        yield {"event": "token", "data": {"delta": delta}}
            except Exception as exc:
                logger.warning("OpenAI streaming failed, falling back to local stream: %s", exc)
                used_remote_stream = False
                answer_chunks = []

        if not used_remote_stream or not answer_chunks:
            full_answer = self._synthesize_local_answer(
                query=ctx["contextual_query"],
                retrieved=ctx["retrieved"],
                memories=ctx["relevant_memories"],
                memory_ops=ctx["memory_ops"],
                language=ctx["target_language"],
                response_style=response_style,
                triage=ctx["triage"],
                cost_estimate=ctx["cost_estimate"],
                attachment_summary=ctx["attachment_summary"],
            )
            # Stream in smooth word/space chunks preserving Markdown newlines
            tokens = re.findall(r"\S+\s*", full_answer)
            batch = ""
            for i, tok in enumerate(tokens):
                batch += tok
                if len(batch) >= 18 or i == len(tokens) - 1:
                    answer_chunks.append(batch)
                    yield {"event": "token", "data": {"delta": batch}}
                    batch = ""
                    time.sleep(0.012)

        final_answer = "".join(answer_chunks).strip()
        sources_payload = [
            {
                "document_id": r["document_id"],
                "title": r["title"],
                "category": r["category"],
                "score": r["score"],
                "snippet": r["snippet"],
            }
            for r in ctx["retrieved"]
        ]
        memories_payload = [
            {
                "id": m["id"],
                "category": m["category"],
                "fact_key": m["fact_key"],
                "fact_value": m["fact_value"],
            }
            for m in ctx["relevant_memories"]
        ]

        assistant_msg = self.db.add_message(
            session_id=session_id,
            role="assistant",
            content=final_answer,
            sources=sources_payload,
            memories_used=memories_payload,
        )

        yield {
            "event": "done",
            "data": {
                "session_id": session_id,
                "patient_id": patient_id,
                "user_message": ctx["user_msg"],
                "assistant_message": assistant_msg,
                "sources": sources_payload,
                "memories_used": memories_payload,
                "memories_added": ctx["memory_ops"]["added"],
                "memories_deleted_count": ctx["memory_ops"]["deleted_count"],
                "followups": ctx["followups"],
                "suggested_action": ctx["suggested_action"],
                "rag_mode": self.mode,
            },
        }
