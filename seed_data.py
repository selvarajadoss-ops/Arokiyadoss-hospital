"""Rich hospital dataset and knowledge base seeder for ArokiyaDoss Hospital."""

from __future__ import annotations

from backend.database import HospitalDatabase
from backend.formatting import format_inr

DEPARTMENTS = [
    {
        "id": "cardiology",
        "name": "Cardiology & Heart Care",
        "category": "Specialty Medicine",
        "floor_wing": "3rd Floor, East Wing (Pavilion B)",
        "phone_ext": "Ext. 3100 (Direct: 555-019-3100)",
        "head_doctor": "Dr. Elena Vance, MD, FACC",
        "operating_hours": "Mon–Sat: 8:00 AM – 6:00 PM | 24/7 Cardiac Cath Lab",
        "description": "Comprehensive cardiovascular care including non-invasive diagnostics, interventional cardiology, arrhythmia management, and cardiac rehabilitation.",
        "key_services": [
            "12-Lead ECG & Holter Monitoring",
            "2D/3D Echocardiography & Stress Testing",
            "Coronary Angiography & Stenting",
            "Pacemaker & ICD Implantation",
            "Heart Failure & Lipid Clinic",
        ],
    },
    {
        "id": "neurology",
        "name": "Neurology & Stroke Center",
        "category": "Specialty Medicine",
        "floor_wing": "4th Floor, North Wing",
        "phone_ext": "Ext. 4100 (Direct: 555-019-4100)",
        "head_doctor": "Dr. Marcus Chen, MD, PhD",
        "operating_hours": "Mon–Fri: 8:30 AM – 5:30 PM | Sat: 9:00 AM – 1:00 PM | 24/7 Stroke Unit",
        "description": "Primary Stroke Center offering rapid clot-retrieval care, epilepsy monitoring, movement disorder clinics, and migraine management.",
        "key_services": [
            "24/7 Acute Stroke Thrombectomy Team",
            "Video EEG & Epilepsy Monitoring Unit",
            "EMG & Nerve Conduction Studies",
            "Memory & Neurocognitive Clinic",
            "Migraine & Headache Infusion Therapy",
        ],
    },
    {
        "id": "orthopedics",
        "name": "Orthopedics & Joint Replacement",
        "category": "Surgical & Musculoskeletal",
        "floor_wing": "2nd Floor, West Wing",
        "phone_ext": "Ext. 2200 (Direct: 555-019-2200)",
        "head_doctor": "Dr. Vikram Patel, MD, FAAOS",
        "operating_hours": "Mon–Sat: 8:00 AM – 6:00 PM",
        "description": "Specialized care for bone fractures, sports injuries, spine disorders, and robotic-assisted knee and hip replacement surgery.",
        "key_services": [
            "Robotic Total Knee & Hip Replacement",
            "Arthroscopic Sports Injury Repair",
            "Spine & Disc Microsurgery",
            "Fracture & Trauma Casting Clinic",
            "Integrated Sports Physiotherapy",
        ],
    },
    {
        "id": "pediatrics",
        "name": "Pediatrics & Neonatology",
        "category": "Family & Child Health",
        "floor_wing": "2nd Floor, South Wing (Rainbow Pavilion)",
        "phone_ext": "Ext. 2400 (Direct: 555-019-2400)",
        "head_doctor": "Dr. Priya Nair, MD, FAAP",
        "operating_hours": "Mon–Sun: 8:00 AM – 8:00 PM | 24/7 Level-III NICU",
        "description": "Compassionate primary and subspecialty care for newborns, infants, children, and adolescents, including immunization and developmental screening.",
        "key_services": [
            "Well-Child Checkups & Immunizations",
            "Level-III Neonatal Intensive Care (NICU)",
            "Pediatric Asthma & Allergy Clinic",
            "Child Growth & Developmental Assessments",
            "Same-Day Sick Child Walk-In Slots",
        ],
    },
    {
        "id": "oncology",
        "name": "Oncology & Infusion Center",
        "category": "Specialty Medicine",
        "floor_wing": "5th Floor, East Wing",
        "phone_ext": "Ext. 5100 (Direct: 555-019-5100)",
        "head_doctor": "Dr. Sofia Morales, MD",
        "operating_hours": "Mon–Fri: 7:30 AM – 6:00 PM | Sat Infusion: 8:00 AM – 2:00 PM",
        "description": "Multidisciplinary cancer care combining medical oncology, targeted immunotherapy, precision radiation therapy, and oncology nurse navigation.",
        "key_services": [
            "Private Chemotherapy & Immunotherapy Bays",
            "Precision Linear Accelerator Radiation",
            "Genetic Counseling & Tumor Board Reviews",
            "Oncology Nutrition & Pain Management",
            "Financial & Insurance Navigation",
        ],
    },
    {
        "id": "obgyn",
        "name": "Obstetrics, Gynecology & Maternity",
        "category": "Women's Health",
        "floor_wing": "3rd Floor, South Wing",
        "phone_ext": "Ext. 3400 (Direct: 555-019-3400)",
        "head_doctor": "Dr. Amara Okafor, MD, FACOG",
        "operating_hours": "Mon–Sat: 8:00 AM – 6:00 PM | 24/7 Labor & Delivery",
        "description": "Full-spectrum women's health services from prenatal care and private birthing suites to minimally invasive gynecologic surgery.",
        "key_services": [
            "Private Family-Centered Birthing Suites",
            "High-Risk Pregnancy & Maternal-Fetal Care",
            "3D/4D Prenatal Ultrasound",
            "Laparoscopic Gynecologic Surgery",
            "Lactation Support & Postpartum Care",
        ],
    },
    {
        "id": "emergency",
        "name": "Emergency & Trauma Center",
        "category": "Critical & Urgent Care",
        "floor_wing": "Ground Floor, Main Ambulance Entrance (Gate 1)",
        "phone_ext": "Ext. 9110 (Emergency Direct: 555-019-9111)",
        "head_doctor": "Dr. Daniel Brooks, MD, FACEP",
        "operating_hours": "Open 24 Hours / 7 Days a Week (365 Days)",
        "description": "Level-I Trauma and Emergency Department equipped with rapid triage bays, dedicated pediatric emergency zone, trauma resuscitation rooms, and rooftop helipad.",
        "key_services": [
            "24/7 Level-I Trauma & Resuscitation",
            "Dedicated Fast-Track Minor Injury Bay",
            "Chest Pain & Acute Stroke Rapid Response",
            "24/7 Bedside Ultrasound, CT & Lab Access",
            "Advanced Life Support Ambulance Fleet",
        ],
    },
    {
        "id": "general_medicine",
        "name": "General & Internal Medicine",
        "category": "Primary & Preventive Care",
        "floor_wing": "1st Floor, Central Wing",
        "phone_ext": "Ext. 1100 (Direct: 555-019-1100)",
        "head_doctor": "Dr. Hannah Lindqvist, MD",
        "operating_hours": "Mon–Sat: 7:30 AM – 7:00 PM | Sun: 9:00 AM – 2:00 PM",
        "description": "Primary care, chronic disease management (diabetes, hypertension, thyroid), annual preventive health checkups, and pre-operative clearances.",
        "key_services": [
            "Executive & Preventive Health Checkups",
            "Diabetes & Hypertension Management",
            "Pre-Surgical Medical Clearance",
            "Travel Vaccines & Adult Immunizations",
            "Telemedicine Follow-Up Visits",
        ],
    },
]

DOCTORS = [
    {
        "id": "doc-vance",
        "name": "Dr. Elena Vance",
        "department_id": "cardiology",
        "specialty": "Interventional & Preventive Cardiology",
        "qualifications": "MD, FACC (Johns Hopkins Fellowship)",
        "experience_years": 16,
        "consultation_days": "Mon, Tue, Thu, Fri",
        "consultation_hours": "9:00 AM – 3:30 PM",
        "room_number": "Room 304, 3rd Floor East",
        "languages": ["English", "Spanish"],
        "consultation_fee": 14940,
        "bio": "Specializes in complex coronary interventions, hypertension, and preventive heart risk screening for adults.",
    },
    {
        "id": "doc-kapoor",
        "name": "Dr. Arjun Kapoor",
        "department_id": "cardiology",
        "specialty": "Electrophysiology & Arrhythmia",
        "qualifications": "MD, FHRS",
        "experience_years": 12,
        "consultation_days": "Mon, Wed, Sat",
        "consultation_hours": "10:00 AM – 5:00 PM",
        "room_number": "Room 308, 3rd Floor East",
        "languages": ["English", "Hindi", "Tamil"],
        "consultation_fee": 14525,
        "bio": "Focuses on atrial fibrillation ablation, Holter interpretation, and pacemaker/ICD device management.",
    },
    {
        "id": "doc-chen",
        "name": "Dr. Marcus Chen",
        "department_id": "neurology",
        "specialty": "Vascular Neurology & Stroke",
        "qualifications": "MD, PhD, FAAN",
        "experience_years": 15,
        "consultation_days": "Mon, Tue, Wed, Fri",
        "consultation_hours": "9:00 AM – 4:00 PM",
        "room_number": "Room 402, 4th Floor North",
        "languages": ["English", "Mandarin"],
        "consultation_fee": 15355,
        "bio": "Leads the Primary Stroke Center and treats TIA, carotid stenosis, and post-stroke neurorehabilitation.",
    },
    {
        "id": "doc-alvarez",
        "name": "Dr. Lucia Alvarez",
        "department_id": "neurology",
        "specialty": "Epilepsy & Headache Medicine",
        "qualifications": "MD, Board Certified in Clinical Neurophysiology",
        "experience_years": 10,
        "consultation_days": "Tue, Thu, Sat",
        "consultation_hours": "11:00 AM – 5:30 PM",
        "room_number": "Room 407, 4th Floor North",
        "languages": ["English", "Spanish"],
        "consultation_fee": 13695,
        "bio": "Treats refractory migraines, seizure disorders, and peripheral neuropathy with personalized care plans.",
    },
    {
        "id": "doc-patel",
        "name": "Dr. Vikram Patel",
        "department_id": "orthopedics",
        "specialty": "Robotic Joint Replacement & Knee Surgery",
        "qualifications": "MD, FAAOS",
        "experience_years": 18,
        "consultation_days": "Mon, Wed, Thu, Fri",
        "consultation_hours": "8:30 AM – 3:00 PM",
        "room_number": "Room 210, 2nd Floor West",
        "languages": ["English", "Hindi", "Gujarati"],
        "consultation_fee": 14110,
        "bio": "Performs minimally invasive and robotic-assisted knee and hip arthroplasty with rapid recovery protocols.",
    },
    {
        "id": "doc-miller",
        "name": "Dr. Claire Miller",
        "department_id": "orthopedics",
        "specialty": "Sports Medicine & Spine Care",
        "qualifications": "MD, CAQ Sports Medicine",
        "experience_years": 11,
        "consultation_days": "Tue, Thu, Sat",
        "consultation_hours": "10:00 AM – 6:00 PM",
        "room_number": "Room 214, 2nd Floor West",
        "languages": ["English", "French"],
        "consultation_fee": 13280,
        "bio": "Cares for ACL/rotator cuff injuries, tendinitis, and non-surgical spine rehabilitation.",
    },
    {
        "id": "doc-nair",
        "name": "Dr. Priya Nair",
        "department_id": "pediatrics",
        "specialty": "General Pediatrics & Neonatology",
        "qualifications": "MD, FAAP",
        "experience_years": 14,
        "consultation_days": "Mon, Tue, Wed, Fri, Sat",
        "consultation_hours": "9:00 AM – 4:30 PM",
        "room_number": "Room 230, 2nd Floor South",
        "languages": ["English", "Tamil", "Malayalam", "Hindi"],
        "consultation_fee": 10790,
        "bio": "Provides newborn wellness care, childhood vaccination guidance, and pediatric respiratory management.",
    },
    {
        "id": "doc-wright",
        "name": "Dr. Samuel Wright",
        "department_id": "pediatrics",
        "specialty": "Pediatric Allergy & Asthma",
        "qualifications": "MD, FAAAAI",
        "experience_years": 9,
        "consultation_days": "Tue, Thu, Sun",
        "consultation_hours": "10:00 AM – 5:00 PM",
        "room_number": "Room 234, 2nd Floor South",
        "languages": ["English"],
        "consultation_fee": 11620,
        "bio": "Specializes in childhood asthma action plans, food allergy testing, and eczema management.",
    },
    {
        "id": "doc-morales",
        "name": "Dr. Sofia Morales",
        "department_id": "oncology",
        "specialty": "Medical Oncology & Immunotherapy",
        "qualifications": "MD, FASCO",
        "experience_years": 17,
        "consultation_days": "Mon, Tue, Thu, Fri",
        "consultation_hours": "8:30 AM – 4:00 PM",
        "room_number": "Room 505, 5th Floor East",
        "languages": ["English", "Spanish"],
        "consultation_fee": 16185,
        "bio": "Leads personalized precision oncology trials, targeted biologics, and multidisciplinary tumor board care.",
    },
    {
        "id": "doc-okafor",
        "name": "Dr. Amara Okafor",
        "department_id": "obgyn",
        "specialty": "Obstetrics & High-Risk Pregnancy",
        "qualifications": "MD, FACOG",
        "experience_years": 13,
        "consultation_days": "Mon, Wed, Thu, Sat",
        "consultation_hours": "9:00 AM – 4:00 PM",
        "room_number": "Room 332, 3rd Floor South",
        "languages": ["English"],
        "consultation_fee": 12865,
        "bio": "Provides prenatal care, VBAC support, high-risk maternal management, and minimally invasive gynecology.",
    },
    {
        "id": "doc-brooks",
        "name": "Dr. Daniel Brooks",
        "department_id": "emergency",
        "specialty": "Emergency & Trauma Medicine",
        "qualifications": "MD, FACEP",
        "experience_years": 14,
        "consultation_days": "Rotating 24/7 Emergency Shifts",
        "consultation_hours": "24/7 Emergency Coverage",
        "room_number": "Emergency Bay 1, Ground Floor",
        "languages": ["English"],
        "consultation_fee": 16600,
        "bio": "Medical Director of the Level-I Trauma Center overseeing rapid acute triage and resuscitation.",
    },
    {
        "id": "doc-lindqvist",
        "name": "Dr. Hannah Lindqvist",
        "department_id": "general_medicine",
        "specialty": "Internal Medicine & Preventive Health",
        "qualifications": "MD, FACP",
        "experience_years": 13,
        "consultation_days": "Mon–Fri",
        "consultation_hours": "8:00 AM – 4:30 PM",
        "room_number": "Room 106, 1st Floor Central",
        "languages": ["English", "Swedish"],
        "consultation_fee": 9960,
        "bio": "Focuses on preventive checkups, metabolic health, chronic hypertension/diabetes care, and telemedicine.",
    },
    {
        "id": "doc-kim",
        "name": "Dr. David Kim",
        "department_id": "general_medicine",
        "specialty": "Evening Primary Care & Urgent Consults",
        "qualifications": "MD",
        "experience_years": 8,
        "consultation_days": "Wed–Sun",
        "consultation_hours": "1:00 PM – 7:00 PM",
        "room_number": "Room 109, 1st Floor Central",
        "languages": ["English", "Korean"],
        "consultation_fee": 9545,
        "bio": "Offers afternoon and weekend primary care, travel vaccinations, and same-day sick visits.",
    },
]

KNOWLEDGE_DOCUMENTS = [
    {
        "id": "kb-appointments",
        "title": "Appointment Booking, Check-In & Cancellation Procedures",
        "category": "appointments",
        "source": "Patient Access & Scheduling Policy v4.2",
        "content": (
            "## How to Book an Appointment\n"
            "Patients can schedule outpatient appointments at ArokiyaDoss Hospital in three ways:\n"
            "1. Online via the Patient Assistance Portal (Appointment Inquiry form or AI Assistant).\n"
            "2. By calling Central Scheduling at (555) 019-2000, Monday–Saturday 7:00 AM – 7:00 PM.\n"
            "3. In person at the Main Lobby Registration Desk (1st Floor Central).\n\n"
            "## Same-Day & Walk-In Appointments\n"
            "General & Internal Medicine and Pediatrics reserve daily same-day sick slots starting at 8:00 AM. "
            "For urgent symptoms that are not life-threatening, Fast-Track Urgent Care is open 7:00 AM – 10:00 PM. "
            "For chest pain, stroke signs, severe bleeding, or breathing difficulty, go directly to the 24/7 Emergency Center (Gate 1).\n\n"
            "## Referral Requirements\n"
            "Self-referral is accepted for General Medicine, Pediatrics, OB/GYN, and Orthopedics. "
            "Some HMO insurance plans require a Primary Care Physician (PCP) referral before seeing Cardiology, Neurology, or Oncology specialists; our scheduling desk verifies this 48 hours prior.\n\n"
            "## What to Bring & Check-In\n"
            "Arrive 15 minutes before scheduled follow-ups and 25 minutes early for first-time visits. "
            "Bring: (1) Government-issued photo ID, (2) Insurance card or employer authorization letter, "
            "(3) Current medication list, and (4) Prior lab reports, X-rays, or MRI/CT CDs from outside clinics.\n\n"
            "## Rescheduling & Cancellation Policy\n"
            "Please reschedule or cancel at least 24 hours in advance by phone or through the portal to avoid a ₹2,075 late-cancellation fee. "
            "Late arrivals exceeding 20 minutes may be offered the next available slot the same day or rescheduled."
        ),
    },
    {
        "id": "kb-visiting-hours",
        "title": "Hospital Visiting Hours, Badges & Guest Guidelines",
        "category": "visiting_hours",
        "source": "Guest Relations & Infection Control Manual",
        "content": (
            "## Standard Inpatient Ward Visiting Hours\n"
            "General medical and surgical wards welcome visitors daily from 10:00 AM to 8:00 PM. "
            "Up to 2 visitors per patient are permitted at the bedside at one time to support patient rest.\n\n"
            "## Intensive Care Unit (ICU) & Cardiac Care Unit (CCU)\n"
            "ICU and CCU visiting windows are 11:00 AM – 12:30 PM and 5:00 PM – 6:30 PM daily. "
            "Visits are limited to 2 immediate family members (aged 14+) for 15–20 minutes per window. "
            "During active rounds or sterile procedures, staff may ask guests to wait in the 3rd Floor Family Lounge.\n\n"
            "## Maternity, Labor & Delivery, and NICU\n"
            "Labor & Delivery allows 1 primary birth partner 24/7 plus 1 designated support person. "
            "Postpartum Maternity suites allow visitors 9:00 AM – 8:30 PM. "
            "Parents/guardians have 24/7 access to the Level-III NICU; grandparents and siblings (12+) may visit 2:00 PM – 6:00 PM with nurse clearance.\n\n"
            "## Pediatric Ward\n"
            "One parent or legal guardian may stay overnight 24/7 in a sleeper chair. Additional daytime visitors are welcome 10:00 AM – 7:30 PM.\n\n"
            "## Emergency Department\n"
            "One adult companion may accompany each patient in Emergency treatment bays (two parents for pediatric patients).\n\n"
            "## Visitor Check-In & Health Rules\n"
            "All visitors must check in at the Main Lobby Security Desk with photo ID to receive a dated visitor badge. "
            "Hand sanitization is mandatory upon room entry. Guests with fever, cough, or contagious symptoms are asked not to visit; "
            "free virtual video-visit tablets are available at every nursing station. Fresh flowers are prohibited in ICU, NICU, and Oncology wards."
        ),
    },
    {
        "id": "kb-facilities",
        "title": "Hospital Facilities, Diagnostics, Pharmacy & Amenities",
        "category": "facilities",
        "source": "Campus Directory & Facilities Guide",
        "content": (
            "## 24/7 Pharmacy\n"
            "Located on the Ground Floor near the Main Lobby (Ext. 1050). Open 24 hours a day, 7 days a week for discharge prescriptions, "
            "emergency medications, compounding, and bedside prescription delivery before discharge.\n\n"
            "## Diagnostic Imaging & Radiology Center\n"
            "Located on the 1st Floor, West Corridor (Ext. 1400). Equipped with 3-Tesla MRI, 128-slice low-dose CT scanner, "
            "digital X-ray, 4D ultrasound, mammography, and DEXA bone density scanning. Open Mon–Sat 6:30 AM – 9:00 PM; 24/7 for Emergency and Inpatients.\n\n"
            "## Clinical Laboratory & Blood Bank\n"
            "CAP-accredited laboratory on the 1st Floor, East Corridor (Ext. 1450). Outpatient blood draw walk-in hours: "
            "Mon–Sat 6:30 AM – 6:00 PM, Sun 8:00 AM – 1:00 PM. Routine CBC/metabolic results post to the patient portal within 4–6 hours.\n\n"
            "## Parking, Valet & Accessibility\n"
            "Multi-level Covered Parking Garage (Entrance B) offers 30 minutes free, ₹332/hour, or ₹1,162 daily max; validated discounted rates (₹498/day) apply for oncology infusion and ICU families. "
            "Complimentary valet parking is available at the Main Entrance Mon–Fri 7:00 AM – 6:00 PM. "
            "Wheelchairs, electric mobility scooters, elevators, tactile Braille signage, and ASL video-interpreters are available free of charge at Gate 1 and the Main Lobby.\n\n"
            "## Dining, Wi-Fi & Comfort Amenities\n"
            "The Atrium Café & Nutrition Lounge (Ground Floor) serves hot meals, heart-healthy, vegan, halal, and gluten-free options daily 6:30 AM – 9:00 PM; "
            "24/7 healthy vending and coffee kiosks are near Emergency and ICU waiting lounges. "
            "Free high-speed guest Wi-Fi ('Arokiya-Guest', no password required), an Interfaith Prayer & Meditation Chapel (2nd Floor Central), "
            "ATM banking (Main Lobby), and an inpatient family quiet lounge (3rd Floor) are open daily."
        ),
    },
    {
        "id": "kb-billing-insurance",
        "title": "Billing Procedures, Insurance Plans & Financial Assistance",
        "category": "billing",
        "source": "Patient Financial Services Handbook",
        "content": (
            "## Accepted Insurance Plans\n"
            "ArokiyaDoss Hospital is in-network with BlueCross BlueShield, Aetna, UnitedHealthcare, Cigna, Humana, "
            "Medicare (Parts A & B and Advantage plans), Medicaid, and TRICARE. Please call Financial Services (Ext. 1800) to confirm specific employer plan tiers.\n\n"
            "## Cashless & Pre-Authorization Process\n"
            "For planned surgeries, MRI/CT imaging, and inpatient admissions, our Insurance Desk submits pre-authorization requests 3–5 business days in advance. "
            "Bring your insurance card and photo ID at registration; verified in-network patients receive cashless billing with only copays or deductibles collected.\n\n"
            "## Self-Pay Estimates & Deposits\n"
            "Uninsured or self-pay patients receive a written Good Faith Cost Estimate before any scheduled procedure and an automatic 30% prompt-pay discount on standard hospital charges. "
            "Outpatient visits collect the consultation fee or copay at check-in; inpatient admissions require an initial refundable deposit based on the estimated stay.\n\n"
            "## Itemized Statements & Payment Methods\n"
            "Itemized bills are issued within 5 business days of discharge (or after insurance adjudication) via the online portal and mail. "
            "Accepted payment methods: Visa, Mastercard, American Express, Debit Cards, HSA/FSA cards, ACH bank transfer, Apple Pay, and cashier's check.\n\n"
            "## Payment Plans, Financial Assistance & Billing Support\n"
            "We offer 0% APR monthly payment plans up to 18 months for balances over ₹20,750. "
            "Patients facing financial hardship may apply for our Charity Care / Financial Assistance Program (sliding-scale discounts up to 100% based on household income). "
            "Billing questions, itemized audit requests, or insurance appeal support are handled Mon–Fri 8:00 AM – 6:00 PM at (555) 019-1800 or billing@arokiyadosshospital.org. "
            "Overpayment refunds are processed back to the original payment method within 10–14 business days."
        ),
    },
    {
        "id": "kb-hospital-services",
        "title": "Hospital Services, Health Checkups, Telemedicine & Medical Records",
        "category": "services",
        "source": "Clinical & Support Services Directory",
        "content": (
            "## Preventive Health Checkup Packages\n"
            "1. Essential Wellness Checkup (₹12,367): CBC, fasting glucose, lipid profile, liver & kidney panel, urinalysis, and Internal Medicine review.\n"
            "2. Comprehensive Cardiac Screening (₹24,817): Everything in Essential plus ECG, 2D Echocardiogram, HbA1c, hs-CRP, and Cardiology consultation.\n"
            "3. Executive & Senior 60+ Checkup (₹33,117): Full metabolic/thyroid/vitamin D/B12 panels, chest X-ray, abdominal ultrasound, DEXA bone scan, and specialist review.\n"
            "Fasting (10–12 hours, water allowed) is required for morning health checkups starting at 7:00 AM.\n\n"
            "## Telemedicine & Virtual Care\n"
            "Video consultations are available Mon–Sat 8:00 AM – 8:00 PM for General Medicine, Pediatrics follow-ups, Neurology medication reviews, and Cardiology check-ins. "
            "Digital prescriptions are sent straight to the hospital's 24/7 pharmacy or your local pharmacy.\n\n"
            "## Home Healthcare & Sample Collection\n"
            "Home blood sample collection runs daily 6:30 AM – 11:00 AM within a 15-mile radius (₹1,245 convenience fee, waived for seniors 70+ and oncology patients). "
            "Post-surgical home nursing, wound care, and mobile physiotherapy can be scheduled through Care Coordination (Ext. 1650).\n\n"
            "## Outpatient Surgery & Rehabilitation\n"
            "Our Ambulatory Surgery Center (2nd Floor North) handles same-day laparoscopic, orthopedic arthroscopy, cataract, and minor ENT procedures. "
            "Physical Therapy, Occupational Therapy, and Cardiac Rehab gyms operate Mon–Sat 7:00 AM – 7:00 PM.\n\n"
            "## Medical Records (HIPAA) & International Patient Desk\n"
            "Patients can download lab results, imaging summaries, and discharge summaries free via the Patient Portal, "
            "or request certified copies from Medical Records (1st Floor, Ext. 1700) within 48 hours. "
            "Our International Patient Desk assists with medical visas, airport transfers, and multilingual interpreters (18+ languages including English, Tamil, Hindi, Spanish, and Mandarin)."
        ),
    },
]


def seed_hospital_database(db: HospitalDatabase) -> None:
    """Idempotently populate departments, doctors, and knowledge base documents."""
    for dept in DEPARTMENTS:
        db.upsert_department(dept)

    for doc in DOCTORS:
        db.upsert_doctor(doc)

    for kb in KNOWLEDGE_DOCUMENTS:
        db.upsert_knowledge_document(kb)

    # Also materialize structured directory documents into knowledge_documents
    # so RAG retrieval naturally covers every department & doctor record cleanly.
    dept_lines = ["# Hospital Departments Directory\n"]
    for d in DEPARTMENTS:
        services = ", ".join(d["key_services"])
        dept_lines.append(
            f"## {d['name']} ({d['category']})\n"
            f"- Location: {d['floor_wing']}\n"
            f"- Phone: {d['phone_ext']}\n"
            f"- Department Head: {d['head_doctor']}\n"
            f"- Hours: {d['operating_hours']}\n"
            f"- Overview: {d['description']}\n"
            f"- Key Services: {services}\n"
        )
    db.upsert_knowledge_document(
        {
            "id": "kb-departments-directory",
            "title": "Hospital Departments, Locations & Contact Directory",
            "category": "departments",
            "source": "Live Hospital Departments Database",
            "content": "\n".join(dept_lines),
        }
    )

    doc_lines = ["# Hospital Doctors & Consultation Schedules\n"]
    dept_map = {d["id"]: d["name"] for d in DEPARTMENTS}
    for doc in DOCTORS:
        langs = ", ".join(doc["languages"])
        doc_lines.append(
            f"## {doc['name']} — {doc['specialty']}\n"
            f"- Department: {dept_map.get(doc['department_id'], doc['department_id'])}\n"
            f"- Qualifications: {doc['qualifications']} ({doc['experience_years']} years experience)\n"
            f"- Schedule: {doc['consultation_days']}, {doc['consultation_hours']}\n"
            f"- Consultation Room: {doc['room_number']}\n"
            f"- Languages Spoken: {langs}\n"
            f"- Consultation Fee: {format_inr(doc['consultation_fee'])}\n"
            f"- Profile: {doc['bio']}\n"
        )
    db.upsert_knowledge_document(
        {
            "id": "kb-doctors-directory",
            "title": "Hospital Doctors, Specialties, Schedules & Fees",
            "category": "doctors",
            "source": "Live Hospital Physician Roster",
            "content": "\n".join(doc_lines),
        }
    )
