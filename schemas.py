"""Pydantic request and response schemas for Hospital Assistance API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    patient_id: str = Field(..., min_length=1, max_length=100)
    session_id: str = Field(..., min_length=1, max_length=100)
    message: str = Field(..., min_length=1, max_length=2000)
    language: str = Field(default="en", pattern="^(en|ta|hi)$")
    response_style: str = Field(default="balanced", pattern="^(concise|balanced|detailed)$")
    attachment_name: str = Field(default="", max_length=120)
    attachment_text: str = Field(default="", max_length=4000)
    regenerate: bool = Field(default=False)


class CreateSessionRequest(BaseModel):
    patient_id: str = Field(..., min_length=1, max_length=100)
    title: str = Field(default="New Consultation", max_length=100)


class RenameSessionRequest(BaseModel):
    patient_id: str = Field(..., min_length=1, max_length=100)
    title: str = Field(..., min_length=1, max_length=100)


class MessageFeedbackRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=100)
    rating: str = Field(..., pattern="^(up|down)$")


class MemoryUpsertRequest(BaseModel):
    patient_id: str = Field(..., min_length=1, max_length=100)
    category: str = Field(default="explicit_note", min_length=1, max_length=50)
    fact_key: str = Field(..., min_length=1, max_length=80)
    fact_value: str = Field(..., min_length=1, max_length=300)


class AppointmentCreateRequest(BaseModel):
    patient_id: str = Field(..., min_length=1, max_length=100)
    patient_name: str = Field(..., min_length=2, max_length=120)
    phone: str = Field(..., min_length=5, max_length=40)
    email: str = Field(default="", max_length=120)
    department_id: str = Field(..., min_length=1, max_length=60)
    doctor_id: str = Field(default="", max_length=60)
    preferred_date: str = Field(..., min_length=4, max_length=30)
    preferred_time_slot: str = Field(..., min_length=2, max_length=40)
    visit_type: str = Field(default="In-Person Consultation", max_length=60)
    insurance_provider: str = Field(default="", max_length=80)
    notes: str = Field(default="", max_length=500)
