"""Streamlit interface for the clinic appointment assistant."""

import os
import sys
import threading
from datetime import date, timedelta
from pathlib import Path

import requests
import streamlit as st
from streamlit.components.v1 import html as streamlit_html

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.module_2_appointment.medical_appointment_skill import (
    MedicalAppointmentSkill,
)
from src.module_2_appointment.database import initialize_database
from src.module_2_appointment.dialogue_manager import (
    WELCOME_MESSAGE,
    new_conversation_state,
)
from src.module_1_ui_safety.guardrails import (
    medical_advice_response,
    safety_response,
    validate_user_message,
)
from src.module_3_knowledge_rag.medical_faq_skill import MedicalFAQSkill
from src.module_3_knowledge_rag.ragservice import RAGService, RAGServiceError

st.set_page_config(
    page_title="Community Clinic | Patient Services",
    page_icon="🏥",
)

initialize_database()


def position_chat_caret_at_start():
    """Move the chat-input caret to the beginning after a click."""
    streamlit_html(
        """
        <script>
        (function () {
            const parentWindow = window.parent;
            const parentDocument = parentWindow.document;

            if (parentWindow.__clinicCaretStartBound) {
                return;
            }

            parentWindow.__clinicCaretStartBound = true;
            parentDocument.addEventListener(
                "pointerdown",
                function (event) {
                    const textarea = event.target.closest(
                        '[data-testid="stChatInputTextArea"]'
                    );
                    if (!textarea) {
                        return;
                    }

                    parentWindow.setTimeout(function () {
                        textarea.focus();
                        textarea.setSelectionRange(0, 0);
                    }, 0);
                },
                true
            );
        })();
        </script>
        """,
        height=0,
    )


position_chat_caret_at_start()

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: #f5f8fc;
    }
    [data-testid="stHeader"] {
        background: rgba(245, 248, 252, 0.95);
    }
    [data-testid="stChatMessage"] {
        border: 1px solid #e7edf5;
        border-radius: 14px;
        background: #ffffff;
        box-shadow: 0 2px 8px rgba(32, 74, 117, 0.04);
        padding: 12px 16px;
    }
    [data-testid="stChatInput"] {
        width: 100%;
        border: 2px solid #4f7fa5;
        border-radius: 14px;
        background: #ffffff;
        box-shadow: 0 2px 8px rgba(32, 74, 117, 0.10);
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: #245f91;
        box-shadow: 0 0 0 3px rgba(36, 95, 145, 0.18);
    }
    [data-testid="stBottomBlockContainer"] {
        width: 100%;
        max-width: 980px;
        margin: 0 auto;
        padding-left: 16px;
        padding-right: 16px;
        box-sizing: border-box;
    }
    .block-container {
        max-width: 980px;
        padding-top: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# Bump this when the cached RAG service API changes.
RAG_SERVICE_CACHE_VERSION = "faq-skill-llm-v4"


@st.cache_resource
def get_rag_service(cache_version):
    """Create and cache one RAG service instance for the app session."""
    return RAGService()


def initialize_rag_service():
    """Warm the cached RAG service once during application startup."""
    try:
        get_rag_service(RAG_SERVICE_CACHE_VERSION)
        st.session_state.rag_service_error = None
    except RAGServiceError as exc:
        st.session_state.rag_service_error = str(exc)


def warm_ollama_model():
    """Load a configured Ollama model asynchronously and keep it resident."""
    enable_llm = os.getenv("ENABLE_FAQ_LLM", "false").strip().lower()
    if enable_llm not in {"1", "true", "yes", "on"}:
        return

    ollama_url = os.getenv(
        "OLLAMA_BASE_URL",
        "http://localhost:11434",
    ).rstrip("/")
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
    keep_alive = os.getenv("OLLAMA_KEEP_ALIVE", "10m")

    try:
        requests.post(
            f"{ollama_url}/api/chat",
            json={
                "model": ollama_model,
                "messages": [
                    {
                        "role": "user",
                        "content": "Reply briefly with OK.",
                    }
                ],
                "stream": False,
                "keep_alive": keep_alive,
                "options": {
                    "temperature": 0.0,
                    "num_predict": 1,
                },
            },
            timeout=30,
        )
    except requests.RequestException:
        pass


def clinic_information_answer(question):
    """Return a grounded clinic answer or a safe unavailable response."""
    with st.spinner("Loading clinic knowledge..."):
        initialize_rag_service()

    if st.session_state.get("rag_service_error"):
        st.error(st.session_state.rag_service_error)
        return (
            "Clinic information is temporarily unavailable. "
            "Please try again shortly."
        )
    try:
        rag_service = get_rag_service(RAG_SERVICE_CACHE_VERSION)
        return MedicalFAQSkill(rag_service).handle(question)
    except RAGServiceError as exc:
        st.error(str(exc))
        return (
            "Clinic information is temporarily unavailable. "
            "Please try again shortly."
        )


threading.Thread(
    target=warm_ollama_model,
    daemon=True,
    name="warm-ollama-model",
).start()


def submit_chat_message(message, display_message=None):
    """Validate a chat turn, route it, and append the assistant response."""
    st.session_state.messages.append({
        "role": "user",
        "content": display_message or message,
    })
    response = validate_user_message(message)
    if response is None:
        response = medical_advice_response(message)
    if response is None:
        response = safety_response(message)
    if response is None:
        response = appointment_skill.handle_conversation_signal(
            message,
            st.session_state.conversation,
        )
    if response is None:
        if st.session_state.chat_mode == "clinic_information":
            response = clinic_information_answer(message)
        else:
            response = appointment_skill.handle(
                message,
                st.session_state.conversation,
            )
    if response is None:
        response = clinic_information_answer(message)
    st.session_state.messages.append({"role": "assistant", "content": response})


appointment_skill = MedicalAppointmentSkill()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": WELCOME_MESSAGE}
    ]
elif not st.session_state.messages:
    st.session_state.messages.append(
        {"role": "assistant", "content": WELCOME_MESSAGE}
    )
if "conversation" not in st.session_state:
    st.session_state.conversation = new_conversation_state()
if "options" not in st.session_state.conversation:
    st.session_state.conversation["options"] = []
if "chat_mode" not in st.session_state:
    if st.session_state.conversation["booking_status"] != "idle":
        st.session_state.chat_mode = "booking"
    elif any(
        message["role"] == "user"
        and message["content"] == "Clinic information"
        for message in st.session_state.messages
    ):
        st.session_state.chat_mode = "clinic_information"
    else:
        st.session_state.chat_mode = "menu"

st.title("Community Clinic")
st.caption(
    "Patient Services | Appointments and Clinic Information"
)
st.info(
    "**For your safety:** Please use this assistant for clinic information "
    "and appointment planning only. Do not share personal health information or request medical advice."
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if (
    st.session_state.chat_mode == "menu"
    and st.session_state.conversation["booking_status"] == "idle"
):
    booking_column, information_column = st.columns(2)
    with booking_column:
        start_booking = st.button(
            "Book an appointment",
            use_container_width=True,
        )
    with information_column:
        show_clinic_information = st.button(
            "Clinic information",
            use_container_width=True,
        )

    if start_booking:
        st.session_state.chat_mode = "booking"
        submit_chat_message(
            "Book an appointment",
            display_message="Book an appointment",
        )
        st.rerun()

    if show_clinic_information:
        st.session_state.chat_mode = "clinic_information"
        st.session_state.messages.append({
            "role": "user",
            "content": "Clinic information",
        })
        st.session_state.messages.append({
            "role": "assistant",
            "content": (
                "I can help with clinic hours, location, specialties, "
                "and appointment guidance. What would you like to know?"
            ),
        })
        st.rerun()

booking_options = st.session_state.conversation.get("options", [])
if booking_options:
    option_columns = st.columns(min(3, len(booking_options)))
    for index, option in enumerate(booking_options):
        with option_columns[index % len(option_columns)]:
            if st.button(option, key=f"booking-option-{index}-{option}"):
                submit_chat_message(option)
                st.rerun()

booking = st.session_state.conversation["booking"]
if (
    st.session_state.conversation["booking_status"] == "collecting"
    and booking.get("patient_name")
    and booking.get("specialization")
    and not booking.get("date")
):
    with st.form("appointment-date-form"):
        selected_date = st.date_input(
            "Preferred appointment date",
            value=date.today() + timedelta(days=1),
            min_value=date.today(),
        )
        submit_date = st.form_submit_button("Use this date")
    if submit_date:
        submit_chat_message(selected_date.isoformat())
        st.rerun()

user_input = st.chat_input(
    "Ask about clinic services or start an appointment request..."
)
if user_input:
    submit_chat_message(user_input)
    st.rerun()
