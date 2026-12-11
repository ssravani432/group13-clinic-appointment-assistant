"""Natural-language processing for clinic appointment requests."""

import re
from datetime import date, timedelta

SPECIALIZATIONS = [
    "Dermatology",
    "Cardiology",
    "General Medicine",
    "Pediatrics",
    "Orthopedics"
]
_SPECIALIZATION_ALIASES = {
    "cardio": "Cardiology",
    "cardiologist": "Cardiology",
}


def extract_bare_patient_name(message):
    """Return a safe title-cased name when the message contains only a name."""
    if not isinstance(message, str):
        return None

    text = " ".join(message.strip().split())
    if not text or len(text) > 50:
        return None

    words = text.split()
    if not 1 <= len(words) <= 4:
        return None

    if not re.fullmatch(
        r"[A-Za-z][A-Za-z'.-]*(?:\s+[A-Za-z][A-Za-z'.-]*){0,3}",
        text,
    ):
        return None

    lowered = text.lower()
    if detect_intent(text) != "unknown" or lowered in {
        "yes",
        "no",
        "confirm",
        "today",
        "tomorrow",
    }:
        return None

    return text.title()


def detect_intent(message):
    """Classify a user message as a supported appointment or chat intent. Either book or search for appointment. """
    text = " ".join(message.lower().split())

    # Check specific intents first (before general "book")
    if any(word in text for word in
           ["cancel", "cancellation"]):
        return "cancel"

    if any(word in text for word in
           ["reschedule", "change appointment"]):
        return "reschedule"

    # Then check general booking intent
    if any(word in text for word in
           ["book", "appointment", "schedule"]):
        return "book"

    if any(word in text for word in
           ["doctor", "specialist", "available doctors"]):
        return "search"

    if re.fullmatch(
        r"(?:thank(?:\s+you)?|thanks|bye|goodbye)(?:[!.,?])?",
        text,
    ):
        return "farewell"

    if re.fullmatch(
        r"(?:hi|hello|hey)(?:\s+there)?|good\s+(?:morning|afternoon|evening)",
        text.strip().rstrip("!.,?"),
    ):
        return "greeting"

    return "unknown"


def extract_details(message):
    """Extract specialty, date, time, and patient name from a message."""
    text = message.lower()
    details = {}

    # Extract specialization
    for specialization in SPECIALIZATIONS:
        if specialization.lower() in text:
            details["specialization"] = specialization

    if "specialization" not in details:
        for alias, specialization in _SPECIALIZATION_ALIASES.items():
            if re.search(rf"\b{alias}\b", text):
                details["specialization"] = specialization
                break

    # Extract date
    if "tomorrow" in text:
        details["date"] = str(date.today() + timedelta(days=1))

    elif "today" in text:
        details["date"] = str(date.today())

    else:
        date_match = re.search(r"\b\d{4}-\d{2}-\d{2}\b", text)
        if date_match:
            details["date"] = date_match.group()

    # Extract time
    time_match = re.search(
        r"\b(0?[1-9]|1[0-2])(?::([0-5]\d))?\s*(am|pm)\b",
        text
    )

    if time_match:
        hour = int(time_match.group(1))
        minute = int(time_match.group(2) or 0)
        period = time_match.group(3).upper()

        details["time"] = (
            f"{hour:02d}:{minute:02d} {period}"
        )

    # Extract patient name
    name_match = re.search(
        r"(?:my name is|i am|i'm)\s+([a-z]+(?:\s+[a-z]+)?)",
        message,
        re.IGNORECASE,
    )

    if name_match:
        details["patient_name"] = name_match.group(1).title()

    return details
