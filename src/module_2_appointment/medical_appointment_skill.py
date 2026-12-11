"""Skill for provider lookup and demonstration appointment scheduling."""

from src.module_2_appointment.dialogue_manager import respond
from src.module_2_appointment.nlp import detect_intent


class MedicalAppointmentSkill:
    """Route appointment and doctor-directory turns to the dialogue manager for multi turn conversations."""

    def handle(self, message, conversation_state):
        """Route supported appointment turns to the dialogue manager."""
        intent = detect_intent(message)
        
        if (
            conversation_state["booking_status"] != "idle"
            or intent in {"book", "cancel", "reschedule", "greeting", "search"}
        ):
            return respond(message, conversation_state)
        return None

    def handle_greeting(self, message, conversation_state):
        """Return the welcome message for a greeting in any chat mode."""
        if detect_intent(message) == "greeting":
            return respond(message, conversation_state)
        return None

    def handle_conversation_signal(self, message, conversation_state):
        """Return a welcome or farewell response for a conversation signal."""
        if detect_intent(message) in {"greeting", "farewell"}:
            return respond(message, conversation_state)
        return None
