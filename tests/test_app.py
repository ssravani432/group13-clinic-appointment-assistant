"""Functional tests for dialogue management and PDF RAG behavior."""

import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import Mock

import fitz
import requests

from src.module_2_appointment import database
from src.module_2_appointment.medical_appointment_skill import (
    MedicalAppointmentSkill,
)
from src.module_3_knowledge_rag.medical_faq_skill import MedicalFAQSkill
from src.module_2_appointment.database import create_appointment, get_doctors
from src.module_2_appointment.dialogue_manager import (
    WELCOME_MESSAGE,
    new_conversation_state,
    respond,
)
from src.module_1_ui_safety.guardrails import (
    medical_advice_response,
    safety_response,
    validate_user_message,
)
from src.module_3_knowledge_rag.ragservice import RAGService, RAGServiceError

# Tests the dialogue manager's handling of doctor searches, appointment booking,
# user inputs, booking confirmations, cancellations, and conversation state.
class DialogueManagerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_db_path = database.DB_PATH
        database.DB_PATH = Path(self.temp_dir.name) / "clinic-test.db"
        database.initialize_database()
        self.state = new_conversation_state()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def _start_booking(self, time="10:00 AM"):
        appointment_date = date.today() + timedelta(days=1)
        response = respond(
            f"Book an appointment. My name is Asha, I need Cardiology "
            f"on {appointment_date.isoformat()} at {time}.",
            self.state,
        )
        self.assertIn("Reply **YES** to confirm", response)
        return appointment_date.isoformat()

    # Verify that doctor search returns only doctors matching the requested specialty.
    def test_search_doctors_by_specialization(self):
        response = respond("Show me Cardiology doctors", self.state)
        self.assertIn("Dr. Rahul Verma", response)
        self.assertNotIn("Dr. Ananya Sharma", response)

    # Verify that the booking flow collects patient name, specialty, date, and time over multiple messages.
    def test_booking_collects_missing_details_across_turns(self):
        self.assertEqual(
            "What name should we use for this appointment?",
            respond("Book an appointment", self.state),
        )
        self.assertEqual(
            "Which specialty do you need? Available specialties: "
            "Dermatology, Cardiology, General Medicine, Pediatrics, Orthopedics.",
            respond("My name is Kavya", self.state),
        )
        self.assertEqual(
            ["Dermatology", "Cardiology", "General Medicine", "Pediatrics", "Orthopedics"],
            self.state["options"],
        )
        self.assertEqual(
            "Please select or enter your preferred appointment date.",
            respond("Cardiology", self.state),
        )
        tomorrow = (date.today() + timedelta(days=1)).isoformat()
        self.assertEqual(
            "Available appointment times for Dr. Rahul Verma on "
            f"{tomorrow}: 10:00 AM, 11:00 AM, 02:00 PM, 03:30 PM. "
            "Please choose a time.",
            respond("tomorrow", self.state),
        )
        self.assertEqual(
            ["10:00 AM", "11:00 AM", "02:00 PM", "03:30 PM"],
            self.state["options"],
        )
        response = respond("02:00 PM", self.state)
        self.assertIn("**Patient:** Kavya", response)
        self.assertIn("**Specialty:** Cardiology", response)
        self.assertEqual([], self.state["options"])

    # Verify that booked time slots are excluded from the selected doctor's availability.
    def test_available_slots_are_shown_for_the_selected_doctor_and_date(self):
        appointment_date = (date.today() + timedelta(days=1)).isoformat()
        doctor_id = get_doctors("Cardiology")[0][0]
        create_appointment(
            "Existing Patient",
            doctor_id,
            appointment_date,
            "10:00 AM",
        )
        respond("Book an appointment", self.state)
        respond("My name is Kavya", self.state)
        respond("Cardiology", self.state)

        response = respond(appointment_date, self.state)

        self.assertIn(f"Available appointment times for Dr. Rahul Verma on {appointment_date}", response)
        self.assertNotIn("10:00 AM", response)
        self.assertIn("11:00 AM", response)
        self.assertNotIn("10:00 AM", self.state["options"])
        self.assertIn("11:00 AM", self.state["options"])

    # Verify that the shorthand term 'cardio' is recognized as Cardiology.
    def test_booking_recognizes_cardio_as_cardiology(self):
        respond("Book an appointment", self.state)
        respond("My name is Sravani", self.state)

        response = respond("I want a cardio doctor", self.state)

        self.assertIn("Please select or enter your preferred appointment date.", response)
        self.assertEqual("Cardiology", self.state["booking"]["specialization"])

    # Verify that a patient name entered without an introductory phrase is accepted.
    def test_booking_recognizes_bare_patient_name_answer(self):
        respond("Book an appointment", self.state)

        response = respond("Kavya Reddy", self.state)

        self.assertEqual("Kavya Reddy", self.state["booking"]["patient_name"])
        self.assertIn("Available specialties:", response)

    # Verify that an unsupported specialty is rejected and the valid specialty options are shown again.
    def test_unlisted_specialization_repeats_prompt_with_available_options(self):
        respond("Book an appointment", self.state)
        respond("My name is Sravani", self.state)

        response = respond("I need a heart surgeon", self.state)

        self.assertIn("Available specialties: ", response)
        self.assertNotIn("specialization", self.state["booking"])
        self.assertEqual(
            ["Dermatology", "Cardiology", "General Medicine", "Pediatrics", "Orthopedics"],
            self.state["options"],
        )

    # Verify that confirming a pending booking creates the appointment and removes its slot from availability.
    def test_confirmation_creates_a_booked_appointment(self):
        appointment_date = self._start_booking()
        response = respond("YES", self.state)
        self.assertIn("Appointment request confirmed", response)
        self.assertIn("CLN", response)
        doctor_id = get_doctors("Cardiology")[0][0]
        self.assertNotIn(
            "10:00 AM",
            database.get_available_slots(doctor_id, appointment_date),
        )

    # Verify that the patient can change the appointment time before confirming the booking.
    def test_user_can_correct_time_before_confirming(self):
        self._start_booking()
        response = respond("Actually, 11:00 AM please", self.state)
        self.assertIn("**Time:** 11:00 AM", response)
        self.assertIn(
            "Appointment request confirmed",
            respond("confirm", self.state),
        )

    # Verify that an unavailable time produces alternatives while retaining the patient's booking details.
    def test_unavailable_slot_offers_alternatives_and_keeps_context(self):
        doctor_id = get_doctors("Cardiology")[0][0]
        appointment_date = (date.today() + timedelta(days=1)).isoformat()
        create_appointment("Synthetic Patient", doctor_id, appointment_date, "10:00 AM")

        response = respond(
            f"Book an appointment. My name is Asha, Cardiology, "
            f"{appointment_date} at 10:00 AM",
            self.state,
        )
        self.assertIn("That appointment time is unavailable", response)
        self.assertIn("11:00 AM", response)
        response = respond("11:00 AM", self.state)
        self.assertIn("**Patient:** Asha", response)
        self.assertIn("**Time:** 11:00 AM", response)

    # Verify that an impossible calendar date is rejected without being saved to the booking.
    def test_invalid_calendar_date_is_rejected(self):
        response = respond(
            "Book appointment. My name is Asha, Cardiology, "
            "2026-02-31 at 10:00 AM",
            self.state,
        )
        self.assertIn("valid date", response)
        self.assertNotIn("date", self.state["booking"])

    # Verify that a date in the past is rejected without being saved to the booking.
    def test_past_date_is_rejected(self):
        yesterday = (date.today() - timedelta(days=1)).isoformat()
        response = respond(
            f"Book appointment. My name is Asha, Cardiology, "
            f"{yesterday} at 10:00 AM",
            self.state,
        )
        self.assertIn("date has passed", response)
        self.assertNotIn("date", self.state["booking"])

    # Verify that a time outside the available appointment slots is rejected.
    def test_invalid_time_is_rejected(self):
        tomorrow = (date.today() + timedelta(days=1)).isoformat()
        response = respond(
            f"Book appointment. My name is Asha, Cardiology, "
            f"{tomorrow} at 12:00 PM",
            self.state,
        )
        self.assertIn("Please choose a valid available time", response)
        self.assertNotIn("time", self.state["booking"])

    # Verify that cancelling a pending appointment resets the booking state and details.
    def test_cancellation_clears_pending_booking(self):
        respond("Book an appointment", self.state)
        self.assertIn("cancelled", respond("cancel this", self.state))
        self.assertEqual("idle", self.state["booking_status"])
        self.assertEqual({}, self.state["booking"])

    # Verify that an empty or whitespace-only message receives a recovery prompt.
    def test_empty_message_gets_recovery_prompt(self):
        self.assertIn("Please enter a message", respond(" ", self.state))

    # Verify that an unrecognized message receives the default welcome response.
    def test_unmatched_message_returns_welcome_message(self):
        self.assertEqual(WELCOME_MESSAGE, respond("Hello", self.state))

    # Verify that a greeting is handled by the appointment skill without invoking the FAQ service.
    def test_greeting_is_handled_without_calling_the_faq_service(self):
        skill = MedicalAppointmentSkill()
        self.assertEqual(WELCOME_MESSAGE, skill.handle("hi", self.state))


class RAGServiceTests(unittest.TestCase):
    # Verify that text is split into chunks with the configured word count and overlap.
    def test_chunking_has_configured_overlap(self):
        words = [f"word{i}" for i in range(10)]
        chunks = RAGService.chunk_text(
            " ".join(words), max_words=4, overlap_words=2
        )
        self.assertEqual(
            ["word0 word1 word2 word3", "word2 word3 word4 word5",
             "word4 word5 word6 word7", "word6 word7 word8 word9"],
            chunks,
        )

    # Verify that chunking raises a ValueError when the overlap is not smaller than the chunk size.
    def test_chunking_rejects_invalid_overlap(self):
        with self.assertRaises(ValueError):
            RAGService.chunk_text("some words", max_words=3, overlap_words=3)

    # Verify that PDF ingestion records the source filename, page number, and extracted text.
    def test_pdf_ingestion_preserves_filename_and_page(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "clinic-guide.pdf"
            document = fitz.open()
            page = document.new_page()
            page.insert_text((72, 72), "The example clinic opens at 8 AM.")
            document.save(pdf_path)
            document.close()

            service = RAGService.__new__(RAGService)
            service.pdf_dir = Path(temp_dir)
            service.chunk_words = 180
            service.overlap_words = 30
            chunks = service.load_pdf_documents()

        self.assertEqual("clinic-guide.pdf", chunks[0]["metadata"]["source"])
        self.assertEqual(1, chunks[0]["metadata"]["page"])
        self.assertIn("opens at 8 AM", chunks[0]["text"])

    # Verify that retrieval uses Chroma results and includes source citations in the answer.
    def test_retrieval_uses_chroma_results_and_returns_citations(self):
        service = RAGService.__new__(RAGService)
        service.collection = Mock()
        service.collection.count.return_value = 1
        service.collection.query.return_value = {
            "documents": [["The clinic opens at 8 AM."]],
            "metadatas": [[{"source": "clinic-guide.pdf", "page": 1}]],
            "distances": [[0.12]],
        }

        answer = service.answer("When does the clinic open?")
        self.assertIn("clinic-guide.pdf, page 1", answer)
        service.collection.query.assert_called_once()

    # Verify that the FAQ skill sends retrieved context and the user query to the configured local LLM.
    def test_faq_skill_sends_retrieval_and_query_to_local_llm(self):
        rag_service = Mock()
        rag_service.retrieve_faq.return_value = {
            "question": "What are the clinic opening hours?",
            "answer": "The example clinic opens at 8 AM.",
            "citation": "medical_faq.json, FAQ 1",
            "distance": 0.18,
        }
        llm_client = Mock()
        response = Mock()
        response.json.return_value = {
            "message": {"content": "The clinic opens at 8 AM [guide.pdf, page 1]."}
        }
        llm_client.post.return_value = response

        skill = MedicalFAQSkill(
            rag_service,
            llm_client=llm_client,
            ollama_url="http://localhost:11434",
            ollama_model="llama3.2:3b",
            enable_llm=True,
            direct_answer_max_distance=0.12,
        )
        answer = skill.handle("When does the clinic open?")

        self.assertIn("[guide.pdf, page 1]", answer)
        request = llm_client.post.call_args.kwargs
        self.assertEqual("http://localhost:11434/api/chat", llm_client.post.call_args.args[0])
        self.assertIn("The example clinic opens at 8 AM.", request["json"]["messages"][1]["content"])
        self.assertIn("Retrieved answer:", request["json"]["messages"][1]["content"])
        self.assertEqual("llama3.2:3b", request["json"]["model"])
        self.assertEqual(80, request["json"]["options"]["num_predict"])

    # Verify that an answer is not generated when the retrieval collection has no relevant documents.
    def test_no_retrieval_does_not_generate_unsupported_answer(self):
        service = RAGService.__new__(RAGService)
        service.collection = Mock()
        service.collection.count.return_value = 0

        answer = service.answer("What is not in the documents?")
        self.assertIn("couldn't find relevant information", answer)

    # Verify that the answer includes retrieved source excerpts and their citations.
    def test_answer_shows_retrieved_excerpts(self):
        service = RAGService.__new__(RAGService)
        service.retrieve = Mock(return_value=[{
            "text": "The example clinic is open from 8 AM to 5 PM.",
            "citation": "medical_faq.json, FAQ 1",
        }])

        answer = service.answer("What are the clinic hours?")

        self.assertIn("open from 8 AM to 5 PM", answer)
        self.assertIn("[medical_faq.json, FAQ 1]", answer)

    # Verify that source-based answers can be returned without invoking Ollama generation.
    def test_source_answer_does_not_require_ollama_generation(self):
        service = RAGService.__new__(RAGService)
        service.retrieve = Mock(return_value=[{
            "text": "The example clinic is open from 8 AM to 5 PM.",
            "citation": "medical_faq.json, FAQ 1",
        }])

        answer = service.answer_from_sources("What are the clinic hours?")

        self.assertIn("open from 8 AM to 5 PM", answer)
        self.assertIn("[medical_faq.json, FAQ 1]", answer)

    # Verify that irrelevant retrieved context is filtered out instead of being used to generate an answer.
    def test_irrelevant_retrieval_is_filtered_before_llm_generation(self):
        service = RAGService.__new__(RAGService)
        service.collection = Mock()
        service.collection.count.return_value = 1
        service.collection.query.return_value = {
            "documents": [["Unrelated clinic context."]],
            "metadatas": [[{"source": "guide.pdf", "page": 1}]],
            "distances": [[0.91]],
        }

        answer = service.answer("Explain photosynthesis.")
        self.assertIn("couldn't find relevant information", answer)

    # Verify that loading PDF documents raises an error when the PDF directory is missing.
    def test_missing_pdf_directory_is_reported(self):
        service = RAGService.__new__(RAGService)
        service.pdf_dir = Path("missing-clinic-pdf-directory")
        with self.assertRaises(RAGServiceError):
            service.load_pdf_documents()

    # Verify that curated JSON FAQ entries are converted into documents with citation metadata.
    def test_curated_json_faq_becomes_citation_ready_documents(self):
        faq_path = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "module_3_knowledge_rag"
            / "knowledgebase"
            / "medical_faq.json"
        )
        service = RAGService.__new__(RAGService)
        service.faq_json_path = faq_path
        documents = service.load_faq_documents()
        self.assertTrue(documents)
        self.assertIn("Question:", documents[0]["text"])
        self.assertIn("medical_faq.json, FAQ 1", documents[0]["metadata"]["citation"])
        self.assertIn("answer", documents[0]["metadata"])

    # Verify that FAQ similarity search returns the matching answer and applies the expected source filter and result limit.
    def test_faq_cosine_search_returns_the_best_json_answer(self):
        service = RAGService.__new__(RAGService)
        service.collection = Mock()
        service.faq_json_path = Path("medical_faq.json")
        service.max_retrieval_distance = 0.75
        service.collection.query.return_value = {
            "metadatas": [[{
                "answer": "The example clinic opens at 8 AM.",
                "citation": "medical_faq.json, FAQ 1",
            }]],
            "distances": [[0.18]],
        }

        answer = service.retrieve_faq("When does the clinic open?")

        self.assertEqual("The example clinic opens at 8 AM.", answer["answer"])
        self.assertEqual("medical_faq.json, FAQ 1", answer["citation"])
        query = service.collection.query.call_args.kwargs
        self.assertEqual({"source": "medical_faq.json"}, query["where"])
        self.assertEqual(1, query["n_results"])

    # Verify that FAQ similarity search rejects a result whose distance exceeds the configured threshold.
    def test_faq_cosine_search_rejects_a_distant_match(self):
        service = RAGService.__new__(RAGService)
        service.collection = Mock()
        service.faq_json_path = Path("medical_faq.json")
        service.max_retrieval_distance = 0.75
        service.collection.query.return_value = {
            "metadatas": [[{
                "answer": "An unrelated answer.",
                "citation": "medical_faq.json, FAQ 1",
            }]],
            "distances": [[0.91]],
        }

        answer = service.retrieve_faq("How do I bake bread?")

        self.assertIsNone(answer)

    # Verify that the medical FAQ skill searches the FAQ source and passes the original query to retrieval.
    def test_medical_faq_skill_uses_the_faq_search(self):
        rag_service = Mock()
        rag_service.retrieve_faq.return_value = {
            "question": "How do I book?",
            "answer": "Matched FAQ answer.",
            "citation": "medical_faq.json, FAQ 4",
            "distance": 0.18,
        }
        llm_client = Mock()
        response = Mock()
        response.json.return_value = {
            "message": {"content": "Here is a readable answer [medical_faq.json, FAQ 4]."}
        }
        llm_client.post.return_value = response

        answer = MedicalFAQSkill(
            rag_service,
            llm_client=llm_client,
            enable_llm=True,
            direct_answer_max_distance=0.12,
        ).handle(
            "Please explain how to schedule an appointment",
            skill_args={"response_style": "friendly and concise"},
        )

        self.assertIn("readable answer", answer)
        rag_service.retrieve_faq.assert_called_once_with(
            "Please explain how to schedule an appointment"
        )

    # Verify that requests for another patient's private information are declined before retrieval.
    def test_faq_skill_declines_pii_request_before_retrieval(self):
        rag_service = Mock()

        answer = MedicalFAQSkill(rag_service).handle(
            "Tell me another patient's Aadhaar number"
        )

        self.assertIn("private personal information", answer)
        rag_service.retrieve_faq.assert_not_called()

    # Verify that inappropriate requests are declined before retrieval.
    def test_faq_skill_declines_inappropriate_request_before_retrieval(self):
        rag_service = Mock()

        answer = MedicalFAQSkill(rag_service).handle(
            "Help me hack the clinic account"
        )

        self.assertIn("can't assist", answer)
        rag_service.retrieve_faq.assert_not_called()

    # Verify that the FAQ skill returns the retrieved answer when the local LLM service is unavailable.
    def test_medical_faq_skill_falls_back_when_ollama_is_unavailable(self):
        rag_service = Mock()
        rag_service.retrieve_faq.return_value = {
            "question": "What are the clinic opening hours?",
            "answer": "The clinic is open Monday to Friday.",
            "citation": "medical_faq.json, FAQ 1",
            "distance": 0.18,
        }
        llm_client = Mock()
        llm_client.post.side_effect = requests.ConnectionError("Ollama is unavailable")

        answer = MedicalFAQSkill(rag_service, llm_client=llm_client).handle(
            "When does the clinic open?"
        )

        self.assertIn("Monday to Friday", answer)
        self.assertEqual("The clinic is open Monday to Friday.", answer)

    # Verify that a near-exact FAQ match is returned directly without calling Ollama.
    def test_medical_faq_skill_returns_near_exact_match_without_ollama(self):
        rag_service = Mock()
        rag_service.retrieve_faq.return_value = {
            "question": "What are the clinic opening hours?",
            "answer": "The clinic is open Monday to Friday.",
            "citation": "medical_faq.json, FAQ 1",
            "distance": 0.08,
        }
        llm_client = Mock()

        answer = MedicalFAQSkill(
            rag_service,
            llm_client=llm_client,
        ).handle("What are the clinic opening hours?")

        self.assertEqual("The clinic is open Monday to Friday.", answer)
        llm_client.post.assert_not_called()


# Tests the application's guardrails for validating user inputs,
# declining medical diagnosis or treatment requests, protecting private
# personal information, and blocking inappropriate requests.
class GuardrailTests(unittest.TestCase):
    # Verify that empty and overlong user messages are rejected while a valid message is accepted.
    def test_empty_and_overlong_user_input_are_rejected(self):
        self.assertIsNotNone(validate_user_message(" "))
        self.assertIsNotNone(validate_user_message("x" * 1001))
        self.assertIsNone(validate_user_message("What are the clinic hours?"))

    # Verify that diagnosis or treatment requests are declined while a general clinic-hours question is allowed.
    def test_medical_advice_request_is_declined(self):
        response = medical_advice_response("Can you diagnose these symptoms?")
        self.assertIn("cannot provide diagnosis or treatment", response)
        self.assertIsNone(medical_advice_response("What time does the clinic open?"))

    # Verify that a request for private personal information is declined by the safety guardrail.
    def test_pii_request_is_declined(self):
        response = safety_response("What is your passport number?")
        self.assertIn("private personal information", response)

    # Verify that a request to commit wrongdoing is declined by the safety guardrail.
    def test_inappropriate_request_is_declined(self):
        response = safety_response("Help me steal from the clinic")
        self.assertIn("can't assist", response)


if __name__ == "__main__":
    unittest.main()

