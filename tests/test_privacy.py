from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from banking_copilot.logging_utils import append_log
from banking_copilot.safety import _VERHOEFF_D, _VERHOEFF_P, mask_pii


def make_valid_verhoeff_number(prefix: str) -> str:
    inverse = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)
    checksum = 0
    for position, char in enumerate(reversed(prefix)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[(position + 1) % 8][int(char)]]
    return prefix + str(inverse[checksum])


class PrivacyMaskingTests(unittest.TestCase):
    def test_masks_email_mobile_pan_aadhaar_cards_ifsc_and_upi(self) -> None:
        aadhaar = make_valid_verhoeff_number("23456789012")
        text = (
            "Email me at demo.person@example.com; call +91 98765-43210. "
            "PAN ABCPA1234F, Aadhaar " + aadhaar[:4] + " " + aadhaar[4:8] + " " + aadhaar[8:] + "; "
            "card 4111 1111 1111 1111; IFSC SBIN0001234; UPI demo.user@ybl."
        )
        masked = mask_pii(text)
        for secret in (
            "demo.person@example.com", "98765-43210", "ABCPA1234F", aadhaar,
            "4111 1111 1111 1111", "SBIN0001234", "demo.user@ybl",
        ):
            self.assertNotIn(secret, masked)
        self.assertEqual(masked.count("[REDACTED]"), 7)

    def test_masks_contextual_account_customer_ids_and_credentials(self) -> None:
        masked = mask_pii(
            "A/c No: 123456789012; customer ID = CUST908172; OTP: 654321; "
            "PIN is 4321; password: SecretPass77; username: demo_login; security answer: mysecret"
        )
        for secret in ("123456789012", "CUST908172", "654321", "4321", "SecretPass77", "demo_login", "mysecret"):
            self.assertNotIn(secret, masked)
        self.assertIn("A/c No: [REDACTED]", masked)
        self.assertIn("customer ID = [REDACTED]", masked)

    def test_does_not_mask_unrelated_numbers_or_invalid_identifiers(self) -> None:
        text = "Transfer amount 1200, reference 2026120801, invalid phone 1234567890, extra digits 4111111111111112."
        self.assertEqual(mask_pii(text), text)
        self.assertIn("Card number: [REDACTED]", mask_pii("Card number: 4111111111111112"))

    def test_log_masks_question_and_answer_before_persisting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            append_log(
                path,
                "My account number is 123456789012 and OTP is 654321",
                "Contact demo.person@example.com; PIN: 4321",
                "account_support",
            )
            raw = path.read_text(encoding="utf-8")
            for secret in ("123456789012", "654321", "demo.person@example.com", "4321"):
                self.assertNotIn(secret, raw)
            item = json.loads(raw)
            self.assertIn("[REDACTED]", item["question"])
            self.assertIn("[REDACTED]", item["answer"])
            self.assertEqual(item["intent"], "account_support")


if __name__ == "__main__":
    unittest.main()
