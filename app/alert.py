"""
alert.py — Send SMS emergency alert via Twilio when a scream is detected.
"""

import os
from datetime import datetime


def send_alert(confidence: float, location: str = "Unknown") -> bool:
    """
    Send an SMS alert via Twilio.
    Returns True if sent successfully, False otherwise.
    """
    account_sid = os.getenv("TWILIO_ACCOUNT_SID")
    auth_token  = os.getenv("TWILIO_AUTH_TOKEN")
    from_number = os.getenv("TWILIO_FROM_NUMBER")
    to_number   = os.getenv("ALERT_TO_NUMBER")

    # Skip if credentials not configured (dev mode)
    if not all([account_sid, auth_token, from_number, to_number]):
        print("[alert] Twilio credentials not set — skipping SMS alert.")
        return False

    # Skip placeholder credentials
    if account_sid.startswith("AC") and len(account_sid) < 10:
        print("[alert] Placeholder Twilio credentials — skipping.")
        return False

    try:
        from twilio.rest import Client

        client  = Client(account_sid, auth_token)
        now     = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        message = (
            f"🚨 EMERGENCY ALERT\n"
            f"Scream detected at {now}\n"
            f"Confidence: {confidence:.0%}\n"
            f"Location: {location}\n"
            f"Sent by: Scream Detection System"
        )

        client.messages.create(
            body=message,
            from_=from_number,
            to=to_number,
        )
        print(f"[alert] SMS sent to {to_number}")
        return True

    except Exception as e:
        print(f"[alert] Failed to send SMS: {e}")
        return False
