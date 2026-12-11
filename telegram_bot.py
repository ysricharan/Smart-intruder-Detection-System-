
import requests

BOT_TOKEN = "Your bot id"
CHAT_ID = "your chat id"

def send_telegram_alert(image_path):

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"

    with open(image_path, "rb") as photo:

        requests.post(
            url,
            data={
                "chat_id": CHAT_ID,
                "caption": "🚨 Unknown Person Detected!"
            },
            files={
                "photo": photo
            }
        )