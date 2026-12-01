
import csv
import time
import threading

from pathlib import Path
from datetime import datetime


class AlertManager:

    def __init__(
        self,
        log_path="data/events.csv",
        cooldown_seconds=30
    ):

        self.log_path = Path(log_path)
        self.cooldown_seconds = cooldown_seconds

        self.last_alert_time = 0
        self.lock = threading.Lock()

        # Create data folder if it does not exist
        self.log_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Create CSV file with headers
        if not self.log_path.exists():

            with open(
                self.log_path,
                "w",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.writer(file)

                writer.writerow([
                    "Timestamp",
                    "Event",
                    "Prediction",
                    "Violence Score",
                    "Non-Violence Score"
                ])

        print("Alert manager initialized.")
        print("Event history:", self.log_path)

    def process_result(self, result):

        if result is None:
            return False

        # Only process potential violence flags
        if not result["potential_violence"]:
            return False

        with self.lock:

            current_time = time.monotonic()

            # Prevent repeated alerts
            if (
                current_time - self.last_alert_time
                < self.cooldown_seconds
            ):
                return False

            timestamp = datetime.now().astimezone().isoformat(
                timespec="seconds"
            )

            event = [
                timestamp,
                "POTENTIAL_VIOLENCE",
                result["prediction"],
                result["violence_score"],
                result["non_violence_score"]
            ]

            # Save event metadata
            with open(
                self.log_path,
                "a",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.writer(file)
                writer.writerow(event)

            self.last_alert_time = current_time

            print("\n" + "=" * 45)
            print("POTENTIAL VIOLENCE ALERT")
            print("=" * 45)
            print("Time:", timestamp)
            print("Violence score:", result["violence_score"], "%")
            print("Event saved to:", self.log_path)
            print("=" * 45)

            return True
