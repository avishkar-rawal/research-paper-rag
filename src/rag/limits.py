"""Keep visitors from using up Groq's free limit."""

import threading
from datetime import datetime, timezone

PER_VISITOR = 5
PER_DAY = 80  # Groq allows about 100 a day, and this leaves some for my own testing


class DailyLimit:
    """Counts the answers written today, for all visitors together."""

    def __init__(self, limit=PER_DAY):
        self.limit = limit
        self.day = None
        self.used = 0
        self.lock = threading.Lock()  # two visitors can ask at the same moment

    def take(self, today=None):
        """Use up one answer. Returns False if none are left today."""
        today = today or datetime.now(timezone.utc).date()
        with self.lock:
            if today != self.day:
                self.day, self.used = today, 0
            if self.used >= self.limit:
                return False
            self.used += 1
            return True
