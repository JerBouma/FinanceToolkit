"""Memory Module"""

__docformat__ = "google"

import hashlib
import threading
import time
from collections import OrderedDict
from typing import Any

# The FinancialModelingPrep endpoints whose answer does not change within minutes: the
# statements, the daily prices, the dividends, the splits and the profile. Quotes, news and
# calendars are always requested again.
STABLE_ENDPOINTS = (
    "/stable/income-statement",
    "/stable/balance-sheet-statement",
    "/stable/cash-flow-statement",
    "/stable/historical-price-eod/",
    "/stable/dividends",
    "/stable/splits",
    "/stable/profile",
)


class RecentResponses:
    """
    Keeps the latest answers of a data source in memory for a few minutes, so a server that
    calculates several things from the same data requests it once. The key is a hash of the
    whole request, API key included, so an answer is only ever given back to the caller whose
    key retrieved it: a subscriber's data is never shared with another one. Nothing is written
    to disk and the oldest answers go first when the maximum is reached.
    """

    def __init__(self, ttl_seconds: int, maximum: int):
        """
        Args:
            ttl_seconds (int): How long an answer is kept.
            maximum (int): The most answers kept, whatever their age.
        """
        self.ttl_seconds = ttl_seconds
        self.maximum = maximum
        self._answers: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def key(url: str, raw: bool) -> str:
        """
        Args:
            url (str): The full request URL, with the API key.
            raw (bool): Whether the answer is the raw JSON rather than a table.

        Returns:
            str: The hash that identifies the request, never the key itself.
        """
        return hashlib.sha256(f"{raw}|{url}".encode()).hexdigest()

    def recall(self, key: str) -> Any | None:
        """
        Args:
            key (str): The key of the request.

        Returns:
            Any | None: A copy of the answer, or None when there is none or it is too old.
        """
        with self._lock:
            kept = self._answers.get(key)

            if kept is None:
                return None

            if time.monotonic() - kept[0] > self.ttl_seconds:
                del self._answers[key]
                return None

            self._answers.move_to_end(key)

        return kept[1].copy() if hasattr(kept[1], "copy") else kept[1]

    def keep(self, key: str, answer: Any) -> None:
        """
        Args:
            key (str): The key of the request.
            answer (Any): The answer, a DataFrame or the raw JSON.
        """
        stored = answer.copy() if hasattr(answer, "copy") else answer

        with self._lock:
            self._answers[key] = (time.monotonic(), stored)
            self._answers.move_to_end(key)

            while len(self._answers) > self.maximum:
                self._answers.popitem(last=False)
