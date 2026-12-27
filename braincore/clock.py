"""Small UTC normalization shared by the active typed Brain runtime."""
from datetime import datetime, timezone


def instant(value: str) -> str:
    """Normalize an ISO-8601 instant to UTC; reject naive timestamps."""
    if not isinstance(value, str):
        raise TypeError("timestamp must be an ISO-8601 string")
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("timezone required")
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")
