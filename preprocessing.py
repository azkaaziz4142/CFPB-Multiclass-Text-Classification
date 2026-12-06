import re

def clean_text(text):
    """Clean one complaint issue text.
    Steps: handle missing -> lowercase -> replace non-alphanumeric characters
    with a space -> collapse multiple spaces -> strip ends."""
    if text is None or (isinstance(text, float) and text != text):   # None or NaN
        return ""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # punctuation -> space
    text = re.sub(r"\s+", " ", text).strip()   # remove extra whitespace
    return text
