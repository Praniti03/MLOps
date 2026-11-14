"""
Plain-Python helpers used by the Beam pipeline.

They have no Beam dependency, so they are easy to unit-test and reason about.
"""
import re

# A new speech starts at column 0: "KENT<TAB>Is not this your son, my lord?"
SPEECH_RE = re.compile(r"^([A-Za-z][A-Za-z' ]*[A-Za-z])\t+(.*)$")
STRUCTURE_RE = re.compile(r"^(ACT|SCENE)\b")
INLINE_STAGE_RE = re.compile(r"\[.*?\]")
WORD_RE = re.compile(r"[a-z']+")


def classify_line(line):
    """
    Return (kind, payload) for one line of the play:
      ("empty", None)                 blank line
      ("structure", "ACT I")          act / scene headings
      ("stage", "[Exeunt ...]")       stage directions
      ("speech", (speaker, text))     first line of a speech
      ("dialogue", text)              continuation of a speech
    """
    stripped = line.strip()
    if not stripped:
        return "empty", None
    if STRUCTURE_RE.match(stripped):
        return "structure", stripped
    if stripped.startswith("[") or ("]" in stripped and "[" not in stripped):
        return "stage", stripped
    match = SPEECH_RE.match(line.rstrip())
    if match:
        return "speech", (match.group(1).strip(), match.group(2).strip())
    return "dialogue", stripped


def tokenize(text, min_length=3):
    """Lower-case words with inline stage directions removed."""
    text = INLINE_STAGE_RE.sub("", text)
    words = []
    for word in WORD_RE.findall(text.lower()):
        word = word.strip("'")
        if len(word) >= min_length:
            words.append(word)
    return words
