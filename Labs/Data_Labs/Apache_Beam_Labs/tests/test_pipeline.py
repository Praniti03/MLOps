"""
Unit tests for the modified pipeline.

Run from the lab folder:  python -m pytest -v
"""
import json
import os
import sys

import apache_beam as beam
from apache_beam.testing.test_pipeline import TestPipeline
from apache_beam.testing.util import assert_that, equal_to

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pipeline import ClassifyLine, CountWords, TextStatsFn, TAGS, build_pipeline  # noqa: E402
from text_utils import classify_line, tokenize  # noqa: E402

SAMPLE = [
    "ACT I",
    "SCENE I\tKing Lear's palace.",
    "",
    "KENT\tIs not this your son, my lord?",
    "GLOUCESTER\tHis breeding, sir, hath been at my charge:",
    "\tthe king is coming, my lord.",
    "\t[Exeunt GLOUCESTER and EDMUND]",
    "KENT\tMy lord, the king.",
]


# ---------- plain-Python helpers ----------
def test_classify_line_kinds():
    assert classify_line("") == ("empty", None)
    assert classify_line("ACT I")[0] == "structure"
    assert classify_line("\t[Exeunt]")[0] == "stage"
    assert classify_line("\tGONERIL, REGAN, and Attendants]")[0] == "stage"
    assert classify_line("KENT\tI cannot conceive you.") == ("speech", ("KENT", "I cannot conceive you."))
    assert classify_line("Old Man\tO my good lord")[1][0] == "Old Man"
    assert classify_line("\tthe king is coming.") == ("dialogue", "the king is coming.")


def test_tokenize_removes_inline_stage_directions_and_short_words():
    assert tokenize("My lord [Kneels] the KING's son", min_length=3) == ["lord", "the", "king's", "son"]


# ---------- Beam transforms ----------
def test_classify_dofn_routes_tagged_outputs():
    with TestPipeline() as p:
        parts = (p | beam.Create(SAMPLE)
                 | beam.ParDo(ClassifyLine()).with_outputs(*TAGS, main="dialogue"))
        assert_that(parts.speech | "speakers" >> beam.Map(lambda kv: kv[0]),
                    equal_to(["KENT", "GLOUCESTER", "KENT"]), label="check_speech")
        assert_that(parts.dialogue, equal_to(["the king is coming, my lord."]), label="check_dialogue")
        assert_that(parts.stage, equal_to(["[Exeunt GLOUCESTER and EDMUND]"]), label="check_stage")
        assert_that(parts.structure, equal_to(["ACT I", "SCENE I\tKing Lear's palace."]), label="check_structure")


def test_count_words_uses_stopword_side_input():
    with TestPipeline() as p:
        lines = p | "lines" >> beam.Create(["The king, the KING!", "my lord the king"])
        stopwords = p | "stops" >> beam.Create(["the", "my "])
        counts = lines | CountWords(stopwords, min_length=3)
        assert_that(counts, equal_to([("king", 3), ("lord", 1)]))


def test_text_stats_combinefn():
    fn = TextStatsFn()
    a = fn.add_input(fn.create_accumulator(), "lear")
    b = fn.add_input(fn.add_input(fn.create_accumulator(), "kingdom"), "fool")
    out = fn.extract_output(fn.merge_accumulators([a, b]))
    assert out == {"total_words": 3, "average_word_length": 5.0, "longest_word": "kingdom"}


def test_text_stats_in_pipeline():
    with TestPipeline() as p:
        stats = p | beam.Create(["a", "bb", "ccc"]) | beam.CombineGlobally(TextStatsFn())
        assert_that(stats, equal_to([{"total_words": 3, "average_word_length": 2.0, "longest_word": "ccc"}]))


# ---------- end to end ----------
def test_full_pipeline_writes_all_outputs(tmp_path):
    play = tmp_path / "play.txt"
    play.write_text("\n".join(SAMPLE) + "\n")
    stops = tmp_path / "stops.txt"
    stops.write_text("the\nmy\nis\nnot\nthis\nyour\nhis\nhath\nbeen\nat\n")
    out = tmp_path / "out"
    out.mkdir()

    with TestPipeline() as p:
        build_pipeline(p, str(play), str(stops), str(out), top_n=5, min_length=3)

    for name in ("top_words.txt", "speeches_by_character.txt", "summary.json",
                 "word_counts.jsonl", "stage_directions.txt", "part-00000-of-00001"):
        assert (out / name).exists(), f"missing {name}"

    summary = json.loads((out / "summary.json").read_text())
    assert summary["speeches"] == 3
    assert summary["characters_with_speeches"] == 2
    assert summary["stage_directions"] == 1
    assert summary["act_and_scene_headings"] == 2

    speakers = (out / "speeches_by_character.txt").read_text()
    assert speakers.splitlines()[0].split()[1] == "KENT"

    top = (out / "top_words.txt").read_text().splitlines()
    assert top[0].split()[1] == "lord"
