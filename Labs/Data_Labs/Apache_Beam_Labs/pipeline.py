"""
Modified Apache Beam word count for King Lear.

The original lab counts every token in the file in a single linear chain:
  Read -> FlatMap(regex) -> Map((word, 1)) -> CombinePerKey(sum) -> Write

This pipeline keeps that chain (same output file as the original), and adds:
  * a DoFn with MULTIPLE TAGGED OUTPUTS that splits each line into
    speech / dialogue / stage direction / act-scene heading
  * a reusable COMPOSITE PTransform (CountWords) that lower-cases, filters by
    length, drops stopwords using a SIDE INPUT read from a file, and counts
  * Top-N with beam.combiners.Top, and Count.PerElement for speeches per character
  * a custom CombineFn (TextStatsFn) for global text statistics
  * Beam METRICS (counters) that are queried after the run
  * PipelineOptions + command-line arguments, so the runner and paths are configurable

Run:
  python pipeline.py
  python pipeline.py --top_n 10 --min_length 4
"""
import argparse
import json
import logging
import os
import re

import apache_beam as beam
from apache_beam.metrics import Metrics
from apache_beam.metrics.metric import MetricsFilter
from apache_beam.options.pipeline_options import PipelineOptions

from text_utils import classify_line, tokenize

TAGS = ("speech", "stage", "structure")  # main output = dialogue


# ---------------------------------------------------------------------------
# DoFn with tagged outputs
# ---------------------------------------------------------------------------
class ClassifyLine(beam.DoFn):
    """Route every line to exactly one output: speech, dialogue, stage or structure."""

    def __init__(self):
        super().__init__()
        self.counters = {
            kind: Metrics.counter(self.__class__, f"{kind}_lines")
            for kind in ("speech", "dialogue", "stage", "structure", "empty")
        }

    def process(self, line):
        kind, payload = classify_line(line)
        self.counters[kind].inc()
        if kind == "empty":
            return
        if kind == "dialogue":
            yield payload  # main output
        else:
            yield beam.pvalue.TaggedOutput(kind, payload)


class DropStopwords(beam.DoFn):
    """Drop words found in the stopwords side input (a dict for O(1) lookups)."""

    def __init__(self):
        super().__init__()
        self.kept = Metrics.counter(self.__class__, "words_kept")
        self.dropped = Metrics.counter(self.__class__, "stopwords_dropped")

    def process(self, word, stopwords):
        if word in stopwords:
            self.dropped.inc()
            return
        self.kept.inc()
        yield word


# ---------------------------------------------------------------------------
# Composite transform
# ---------------------------------------------------------------------------
class CountWords(beam.PTransform):
    """text lines -> (word, count), lower-cased, length-filtered, stopwords removed."""

    def __init__(self, stopwords, min_length=3):
        super().__init__()
        self.stopwords = stopwords
        self.min_length = min_length

    def expand(self, lines):
        stop_kv = (
            self.stopwords
            | "Clean stopwords" >> beam.Map(lambda w: w.strip().lower())
            | "Skip blank stopwords" >> beam.Filter(bool)
            | "Stopwords to dict" >> beam.Map(lambda w: (w, True))
        )
        return (
            lines
            | "Tokenize" >> beam.FlatMap(tokenize, min_length=self.min_length)
            | "Drop stopwords" >> beam.ParDo(DropStopwords(), stopwords=beam.pvalue.AsDict(stop_kv))
            | "Count per word" >> beam.combiners.Count.PerElement()
        )


# ---------------------------------------------------------------------------
# Custom CombineFn
# ---------------------------------------------------------------------------
class TextStatsFn(beam.CombineFn):
    """Total words, total characters, longest word and average word length."""

    def create_accumulator(self):
        return {"words": 0, "chars": 0, "longest": ""}

    def add_input(self, acc, word):
        acc["words"] += 1
        acc["chars"] += len(word)
        if len(word) > len(acc["longest"]) or (
            len(word) == len(acc["longest"]) and word < acc["longest"]
        ):
            acc["longest"] = word
        return acc

    def merge_accumulators(self, accumulators):
        merged = self.create_accumulator()
        for acc in accumulators:
            merged["words"] += acc["words"]
            merged["chars"] += acc["chars"]
            longest = acc["longest"]
            if len(longest) > len(merged["longest"]) or (
                len(longest) == len(merged["longest"]) and longest < merged["longest"]
            ):
                merged["longest"] = longest
        return merged

    def extract_output(self, acc):
        avg = acc["chars"] / acc["words"] if acc["words"] else 0.0
        return {
            "total_words": acc["words"],
            "average_word_length": round(avg, 3),
            "longest_word": acc["longest"],
        }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def rank_lines(top_list, label):
    """[(key, count), ...] -> ['1. key  count', ...]"""
    width = max((len(k) for k, _ in top_list), default=0)
    return [f"{i:>3}. {k:<{width}}  {c:>4} {label}" for i, (k, c) in enumerate(top_list, 1)]


def build_summary(_, stats, n_speeches, n_characters, n_stage, n_structure, n_unique):
    return json.dumps({
        **stats,
        "unique_content_words": n_unique,
        "speeches": n_speeches,
        "characters_with_speeches": n_characters,
        "stage_directions": n_stage,
        "act_and_scene_headings": n_structure,
    }, indent=2)


def single_file(path):
    """WriteToText that produces exactly one file named `path`."""
    root, ext = os.path.splitext(path)
    return beam.io.WriteToText(root, file_name_suffix=ext, shard_name_template="", num_shards=1)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def build_pipeline(p, input_path, stopwords_path, output_dir, top_n, min_length):
    lines = p | "Read lines" >> beam.io.ReadFromText(input_path)

    # 1) ORIGINAL word count from the lab, kept unchanged (same output name)
    (
        lines
        | "Classic: find words" >> beam.FlatMap(lambda line: re.findall(r"[a-zA-Z']+", line))
        | "Classic: pair with 1" >> beam.Map(lambda word: (word, 1))
        | "Classic: group and sum" >> beam.CombinePerKey(sum)
        | "Classic: format" >> beam.Map(str)
        | "Classic: write" >> beam.io.WriteToText(os.path.join(output_dir, "part"))
    )

    # 2) Split every line into tagged outputs
    parts = lines | "Classify lines" >> beam.ParDo(ClassifyLine()).with_outputs(*TAGS, main="dialogue")
    speeches, dialogue, stage, structure = parts.speech, parts.dialogue, parts.stage, parts.structure

    # 3) Spoken text = first line of each speech + continuation lines
    spoken_text = (
        (speeches | "Speech text only" >> beam.Map(lambda kv: kv[1]), dialogue)
        | "Merge spoken text" >> beam.Flatten()
    )

    # 4) Content-word counts via the composite transform + side input
    stopwords = p | "Read stopwords" >> beam.io.ReadFromText(stopwords_path)
    word_counts = spoken_text | "Count content words" >> CountWords(stopwords, min_length)

    (
        word_counts
        | "Top words" >> beam.combiners.Top.Of(top_n, key=lambda kv: (kv[1], kv[0]))
        | "Format top words" >> beam.FlatMap(rank_lines, label="times")
        | "Write top words" >> single_file(os.path.join(output_dir, "top_words.txt"))
    )
    (
        word_counts
        | "Sort all counts" >> beam.combiners.ToList()
        | "To JSON lines" >> beam.FlatMap(
            lambda rows: [json.dumps({"word": w, "count": c})
                          for w, c in sorted(rows, key=lambda kv: (-kv[1], kv[0]))])
        | "Write all counts" >> single_file(os.path.join(output_dir, "word_counts.jsonl"))
    )

    # 5) Speeches per character
    speeches_per_character = (
        speeches
        | "Speaker name" >> beam.Map(lambda kv: kv[0])
        | "Count speeches" >> beam.combiners.Count.PerElement()
    )
    (
        speeches_per_character
        | "Top speakers" >> beam.combiners.Top.Of(top_n, key=lambda kv: (kv[1], kv[0]))
        | "Format speakers" >> beam.FlatMap(rank_lines, label="speeches")
        | "Write speakers" >> single_file(os.path.join(output_dir, "speeches_by_character.txt"))
    )

    # 6) Stage directions (kept as a file so you can see what was separated out)
    stage | "Write stage directions" >> single_file(os.path.join(output_dir, "stage_directions.txt"))

    # 7) Summary built from several PCollections via singleton side inputs
    stats = (
        spoken_text
        | "Tokenize for stats" >> beam.FlatMap(tokenize, min_length=1)
        | "Text stats" >> beam.CombineGlobally(TextStatsFn())
    )
    count = beam.combiners.Count.Globally
    (
        p
        | "Seed" >> beam.Create([None])
        | "Build summary" >> beam.Map(
            build_summary,
            stats=beam.pvalue.AsSingleton(stats),
            n_speeches=beam.pvalue.AsSingleton(speeches | "Count speeches total" >> count()),
            n_characters=beam.pvalue.AsSingleton(speeches_per_character | "Count characters" >> count()),
            n_stage=beam.pvalue.AsSingleton(stage | "Count stage" >> count()),
            n_structure=beam.pvalue.AsSingleton(structure | "Count headings" >> count()),
            n_unique=beam.pvalue.AsSingleton(word_counts | "Count unique words" >> count()),
        )
        | "Write summary" >> single_file(os.path.join(output_dir, "summary.json"))
    )


def run(argv=None):
    parser = argparse.ArgumentParser(description="Modified Apache Beam word count for King Lear")
    parser.add_argument("--input", default="data/kinglear.txt")
    parser.add_argument("--stopwords", default="resources/stopwords.txt")
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--top_n", type=int, default=20)
    parser.add_argument("--min_length", type=int, default=3)
    known, beam_args = parser.parse_known_args(argv)

    os.makedirs(known.output_dir, exist_ok=True)
    options = PipelineOptions(beam_args)  # e.g. --runner=DirectRunner
    p = beam.Pipeline(options=options)
    build_pipeline(p, known.input, known.stopwords, known.output_dir, known.top_n, known.min_length)
    result = p.run()
    result.wait_until_finish()

    # Query the counters after the run and save them
    metrics = {}
    for counter in result.metrics().query(MetricsFilter())["counters"]:
        name = counter.key.metric.name
        metrics[name] = metrics.get(name, 0) + (counter.committed or counter.attempted or 0)
    with open(os.path.join(known.output_dir, "metrics.json"), "w") as f:
        json.dump(dict(sorted(metrics.items())), f, indent=2)

    print("\nPipeline finished. Metrics:")
    for name, value in sorted(metrics.items()):
        print(f"  {name:<20} {value}")
    print(f"\nOutputs written to: {os.path.abspath(known.output_dir)}")


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.WARNING)
    run()
