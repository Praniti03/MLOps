# Apache Beam Lab (Modified): Structure-Aware Text Analysis of King Lear

The original lab (`Try_Apache_Beam_Python.ipynb`) runs Beam's classic word count on Shakespeare's *King Lear* with the DirectRunner. It is one straight chain of transforms:

```
ReadFromText -> FlatMap(regex) -> Map((word, 1)) -> CombinePerKey(sum) -> WriteToText
```

Its output treats `KING`, `King` and `king` as different words, counts speaker names and stage directions as if they were spoken, and is dominated by words like `the`, `I` and `and`.

This version keeps the same input (`data/kinglear.txt`), the same runner and **the original output file** (`outputs/part-00000-of-00001`), but changes the **pipeline itself**. Instead of one chain, it is a branching pipeline that uses more of Beam's core features:

- A **`DoFn` with multiple tagged outputs** splits every line into speech / dialogue / stage direction / act-scene heading.
- A reusable **composite `PTransform`** (`CountWords`) lower-cases, filters and counts words, and removes stopwords using a **side input** read from a file.
- **`Flatten`** merges two branches, **`Count.PerElement`** counts speeches per character, and **`Top.Of`** picks the top N.
- A **custom `CombineFn`** computes global text statistics.
- Several results are joined into one summary with **singleton side inputs**.
- **Beam metrics (counters)** are queried after the run.
- **`PipelineOptions` and command-line arguments** make paths, top N, word length and the runner configurable.
- **Unit tests** with Beam's `TestPipeline` and `assert_that`.

---

## 1. Pipeline graph

```mermaid
flowchart TD
    R[ReadFromText: kinglear.txt] --> C1[Classic word count - original, unchanged] --> O1[(part-00000-of-00001)]
    R --> CL[ParDo ClassifyLine - tagged outputs]
    CL -- speech --> SP[speeches: speaker, text]
    CL -- main --> DI[dialogue lines]
    CL -- stage --> ST[stage directions] --> O5[(stage_directions.txt)]
    CL -- structure --> HD[act / scene headings]
    SP --> F[Flatten: all spoken text]
    DI --> F
    S[ReadFromText: stopwords.txt] -. side input AsDict .-> CW
    F --> CW[CountWords composite: tokenize, drop stopwords, Count.PerElement]
    CW --> T1[Top.Of N] --> O2[(top_words.txt)]
    CW --> O3[(word_counts.jsonl)]
    SP --> SC[Count.PerElement by speaker] --> T2[Top.Of N] --> O4[(speeches_by_character.txt)]
    F --> TS[CombineGlobally TextStatsFn]
    TS -. side inputs .-> SUM[Build summary]
    SP -. side input .-> SUM
    ST -. side input .-> SUM
    HD -. side input .-> SUM
    SUM --> O6[(summary.json)]
```

---

## 2. Changes I made

| # | Change | File | What it does / why it matters |
|---|--------|------|-------------------------------|
| 1 | **`DoFn` with tagged outputs** | `pipeline.py` (`ClassifyLine`) | One `ParDo` sends each line to one of four outputs (`speech`, `stage`, `structure`, and the main `dialogue` output) using `beam.pvalue.TaggedOutput`. The original pipeline had a single output and counted everything together. |
| 2 | **Composite `PTransform`** | `pipeline.py` (`CountWords`) | Groups tokenize → drop stopwords → count into one reusable, named transform (it appears as a single box in the pipeline graph and is tested on its own). |
| 3 | **Side input from a file** | `pipeline.py` (`DropStopwords`), `resources/stopwords.txt` | The stopword list is read as a PCollection and passed to the `ParDo` as `beam.pvalue.AsDict`, so each worker gets the full list with O(1) lookups. Changing the list needs no code change. |
| 4 | **Branching and merging** | `pipeline.py` | The single input feeds 6 output branches. `Flatten` merges the first line of each speech with its continuation lines into one "spoken text" PCollection. |
| 5 | **Built-in combiners** | `pipeline.py` | `Count.PerElement` (word counts and speeches per character), `Top.Of` (top N, with a deterministic tie-break), `Count.Globally` and `ToList`. |
| 6 | **Custom `CombineFn`** | `pipeline.py` (`TextStatsFn`) | Implements `create_accumulator`, `add_input`, `merge_accumulators` and `extract_output` to compute total words, average word length and the longest word in parallel. |
| 7 | **Singleton side inputs** | `pipeline.py` (`build_summary`) | Six separate results (stats and five counts) are joined into one `summary.json` with `beam.pvalue.AsSingleton`. |
| 8 | **Metrics** | `pipeline.py` | `Metrics.counter` in the `DoFn`s counts lines of each kind, words kept and stopwords dropped. After `p.run()`, the counters are queried with `result.metrics().query()` and saved to `metrics.json`. |
| 9 | **Configurable pipeline** | `pipeline.py` (`run`) | `--input`, `--stopwords`, `--output_dir`, `--top_n` and `--min_length` are custom arguments. Every other argument is passed to `PipelineOptions`, so `--runner` and other Beam options work too. |
| 10 | **Unit tests** | `tests/test_pipeline.py` | 7 tests: the helper functions, each transform with `TestPipeline` + `assert_that`/`equal_to`, the `CombineFn`, and an end-to-end run that checks every output file. |
| 11 | **Original output kept** | `pipeline.py` | The lab's classic word count still runs as one branch and writes `outputs/part-00000-of-00001`, so the old and new results can be compared directly. |
| 12 | **No cloud login needed** | `Modified_Beam_Pipeline.ipynb` | The original notebook's `gsutil cp` step fails without Google Cloud credentials. The new notebook downloads the same file over public HTTPS instead. |

---

## 3. What to install

| Tool | Version I used | Install |
|------|----------------|---------|
| Python | **3.10, 3.11 or 3.12** (Beam 2.61 does not support 3.13) | https://www.python.org/downloads/ (on Windows, tick **"Add python.exe to PATH"**) |
| Git | 2.42+ | https://git-scm.com |
| Python packages | `apache-beam==2.61.0`, `pytest==8.3.3` | installed from `requirements.txt` below |
| VS Code + Jupyter extension | optional | only for the notebook |

No Docker and no Google Cloud account are needed: everything runs locally on Beam's **DirectRunner**.

---

## 4. Setup

```bash
git clone https://github.com/Praniti03/MLOps.git
cd MLOps/Labs/Data_Labs/Apache_Beam_Labs
```

Create a virtual environment and install the packages.

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Mac/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Installing Beam takes a few minutes. Your prompt starts with `(.venv)` when the environment is active.

Make sure the input file exists at `data/kinglear.txt`. If it is missing, download it (no login needed):
```bash
curl -o data/kinglear.txt https://storage.googleapis.com/dataflow-samples/shakespeare/kinglear.txt
```

---

## 5. Run

### Tests
```bash
python -m pytest -v
```
Expected: **`7 passed`**.

### Pipeline
```bash
python pipeline.py
```
It runs on the DirectRunner and prints the metrics, for example:
```
Pipeline finished. Metrics:
  dialogue_lines       2480
  empty_lines          1663
  speech_lines         1083
  stage_lines          246
  stopwords_dropped    8498
  structure_lines      53
  words_kept           11837
```

### Change the settings without editing code
```bash
python pipeline.py --top_n 10 --min_length 5 --output_dir outputs_custom
```
`outputs_custom/top_words.txt` now has 10 entries, all at least 5 letters long.

### Notebook (optional)
Open `Modified_Beam_Pipeline.ipynb` in VS Code or Jupyter, select the `.venv` interpreter, and run all cells. It runs the same pipeline and prints each output.

---

## 6. What a successful run looks like

All files are written to `outputs/`:

| File | Contents |
|------|----------|
| `part-00000-of-00001` | The **original** lab's word count, unchanged |
| `top_words.txt` | Top 20 content words |
| `word_counts.jsonl` | Every content word and its count, one JSON object per line |
| `speeches_by_character.txt` | Top 20 characters by number of speeches |
| `stage_directions.txt` | The stage directions that were separated out |
| `summary.json` | Totals from all branches |
| `metrics.json` | The Beam counters from the run |

**Expected results** for the default settings:

| Metric | Value |
|--------|-------|
| Speeches | 1,083 |
| Characters with speeches | 31 |
| Stage-direction lines | 246 |
| Act and scene headings | 53 |
| Spoken words | 25,603 (average length 4.108 letters) |
| Longest word | `flibbertigibbet` |
| Unique content words | 3,982 |

Top speakers: **KING LEAR (187)**, KENT (127), GLOUCESTER (118), EDGAR (99), EDMUND (80).

Top content words: **sir (115)**, king (98), lord (97), good (85), know (75), father (66), man (66), take (65), love (51).

Compare this with the original output, where the most common "words" are `the`, `I` and `and`, and `KING`, `King` and `king` are counted separately.

The 31 characters include a few names from the cast list at the top of the file (for example `DUKE OF ALBANY`), because those lines have the same `NAME<TAB>text` shape as speeches. They add at most one speech each.

### Screenshots

| Description | Screenshot |
|---|---|
| Unit tests: 7 passed | ![tests](assets/tests_passed.png) |
| Pipeline run with metrics | ![run](assets/pipeline_run.png) |
| Top content words | ![words](assets/top_words.png) |
| Speeches by character | ![speakers](assets/speeches_by_character.png) |
| Summary JSON | ![summary](assets/summary.png) |
| Original output (left) vs. new top words (right) | ![original](assets/original_output.png) ![new](assets/top_words.png) |
| Custom settings run (`--top_n 10 --min_length 5`) | ![custom](assets/custom_run.png) |

---

## 7. Project structure

```
Apache_Beam_Labs/
├── Try_Apache_Beam_Python.ipynb   # original notebook (unchanged)
├── Modified_Beam_Pipeline.ipynb   # runs the modified pipeline
├── pipeline.py                    # the modified Beam pipeline
├── text_utils.py                  # line classification and tokenizing
├── tests/test_pipeline.py         # 7 tests (TestPipeline + assert_that)
├── data/kinglear.txt              # input text (unchanged)
├── resources/stopwords.txt        # side input (kept out of data/ so the original
│                                  #   notebook's data/* pattern still reads only King Lear)
├── outputs/                       # written by the pipeline
├── assets/                        # screenshots for this README
├── requirements.txt
└── README.md
```

---

## 8. Troubleshooting

| Problem | Fix |
|---------|-----|
| `pip install` fails on Python 3.13 | Beam 2.61 supports Python 3.9 to 3.12. Install Python 3.12 and recreate `.venv` with it (`py -3.12 -m venv .venv` on Windows). |
| `'python' is not recognized` (Windows) | Reinstall Python with **"Add python.exe to PATH"** ticked, or use `py` instead of `python`. |
| `ModuleNotFoundError: apache_beam` | The virtual environment is not active. Run `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate`. |
| `FileNotFoundError` / no lines read | Run the commands from the lab folder, and check that `data/kinglear.txt` exists. |
| `gsutil` credential error in the original notebook | Use the `curl` command in section 4 or the new notebook, which downloads the file without a login. |
| Warnings about `interactive` dependencies | Harmless. They only affect the visualisation features of Interactive Beam. |
