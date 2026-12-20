# When Banglish Breaks Retrieval

Code and data for the paper **"When Banglish Breaks Retrieval: Romanized Queries, Conversion Fixes and
Hallucination Detection in Bangla RAG"** (Topu Kumar Mondol).

The paper asks what happens when people type their question to a Bangla RAG system in Banglish (Bangla written
in English letters) instead of Bangla script, and how to fix it.

## About this work

Bangla speakers type questions in different ways: in Bangla script, in English, or in Banglish, which is Bangla
written in English letters, like "Bangladesher rajdhani ki?". Bangla RAG systems are usually tested with
Bangla-script questions only. This work tests what happens with the other forms, and how to fix it.

**What I built**
- A RAG system over about 1,870 Bangla passages from TyDi QA GoldP (Bengali).
- Search uses BGE-M3 and a FAISS index. The top 3 passages go to an answering model: Qwen2.5-3B-Instruct, or
  Llama-3.1-8B-Instruct in 4-bit.

**What I tested.** The same 500 questions, asked in 7 forms:

| Form | How it was made |
|---|---|
| Bangla | the original TyDi QA question |
| Banglish (direct) | written by GPT-4.1 mini, then searched as it is |
| Banglish → Google | Banglish converted to Bangla script with Google Input Tools (the keyboard transliterator) |
| Messy Banglish → Google | casual Banglish (short forms, dropped vowels), converted the same way |
| Banglish → Qwen | Banglish converted to Bangla script by a small LLM (Qwen2.5-3B) |
| English (direct) | translated by GPT-4.1 mini, then searched as it is |
| English → Bangla | the English translated back to Bangla with Google Translate |

**How answers were graded**
- All 8,000 answers were labelled CORRECT, PARTIAL, INCORRECT or ABSTAINED: by GPT-4.1 mini, except answers that
  say "জানি না" (I don't know), which are labelled ABSTAINED by a simple rule.
- I checked its labels by hand on 200 answers: it agreed with me on 89% of Llama's answers and 82% of Qwen's.
- An INCORRECT answer counts as a hallucination.

**Checking answers cheaply.** I also trained a small BanglaBERT model to flag hallucinations. I compared it with
two LLM judges, GPT-4.1 mini and the open-weights gpt-oss-120b, and with a simple word-overlap rule. I also tested
whether GPT-4.1 mini's verdicts change during a long chat.

## Main results

**1. Banglish breaks search, and converting it with a keyboard tool recovers most of the loss.** This is the share of questions
where the right passage was among the 3 the model read (Recall@3):

| Question form | Recall@3 |
|---|---|
| Bangla | 92.6% |
| English → Bangla | 92.0% |
| Banglish → Google | 91.6% |
| Messy Banglish → Google | 88.8% |
| English (direct) | 81.6% |
| Banglish → Qwen | 62.4% |
| Banglish (direct) | 31.0% |
| Messy Banglish (direct), search only | 30.6% |

**2. The answers follow the search.** Correct and incorrect answers, as labelled by GPT-4.1 mini (500 questions):

| Question form | Llama correct | Llama incorrect | Qwen correct | Qwen incorrect |
|---|---|---|---|---|
| Bangla | 68.2% | 9.0% | 52.6% | 21.2% |
| Banglish → Google | 66.2% | 9.6% | 49.0% | 20.4% |
| English → Bangla | 66.0% | 8.4% | 50.6% | 20.4% |
| English (direct) | 63.6% | 9.4% | 44.4% | 23.0% |
| Messy Banglish → Google | 60.2% | 17.8% | 41.2% | 25.8% |
| Banglish → Qwen | 27.6% | 22.4% | 16.6% | 17.0% |
| Banglish (direct) | 22.8% | 22.6% | 10.4% | 32.2% |
| Bangla, no passages | 20.2% | 38.8% | 5.8% | 60.0% |

Paired McNemar tests with Holm correction compare each form with Bangla for the same model:
- Banglish → Google and English → Bangla are **not significantly different** from Bangla after Holm correction,
  for either model. This does not mean they are equal: after Google conversion Qwen loses 3.6 points of correct
  answers (95% CI −6.2 to −1.0), a small loss that does not survive the correction for 28 tests.
- Direct Banglish and the Qwen converter lose correct answers significantly, for both models.

**3. A small detector is fast but weak, and LLM judges work well.** These are the results on 154 hand-labelled
answers, of which 19 are hallucinations:

| Checker | Hallucinations caught | F1 | Time per answer |
|---|---|---|---|
| gpt-oss-120b (Groq) | 15 of 19 | 0.86 | about 0.4 s |
| GPT-4.1 mini | 13 of 19 | 0.79 | about 0.6 s |
| BanglaBERT detector (3 seeds) | 3 to 6 of 19 | 0.21–0.31 | about 7 ms |
| Word-overlap rule | 2 of 19 | 0.15 | about 1 ms |

- On its own held-out questions, the BanglaBERT detector reaches AUC 0.77. It does not transfer between answering
  models.
- The gap between the two LLM judges is only 2 answers, so this set cannot rank them.

**4. No significant drift in long chats.** When GPT-4.1 mini judged answers inside 10-item chats, 3 of 100
verdicts changed (McNemar p = 1).

**Main limits**
- One closed collection of about 1,870 passages.
- The Banglish was written by GPT: 20 of the 100 hand-checked messy questions were rewritten by hand.
- One annotator.
- Small hand-labelled sets.

See the paper for details.

## How it works

### The pipeline

```mermaid
flowchart LR
    Q["500 TyDi QA questions"] --> V["Step 2: 7 question forms"]
    V --> S["Search: BGE-M3 + FAISS over about 1,870 Bangla passages"]
    S --> A["Answer: Qwen2.5-3B / Llama-3.1-8B with top 3 passages"]
    A --> G["Grade: F1 + GPT-4.1 mini labels + hand check"]
    G --> T["Tables: Recall@k, CIs, McNemar + Holm"]
    G --> D["Step 5: BanglaBERT detector"]
    D --> C["Step 6: detector vs LLM judges + drift test"]
    G --> C
```

For one question, the system does this:
1. Embed the question with BGE-M3.
2. Find the 3 closest passages in the FAISS index (exact cosine search).
3. Give the passages and the question to the answering model, with a fixed prompt: answer briefly in Bangla, or
   say "জানি না" (I don't know).
4. Grade the answer:
   - token F1 against the gold answers, and
   - a GPT-4.1 mini label, made from the original Bangla question, the gold answers and the model answer.

### How the notebooks fit together

| Notebook | Reads | Writes | Main parts |
|---|---|---|---|
| Step 2: question versions | `1_data/2_sample/` | `1_data/3_question_versions/` | A: GPT writes Banglish, messy Banglish and English · B: Google Input Tools conversion · C: Qwen conversion · D: English back to Bangla via Google Sheets · E: hand edits · F: meaning check |
| Step 1: RAG system (run once per form) | TyDi QA, question versions | `2_index/`, `3_results/<form>/`, `4_comparison/` | 0: settings · 1-2: questions and sample · 3: index · 4: search scores · 5-6: answers · 7: F1 · 7B: GPT judge · 7C: hand check · 9: tables and statistics |
| Step 5: detector | judged answers from `3_results/` | `5_detector/` | A: data and split · B: training helpers · C: experiments E1, E2 · D: summary |
| Step 6: judges | `5_detector/`, hand-check files | `6_judges/`, `7_release/` | A: two test sets · B: LLM judges · C: word overlap and detector · D: comparison · E: drift test · F: release files |

The order is Step 2, then Step 1 for every form, then Step 5, then Step 6.

### Design choices in the code

- **Everything is saved and reused.** Each cell checks Drive first: the question file, sample, index, search
  ranks, answers, scores and labels. A Colab disconnect never loses work.
- **Fingerprints.** Every answer file stores a short hash of the settings: model, prompt, top-k, passages and so
  on. If a setting changes, the notebook refuses to mix old and new answers.
- **Safe writes.** Files are written to a temporary file first and then swapped in, so a crash cannot leave a
  half-written file.
- **No double payment.** The GPT batch id is saved before and after the batch is created, and each Step 6 reply
  is saved as it arrives.
- **Fixed seeds.** Seed 42 for the sample, the splits and the bootstrap. Seeds 42-44 for the detector.
- **Keys only from Colab secrets.** No key is ever written in the code.

## Check the numbers without running anything

Every number in the paper is already in `data/4_comparison/`, `data/5_detector/v2/` or `data/6_judges/`.
You can open these files in any spreadsheet program. No GPU or API key is needed.

| In the paper | File |
|---|---|
| Table 1: the 7 question forms | `data/1_data/3_question_versions/*_500.csv` |
| Meaning check (Section 3.2) | `data/4_comparison/meaning_check_summary.csv` |
| Hand check vs GPT (Section 3.4) | `data/4_comparison/summary_human.json` |
| Memory fallback, 87 shortened answers (Section 3.3) | `data/4_comparison/shortened_passages.csv` |
| Table 2: search scores | `data/4_comparison/retrieval_all_runs.csv` |
| Table 3: correct / incorrect with 95% CIs | `data/4_comparison/confidence_intervals.csv` |
| Table 4: McNemar tests, Holm-corrected | `data/4_comparison/significance_tests.csv` |
| Section 4.4: errors when the passage was found | `data/4_comparison/comparison_all_runs.csv` |
| Table 5: BanglaBERT detector | `data/5_detector/v2/detector_summary.csv` (per seed: `detector_results.csv`) |
| Table 6: checker comparison | `data/6_judges/judge_comparison.csv` |
| Chat-memory drift (Section 4.7) | `data/6_judges/drift_summary.csv`, `drift_by_position.csv` |

To check a number from the raw labels yourself, start from the judged answer files described below. For
example, Llama's correct rate on Bangla questions is the share of `CORRECT` in the `judge_correctness` column of
`data/3_results/bangla/llama3.1-8b/3_gpt_judge/answers_500_judged.csv` (341 of 500 = 68.2%).

## What is in the repo

```
notebooks/
  step1_rag_baseline.ipynb       search, answers, F1, GPT judge, hand check, all comparison tables
  step2_question_versions.ipynb  makes the Banglish / English / converted versions of the 500 questions
  step5_detector.ipynb           trains and tests the BanglaBERT detector
  step6_judges.ipynb             checker comparison and the chat-memory drift test
data/
  1_data/        questions, the 500 sample, the 100 hand-check ids, the question versions
  3_results/     one folder per question form, then one per answering model
  4_comparison/  tables across all runs (what the paper reports)
  5_detector/    detector data and results (v2/ is the version in the paper)
  6_judges/      checker labels, comparison table, drift test
requirements.txt
```

There is no Step 3 or Step 4 notebook. Each question form was run through the Step 1 notebook,
changing only `RUN` and `QUESTION_COL`.

### `data/1_data/`

- `1_raw/questions_all.csv`: all 2,500 Bengali questions from TyDi QA GoldP, train and validation. Three questions
  that appear twice in TyDi QA are merged into one row each.
  - `context` holds the gold passage.
  - `gold_answers` holds every accepted answer, as a JSON list.
- `2_sample/sample_500.csv`: the 500 questions used everywhere, drawn with seed 42.
- `2_sample/human_check_ids_100.csv`: the 100 questions that were checked by hand.
- `3_question_versions/<form>_500.csv`: one file per question form, with the columns `id` and the question in that form.

### `data/3_results/<form>/`

Forms: `bangla`, `banglish_direct`, `banglish_google`, `banglish_messy_google`, `banglish_qwen`,
`english_direct`, `english_translated`, plus `banglish_messy` (messy Banglish searched directly; search only,
so it has `1_search/` but no answers). Each form has the following.

- `1_search/ranks_sample500.csv`: the rank (1-10) of the gold passage for each question. It is empty if the
  passage was not in the top 10.
- `<model>/run_info.json`: the exact settings, the prompt and the library versions for that run.
- `<model>/2_answers/answers_500.csv`: the model answers and the 3 retrieved passages.
  - `gold_passage_retrieved` says whether the gold passage was among the 3.
  - `passages_shortened` is True for the few Llama answers whose passages were cut to 1,000 tokens because the
    prompt did not fit in GPU memory.
- `<model>/2_answers/answers_500_scored.csv`: the same rows, plus token F1 and an F1-based category.
- `<model>/3_gpt_judge/answers_500_judged.csv`: the same rows, plus GPT-4.1 mini's label in `judge_correctness`.
  - The labels are CORRECT, PARTIAL, INCORRECT or ABSTAINED.
  - In the paper, a hallucination is an answer labelled INCORRECT.
  - The judge saw the original Bangla question, the gold answers and the model answer. It did not see the passages.
- `<model>/3_gpt_judge/judge_info.json`: the judge prompt and the exact model version (`gpt-4.1-mini-2025-04-14`).
- `<model>/4_human_check/human_check_100.csv` (Bangla form only): the author's labels in `human_label`,
  made without seeing GPT's labels.
- `<model>_no_retrieval/` (Bangla form only): closed-book answers with no passages.

### `data/4_comparison/`

| File | What it holds |
|---|---|
| `retrieval_all_runs.csv` | Recall@1/3/5/10 and MRR@10 per question form (500 questions) |
| `comparison_all_runs.csv` | one row per form and model: F1, GPT label shares, splits by whether the passage was found |
| `confidence_intervals.csv` | correct and incorrect rates with bootstrap 95% CIs (2,000 resamples) |
| `significance_tests.csv` | paired McNemar tests against the Bangla run of the same model; 28 tests, Holm-corrected |
| `all_runs_per_question.csv` | one row per question, every form and model side by side |
| `shortened_passages.csv` | how many answers used shortened passages, and their GPT labels |
| `meaning_check_summary.csv` | the author's meaning check of the GPT-written Banglish and English |
| `summary_*.json` | the same numbers as JSON, as written by the notebooks |

### `data/5_detector/`

- `detector_data.csv`: every RAG answer that GPT labelled CORRECT (label 0) or INCORRECT (label 1).
  - The `split` column is `train`, `val`, `test` or `human`.
  - The split is by question, and the 100 hand-check questions form the `human` split.
- `v2/detector_results.csv`, `v2/detector_summary.csv`, `v2/predictions/`: the results reported in the paper,
  for 3 seeds.
- The files directly in `5_detector/` outside `v2/`, and `5_detector/1_data/`, are from a first version of the
  detector. That version kept the start of the passages instead of the sentences closest to the answer. It is
  not used in the paper and is kept only for reference.

### `data/6_judges/`

- `labels__<checker>__<set>.csv`: each LLM judge's raw reply, its parsed verdict (1 = hallucinated), and the time
  and tokens for each item.
- `judge_comparison.csv`: accuracy, precision, recall, F1 and Cohen's kappa for every checker, plus time per answer.
  - `human_set` (154 answers) is scored against the author's labels.
  - `test` (300 answers) is scored against GPT-4.1 mini's labels.
- `drift__long_chat.csv`, `drift_summary.csv`, `drift_by_position.csv`: GPT-4.1 mini judging 100 answers again
  inside 10-item chats.

## Running it in Colab

The notebooks are written for **Google Colab with a T4 GPU**. They read and write a folder on Google Drive.
There are two ways to run them.

### Setup (both ways)

1. Download or clone this repo.
2. In Google Drive, make the folder `MyDrive/bangla_rag_paper/`.
3. Copy the folders inside `data/` into it. You should get `bangla_rag_paper/1_data/`, `3_results/`,
   `4_comparison/`, `5_detector/` and `6_judges/`.
4. Open Colab ([colab.research.google.com](https://colab.research.google.com)) and upload a notebook from
   `notebooks/` with File → Upload notebook.
5. Go to Runtime → Change runtime type → **T4 GPU**.
6. Add the secrets: click the key icon on the left, add each name and value, and switch on notebook access.

| Secret | Needed for |
|---|---|
| `OPENAI_API_KEY` | GPT-4.1 mini (Step 1 Section 7B, Step 2 Part A, Step 6) |
| `HF_TOKEN` | Llama 3.1 (accept its licence on Hugging Face first); not needed to rebuild the tables |
| `GROQ_API_KEY` | gpt-oss-120b (Step 6); not needed to rebuild the tables |

### Way A: rebuild every table from the saved results (about 15-30 minutes, no paid calls)

All answers and labels are already in `data/`, so the notebooks load them instead of calling any model or API.

1. Add `OPENAI_API_KEY` as a secret. If you don't have a key, any text works: no call is made, because every
   label is already saved.
2. Open `step1_rag_baseline.ipynb` and choose Runtime → Run all.
   - It rebuilds the search index (the index is not in the repo because it is large) and checks it against the
     saved search results.
   - It skips the answering models, because all 500 answers are saved.
   - It rebuilds every table in `4_comparison/`.
3. Open `step5_detector.ipynb` and choose Run all. Every training run is listed as "Already done", and the summary
   table is rebuilt.
4. Open `step6_judges.ipynb` and choose Run all. It rebuilds `judge_comparison.csv` and the drift test from the
   saved replies.
5. Compare the new files in Drive with the ones in this repo, or with the paper's tables (see the table above).

Don't run Step 2 in Way A. The question versions are already saved, and its Part A would ask GPT to write them
again.

### Way B: run everything from scratch

This makes new answers and labels. It needs real keys and takes a few hours, and the GPT calls cost a few US
dollars. Delete the result folders you want to make again, then run:

1. **Step 2** makes the question versions.
   - Part D needs Google Sheets by hand.
   - Part E needs the messy Banglish file edited by hand. The instructions are in the notebook.
2. **Step 1** runs once per question form.
   - For the Bangla run, use it as it is.
   - For every other form, change `RUN` and `QUESTION_COL` in cell 0.5. The table at the top of Step 2 lists each
     pair, for example `banglish_google` and `question_converted`.
   - After the last form, run Section 9 again, so the tables include every form.
3. **Step 5** trains the detector: 3 seeds for each model, plus the cross-model runs.
4. **Step 6** runs the checker comparison and the drift test.

Every notebook saves as it goes. If Colab disconnects, run all cells again and it continues where it stopped.

**Time.** One question form takes about 20-30 minutes with Qwen and 40-60 minutes with Llama on a T4. Each
detector run takes 5-15 minutes.

**Will Way B match exactly?**
- Search, F1 and all the statistics are deterministic.
- Answers use greedy decoding, but a different GPU or library version can still change a few of them.
- Hosted LLM judges can change, or be retired by their provider. That is why every label used in the paper is
  included, and why Way A exists.

Library versions used are in `requirements.txt`.

## Licence

- **Code** (the notebooks): MIT, see `LICENSE`.
- **Data**: CC BY-SA 4.0.
  - The questions and passages come from TyDi QA (Clark et al., 2020), which Google released under Apache 2.0.
  - The passages are Wikipedia text (CC BY-SA).
  - The Banglish and English versions, model answers and labels were made for this work.

## Citation

If you use this code or data, please cite the paper (citation to be added after publication).