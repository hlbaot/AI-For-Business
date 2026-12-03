# Study in Japan text analysis

## Folder layout

- `data/study_in_japan_input.csv` is the only input file.
- `run_tfidf_lda_analysis.py` filters eligible records, writes a clean copy, and runs TF-IDF/LDA.
- `outputs/` contains all generated data tables, the cleaning audit, and six charts. Running the script again replaces these outputs.

The input already contains the anonymized and segmented `text_model` columns. The script checks eligibility, required text, category values, duplicate IDs, and exact duplicate anonymized comments. It does not redo Vietnamese segmentation or create `text_model` from raw comments.

## Run

From this folder, install dependencies once and run the analysis:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_tfidf_lda_analysis.py
```

To write only the cleaned CSV and row-level cleaning audit, run:

```bash
python run_tfidf_lda_analysis.py --clean-only
```

## Generated files

- `outputs/study_in_japan_cleaned.csv`: records retained by the cleaning rules.
- `outputs/data_cleaning_audit.csv`: kept/dropped decision and reason for every input row.
- `outputs/tfidf_results_final.csv`: ranked TF-IDF terms by group.
- `outputs/lda_evaluation.csv`: coherence, diversity, and perplexity for K=2 through K=6.
- `outputs/lda_document_topics.csv`: dominant topic and per-topic probability for every retained record.
- `outputs/lda_topic_keywords.csv`: top ten terms and probabilities for each selected topic.
- `outputs/charts/`: six distribution, TF-IDF, and LDA charts.
- `outputs/run_summary.txt`: input path, row counts, selected K, and output locations.

The current input retains all 544 supplied rows. The cleaning audit records each row as kept; no further rows were removed.
