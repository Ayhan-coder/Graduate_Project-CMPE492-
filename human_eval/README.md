# Human Evaluation Analysis Scripts (N = 49)

Statistical analysis and validation scripts for the blinded human evaluation study reported in the CMPE492 thesis (N = 34 main Turkish cohort, N = 9 legacy Turkish pilot, N = 6 English V2 cohort).

- nalyze_human_eval.py — Aggregates blinded A/B tutor preference votes, exact sign tests, clarity ratings, and quiz accuracy.
- alidate_human_eval.py — Validates response schema integrity and cohort consistency.
- sync_v2_from_hpc_stimuli.py — Synchronizes evaluation stimuli from verified HPC experiment outputs.
- nalyze_google_forms_csv.py — Parses exported Google Forms CSV tables (raw participant CSV files are excluded for privacy).
