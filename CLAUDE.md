@AGENTS.md

# Project

CSE752 research project (MSCSE, BRAC University). Work is Python and notebook based.

## Conventions

- Datasets go in `data/` and are never committed. Do not read raw data or Parquet files; work from a schema or a summary.
- Trained weights go in `models/` or `checkpoints/`, run outputs in `outputs/`. All are gitignored.
- Keep reusable logic in `.py` modules and import it from notebooks.
- Set and record random seeds for every reported result.
