# Submission checklist (Phase D)

## Before you submit

1. **Tests and Milestone check**

   ```bash
   python run_submission_check.py
   ```

2. **Report-quality experiment (recommended)**

   ```bash
   python main.py 100 --seed 42
   python run_analysis.py
   ```

   Commit or attach: `simulation_results.csv`, `runtime_benchmark.csv`, `figures/*.png`, `docs/RESULTS.md`.

3. **Report document**

   - Confirm course/date in [FINAL_REPORT.md](FINAL_REPORT.md) (team: Levi Cheptoyek, Cornelius Mulyokela)  
   - Export to PDF if the course requires PDF (Copy → Word/Google Docs → PDF, or Pandoc).

4. **Presentation**

   - Build slides from [PRESENTATION.md](PRESENTATION.md)  
   - Both teammates rehearse split noted in that file.

## GitHub (optional but recommended)

```bash
git add -A
git status   # review — no secrets, no .env
git commit -m "Final submission: Phases A–D complete"
git push origin main
git tag -a v1.0-submission -m "Course project final submission"
git push origin v1.0-submission
```

Replace tag name if your course uses a different convention.

## What to turn in (typical)

| Item | Location |
|------|----------|
| Code | GitHub URL |
| Report | `docs/FINAL_REPORT.md` or PDF export |
| Results | `docs/RESULTS.md` + CSV + figures |
| Short demo | `python main.py 5 --seed 42` |

Confirm exact deliverables with your syllabus.
