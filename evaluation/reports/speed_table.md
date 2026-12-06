# Speed table

Made by `evaluation/speed_table.py` on 2026-11-08 13:25: GPU NVIDIA RTX A6000, Linux, Ollama at http://127.0.0.1:11434. Each row: 4 whole-lesson jobs (th-dna, th-magnet, en-dna, en-magnet), 6 items each, one repair round, seed 0, models already loaded (one untimed warm-up job per row), nothing else on the GPU.

| Configuration | Seconds per job | vs first row | Seconds per passed item | Generate | Check | Repair | Prompt tokens per call | Generation tokens/s | Prompt tokens/s | Pass rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Typhoon 4B Q4, full prompt, all checks (baseline) | 29.8 | 1.00× | 6.6 | 9.8 | 11.1 | 8.6 | 1,905 | 141.6 | 16,416 | 75% |
| same, closed-book check off | 24.1 | 0.81× | 4.8 | 10.6 | 7.2 | 6.3 | 1,906 | 138.3 | 20,808 | 83% |
| same, verifier off (code checks only) | 11.9 | 0.40× | 2.0 | 10.5 | 0.2 | 1.1 | 1,844 | 139.5 | 21,785 | 100% |
| fine-tuned Q4, short prompt, all checks | 28.0 | 0.94× | 5.9 | 8.7 | 9.8 | 9.5 | 694 | 151.4 | 23,628 | 79% |
| fine-tuned Q8, short prompt, all checks | 36.6 | 1.23× | 7.0 | 13.3 | 14.4 | 8.8 | 719 | 106.6 | 12,641 | 88% |
| fine-tuned Q4, short prompt, verifier off | 9.6 | 0.32× | 1.7 | 8.7 | 0.2 | 0.6 | 685 | 154.5 | 9,055 | 96% |

Generate, Check and Repair are seconds per job (the repair round regenerates and re-checks the failed slots). Pass rate: items passing every reject check after the repair round; without the verifier only the code checks can fail, so its pass rate is not comparable with the others.

## Cold start

Model load seconds in each row's warm-up job (the first job after the models were unloaded):

| Configuration | Generator load (s) | Check-stage seconds by part |
|---|---:|---|
| Typhoon 4B Q4, full prompt, all checks (baseline) | 0.1 | evidence 0.0, surface 0.0, verify 5.7, closed_book 4.0, duplicate 0.2 |
| same, closed-book check off | 0.1 | evidence 0.0, surface 0.0, verify 5.2, duplicate 0.1 |
| same, verifier off (code checks only) | 0.1 | evidence 0.0, surface 0.0, duplicate 0.2 |
| fine-tuned Q4, short prompt, all checks | 0.0 | evidence 0.0, surface 0.0, verify 5.5, closed_book 4.3, duplicate 0.2 |
| fine-tuned Q8, short prompt, all checks | 15.0 | evidence 0.0, surface 0.0, verify 6.3, closed_book 4.2, duplicate 0.2 |
| fine-tuned Q4, short prompt, verifier off | 11.9 | evidence 0.0, surface 0.0, duplicate 0.2 |
