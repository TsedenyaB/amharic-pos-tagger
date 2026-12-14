# Presentation (deliverable 10)

Put the slide deck here (e.g. `presentation/Amharic_POS_Tagger.pptx` or `.pdf`).

Suggested live-demo script:

1. Worked Viterbi example:
   `python src/worked_example.py`. It prints the π/A/B tables, the V and backpointer
   matrices, and the backtrack for "ጉባኤው ዛሬ ተጠናቀቀ ።", and it asserts that the
   hand trace and the code agree. The full trace is in `results/task3_worked_example.md`.
2. Tagger, command line:
   `python src/tagger.py "ጉባኤው ዛሬ ተጠናቀቀ ።"` (unknown words are marked with `*`).
3. Tagger, GUI: `python src/tagger.py --gui`.
4. Results: `results/task5_summary.csv` (HMM vs baseline), `results/task5_confusion_matrix.png`,
   `results/task2_A_heatmap.png`.
