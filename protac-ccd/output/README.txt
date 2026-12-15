This directory is where protac-ccd writes its results.

When you run a command like:

    python protac_ccd.py close --spec specs/mz1_5t35.json --start extended --out output/closed.pdb

the output PDB, trajectory, and CSV files land here.

Nothing in this directory is tracked by git except this README. The reference
results from the author's own run live in ../example_output/ so you can compare
your output against them.
