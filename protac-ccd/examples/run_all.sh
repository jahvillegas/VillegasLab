#!/usr/bin/env bash
# Runs the whole tour. From the protac-ccd folder:  bash examples/run_all.sh
set +e
mkdir -p output

echo; echo "=== 1. self-test (no PDB needed) ==="
python protac_ccd.py selftest --spec specs/synthetic_8joint.json

echo; echo "=== 2. build a control file from a PDB + three anchors ==="
python protac_ccd.py make-spec --pdb data/5t35.pdb --chain D --resname 759 --resseq 301 \
    --anchors CAB CL1 NBJ --out specs/my_mz1.json

echo; echo "=== 3. what did we get ==="
python protac_ccd.py info --spec specs/my_mz1.json

echo; echo "=== 4. close from the fully extended linker ==="
python protac_ccd.py close --spec specs/my_mz1.json --start extended \
    --out output/mz1_closed.pdb --trajectory output/mz1_search.pdb

echo; echo "=== 5. how many DISTINCT conformations close the same target ==="
python protac_ccd.py sample --spec specs/my_mz1.json --trials 60 --seed 1 \
    --out output/mz1_conformations.pdb --csv output/mz1_sample.csv

echo; echo "=== 6. a target that is provably out of reach (chain H copy) ==="
python protac_ccd.py close --spec specs/my_mz1.json --start extended \
    --targets-pdb data/5t35.pdb --targets-chain H --targets-resname 759 --targets-resseq 301
echo "   (exit code $? = refused, which is correct here)"

echo; echo "=== 7. bad anchors are rejected with advice ==="
python protac_ccd.py make-spec --pdb data/5t35.pdb --chain D --resname 759 --resseq 301 \
    --anchors CAB CL1 CAA --out output/should_not_exist.json

echo; echo "=== 8. a second ligand: RN6 from 6BOY ==="
python protac_ccd.py make-spec --pdb data/6boy.pdb --chain B --resname RN6 --resseq 502 \
    --anchors C C39 N6 --out specs/my_rn6.json
python protac_ccd.py sample --spec specs/my_rn6.json --trials 40 --seed 2 \
    --out output/rn6_conformations.pdb

echo; echo "Done. Structures are in ./output/"
