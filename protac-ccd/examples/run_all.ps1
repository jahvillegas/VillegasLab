# Runs the whole tour. From the protac-ccd folder:  .\examples\run_all.ps1
$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force -Path output | Out-Null

Write-Host "`n=== 1. self-test (no PDB needed) ===" -ForegroundColor Cyan
python protac_ccd.py selftest --spec specs/synthetic_8joint.json

Write-Host "`n=== 2. build a control file from a PDB + three anchors ===" -ForegroundColor Cyan
python protac_ccd.py make-spec --pdb data/5t35.pdb --chain D --resname 759 --resseq 301 `
    --anchors CAB CL1 NBJ --out specs/my_mz1.json

Write-Host "`n=== 3. what did we get ===" -ForegroundColor Cyan
python protac_ccd.py info --spec specs/my_mz1.json

Write-Host "`n=== 4. close from the fully extended linker ===" -ForegroundColor Cyan
python protac_ccd.py close --spec specs/my_mz1.json --start extended `
    --out output/mz1_closed.pdb --trajectory output/mz1_search.pdb

Write-Host "`n=== 5. how many DISTINCT conformations close the same target ===" -ForegroundColor Cyan
python protac_ccd.py sample --spec specs/my_mz1.json --trials 60 --seed 1 `
    --out output/mz1_conformations.pdb --csv output/mz1_sample.csv

Write-Host "`n=== 6. a target that is provably out of reach (chain H copy) ===" -ForegroundColor Cyan
python protac_ccd.py close --spec specs/my_mz1.json --start extended `
    --targets-pdb data/5t35.pdb --targets-chain H --targets-resname 759 --targets-resseq 301
Write-Host "   (exit code $LASTEXITCODE = refused, which is correct here)" -ForegroundColor DarkGray

Write-Host "`n=== 7. bad anchors are rejected with advice ===" -ForegroundColor Cyan
python protac_ccd.py make-spec --pdb data/5t35.pdb --chain D --resname 759 --resseq 301 `
    --anchors CAB CL1 CAA --out output/should_not_exist.json

Write-Host "`n=== 8. a second ligand: RN6 from 6BOY ===" -ForegroundColor Cyan
python protac_ccd.py make-spec --pdb data/6boy.pdb --chain B --resname RN6 --resseq 502 `
    --anchors C C39 N6 --out specs/my_rn6.json
python protac_ccd.py sample --spec specs/my_rn6.json --trials 40 --seed 2 `
    --out output/rn6_conformations.pdb

Write-Host "`nDone. Structures are in .\output\" -ForegroundColor Green
