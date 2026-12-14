# 1. Run main.py with epsilon = 0.1 and wait until it finishes
Write-Host "Running main.py with --epsilon 0.05..." -ForegroundColor Cyan
python .\main.py --epsilon 0.05

# 2. Runs only after the first command finishes
Write-Host "Finished 0.05. Running main.py with --epsilon 0.3..." -ForegroundColor Cyan
python .\main.py --epsilon 0.3

Write-Host "Both runs finished." -ForegroundColor Green