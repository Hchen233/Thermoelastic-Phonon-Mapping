$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    python test_project.py
    if ($LASTEXITCODE -ne 0) { throw 'Manuscript validation failed' }
    python evaluate.py
    if ($LASTEXITCODE -ne 0) { throw 'Manuscript evaluation failed' }
} finally {
    Pop-Location
}
