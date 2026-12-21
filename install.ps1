# Windows PowerShell (5.1 or 7+):  .\install.ps1 [PROJECT_DIR] [options]   (see install.py for options)
$py = Get-Command py -ErrorAction SilentlyContinue
$pyArgs = @("-3")
if (-not $py) { $py = Get-Command python -ErrorAction SilentlyContinue; $pyArgs = @() }
if (-not $py) { Write-Error "Python 3.9+ is needed: https://www.python.org/downloads/"; exit 1 }
& $py.Source @pyArgs "$PSScriptRoot\install.py" @args
exit $LASTEXITCODE
