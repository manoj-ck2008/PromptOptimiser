# Local use. Pass a task name and its arguments. Nothing is installed.
param(
    [ValidateSet("demo","edit","ui","audit","review","status","tests","data")]
    [string]$Task = "ui",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArguments
)
$ErrorActionPreference = "Stop"
$BundledPython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if ($env:PROMPT_OPT_PYTHON) {
    $PythonPath = $env:PROMPT_OPT_PYTHON
} elseif (Test-Path -LiteralPath $BundledPython -PathType Leaf) {
    $PythonPath = $BundledPython
} elseif (Get-Command -Name py.exe -ErrorAction SilentlyContinue) {
    $PythonPath = (Get-Command -Name py.exe).Source
} else {
    $PythonPath = (Get-Command -Name python.exe).Source
}
Push-Location -LiteralPath $PSScriptRoot
try {
    switch ($Task) {
        "tests" { & $PythonPath -X utf8 -m unittest discover -s . -p "test_*.py" -v }
        "data"  { & $PythonPath -X utf8 audit.py }
        "ui"    { & $PythonPath -X utf8 web_ui.py @ExtraArguments }
        { $_ -in "demo","edit" } { & $PythonPath -X utf8 local.py $Task @ExtraArguments }
        { $_ -in "audit","review","status" } { & $PythonPath -X utf8 curate.py $Task @ExtraArguments }
    }
    if ($LASTEXITCODE -ne 0) { throw "The local task stopped with exit code $LASTEXITCODE." }
} finally {
    Pop-Location
}
