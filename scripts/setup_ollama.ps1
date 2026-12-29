<#
.SYNOPSIS
Verify a downloaded PromptOptimiser GGUF export bundle and register it in local Ollama.

.EXAMPLE
.\scripts\setup_ollama.ps1 -BundleDir "$HOME\Downloads\1.7b-bf16-rslora-v3-e2-s42"
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$BundleDir,
    [string]$ModelName = "prompt-optimiser",
    [switch]$SkipSmoke
)

$ErrorActionPreference = "Stop"

$dir = Resolve-Path -LiteralPath $BundleDir
$sumsPath = Join-Path $dir "SHA256SUMS"
$modelfile = Join-Path $dir "Modelfile"

if (-not (Test-Path -LiteralPath $modelfile -PathType Leaf)) {
    throw "Modelfile not found in $dir"
}

if (Test-Path -LiteralPath $sumsPath -PathType Leaf) {
    Write-Host "Verifying SHA256SUMS in $dir..."
    foreach ($line in Get-Content -LiteralPath $sumsPath) {
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        $parts = $line.Trim() -split "\s+", 2
        if ($parts.Length -ne 2) { continue }
        $expected = $parts[0].ToLowerInvariant()
        $rel = $parts[1].Trim()
        $target = Join-Path $dir $rel
        if (-not (Test-Path -LiteralPath $target -PathType Leaf)) {
            throw "Missing file listed in SHA256SUMS: $rel"
        }
        $actual = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $expected) {
            throw "SHA-256 mismatch for $rel (expected $expected, got $actual)"
        }
        Write-Host "  OK  $rel"
    }
}

$ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollamaCmd) {
    throw "Ollama is not installed or not on PATH. Install from https://ollama.com/download and re-run."
}

Push-Location -LiteralPath $dir
try {
    Write-Host "Creating Ollama model '$ModelName' from Modelfile..."
    & ollama create $ModelName -f $modelfile
    if ($LASTEXITCODE -ne 0) { throw "ollama create failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}

if (-not $SkipSmoke) {
    Write-Host "Running Qwen3 non-thinking smoke check..."
    $payload = '{"history":[{"role":"user","text":"Please standardize naming across the whole tree."}],"attachments":[],"message":"unchanged except under `src/ui`"}'
    & ollama run $ModelName --think=false $payload
}

Write-Host ""
Write-Host "Ready! Launch the local workbench with:"
Write-Host "  .\training_lab\Launch.ps1 ui --backend ollama --model $ModelName"
