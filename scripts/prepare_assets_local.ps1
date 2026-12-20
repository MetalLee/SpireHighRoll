[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$Install)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$tool = Join-Path $root 'upstream\spirenet\host\tools\prepare_game_dir.py'
$info = Get-Content -LiteralPath (Join-Path $Install 'release_info.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($info.version -ne 'v0.114.0') { throw 'Expected a separate v0.114.0 install.' }
$stage = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
$zip = Join-Path $root 'host_game_v0.114.0.zip'
New-Item -ItemType Directory -Path $stage | Out-Null
try {
    # The pinned preparer validates the assembly and localization SHA256s.
    python $tool $Install --out $stage
    if ($LASTEXITCODE -ne 0) { throw 'Game hash check or preparation failed.' }
    Compress-Archive -Path (Join-Path $stage '*') -DestinationPath $zip -Force
    Get-FileHash -LiteralPath $zip -Algorithm SHA256
} finally {
    if ((Resolve-Path -LiteralPath $stage).Path -eq [IO.Path]::GetFullPath($stage)) {
        Remove-Item -LiteralPath $stage -Recurse -Force
    }
}
