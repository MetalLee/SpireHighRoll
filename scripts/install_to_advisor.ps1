[CmdletBinding(DefaultParameterSetName='Install')]
param(
    [Parameter(Mandatory=$true,ParameterSetName='Install',Position=0)][string]$Model,
    [Parameter(Mandatory=$true,ParameterSetName='Restore')][switch]$RestoreBase
)
$ErrorActionPreference = 'Stop'
$dir = Join-Path $env:LOCALAPPDATA 'SpireAdvisor\models'
New-Item -ItemType Directory -Path $dir -Force | Out-Null
$target = Join-Path $dir 'IRONCLAD-S49-v41954-ema.pt'
$base = "$target.base.bak"
if ($RestoreBase) {
    if (!(Test-Path -LiteralPath $base -PathType Leaf)) { throw 'No original model backup found.' }
    $source = $base
} else {
    if (!(Test-Path -LiteralPath $Model -PathType Leaf)) { throw 'Expected a model file.' }
    $source = (Get-Item -LiteralPath $Model).FullName
    if ([IO.Path]::GetExtension($source) -ne '.pt' -or (Get-Item -LiteralPath $source).Length -eq 0) {
        throw 'Expected a nonempty .pt model.'
    }
}
$tmp = "$target.tmp"
Copy-Item -LiteralPath $source -Destination $tmp -Force
if (Test-Path -LiteralPath $target -PathType Leaf) {
    if (!(Test-Path -LiteralPath $base)) { Copy-Item -LiteralPath $target -Destination $base }
    [IO.File]::Replace($tmp, $target, "$target.previous.bak")
} else {
    [IO.File]::Move($tmp, $target)
}
Get-FileHash -LiteralPath $target -Algorithm SHA256
