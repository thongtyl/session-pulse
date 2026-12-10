$ErrorActionPreference = "Stop"

$src = Split-Path -Parent $MyInvocation.MyCommand.Path
$dst = Join-Path $env:USERPROFILE ".gemini\config\plugins\session-pulse"

New-Item -ItemType Directory -Path $dst -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $src "plugin.json") -Destination (Join-Path $dst "plugin.json") -Force
Copy-Item -LiteralPath (Join-Path $src "assets") -Destination $dst -Recurse -Force
Copy-Item -LiteralPath (Join-Path $src "sidecars") -Destination $dst -Recurse -Force
Copy-Item -LiteralPath (Join-Path $src "skills") -Destination $dst -Recurse -Force

Write-Host "Installed Session Pulse to: $dst" -ForegroundColor Green
Write-Host "Next: Restart Antigravity App (or toggle Session Pulse in Customizations -> Installed)."
