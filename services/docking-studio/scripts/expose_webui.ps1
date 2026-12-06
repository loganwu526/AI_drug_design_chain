param(
    [int]$Port = 8088,
    [ValidateSet("firewall", "ssh-tunnel", "cloudflared")]
    [string]$Mode = "ssh-tunnel"
)

$ErrorActionPreference = "Stop"

if ($Mode -eq "firewall") {
    Write-Host "新增 Windows 防火牆規則，允許 TCP Port $Port 跨網段連線..." -ForegroundColor Cyan
    New-NetFirewallRule `
        -DisplayName "BioNeMo Drug Discovery WebUI (Port $Port)" `
        -Direction Inbound `
        -LocalPort $Port `
        -Protocol TCP `
        -Action Allow `
        -Profile Any | Out-Null
    Write-Host "完成！請確認伺服器是以 'python cli.py serve --public --port $Port --token <你的密碼>' 啟動。" -ForegroundColor Green
    exit 0
}

if ($Mode -eq "cloudflared") {
    $localCf = Join-Path (Split-Path $PSScriptRoot -Parent) "bin\cloudflared.exe"
    $cf = if (Test-Path $localCf) { $localCf } else { (Get-Command cloudflared -ErrorAction SilentlyContinue).Source }
    if (-not $cf) {
        Write-Host "未找到 cloudflared，請先執行: winget install Cloudflare.cloudflared" -ForegroundColor Yellow
        exit 1
    }
    Write-Host "正在建立 Cloudflare Quick Tunnel (HTTPS) -> http://127.0.0.1:$Port ..." -ForegroundColor Cyan
    & $cf tunnel --url "http://127.0.0.1:$Port"
    exit 0
}

if ($Mode -eq "ssh-tunnel") {
    Write-Host "正在透過 Windows 內建 OpenSSH 建立免費 HTTPS 加密通道 (localhost.run)..." -ForegroundColor Cyan
    Write-Host "建議先以 --token 設定存取密碼，再將下方產生的 https://*.lhr.life 網址分享給外部使用者。" -ForegroundColor Yellow
    & ssh -o StrictHostKeyChecking=no -R "80:127.0.0.1:$Port" nokey@localhost.run
}
