param(
    [string]$RedPitaya = "169.254.101.38",
    [string]$User = "root"
)

$ErrorActionPreference = "Stop"
$Target = "${User}@${RedPitaya}"
$RemoteStaging = "/root/diamondlev-staging"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Creating isolated staging directory on $RedPitaya..."
ssh $Target "rm -rf '$RemoteStaging' && mkdir -p '$RemoteStaging'"
if ($LASTEXITCODE -ne 0) { throw "Could not create Red Pitaya staging directory." }

$Files = @(
    "diamondlev_server.c",
    "Makefile",
    "diamondlev-server.service",
    "install_safe.sh"
)

$UploadPaths = $Files | ForEach-Object { Join-Path $Here $_ }
& scp @UploadPaths "${Target}:${RemoteStaging}/"
if ($LASTEXITCODE -ne 0) { throw "Server deployment upload failed." }

Write-Host "Building, activating, and health-checking the candidate..."
ssh -t $Target "chmod 700 '$RemoteStaging/install_safe.sh' && '$RemoteStaging/install_safe.sh' '$RemoteStaging'"
if ($LASTEXITCODE -ne 0) {
    throw "Deployment failed. The installer restored the previous release."
}

Write-Host "DiamondLev server deployment succeeded."
