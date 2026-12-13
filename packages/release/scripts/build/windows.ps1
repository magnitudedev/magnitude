param(
  [ValidateSet('windows-x64-msvc', 'windows-arm64-msvc')][string]$HostId = 'windows-x64-msvc',
  [Parameter(Mandatory = $true)][string]$CatalogDirectory,
  [Parameter(Mandatory = $true)][string]$OutputDirectory
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$toolchainArch = if ($HostId -eq 'windows-arm64-msvc') { 'arm64' } else { 'amd64' }
. (Join-Path $PSScriptRoot '../../../daemon-management/scripts/windows-toolchain.ps1') -Architecture $toolchainArch
$cmakeRoot = Join-Path $env:VSINSTALLDIR 'Common7\IDE\CommonExtensions\Microsoft\CMake'
$env:CMAKE_GENERATOR = 'Ninja'
$env:PATH = "$(Join-Path $cmakeRoot 'CMake\bin');$(Join-Path $cmakeRoot 'Ninja');$env:PATH"
$env:PATH = "${env:ProgramFiles(x86)}\NSIS;$env:PATH"
foreach ($tool in @('cmake.exe', 'ninja.exe', 'makensis.exe', 'pwsh.exe', 'node.exe', 'bun.exe', 'cargo.exe')) {
  Get-Command $tool -ErrorAction Stop | Out-Null
}

# Node-API headers are a workspace dependency; the matching Windows import library
# is a build input, never an installed application dependency.
$inputDirectory = Join-Path ([IO.Path]::GetTempPath()) ('magnitude-windows-build-' + [guid]::NewGuid())
New-Item -ItemType Directory $inputDirectory | Out-Null
$previousLibrary = $env:MAGNITUDE_NODE_LIBRARY
try {
  if ($env:MAGNITUDE_WINDOWS_DISTRIBUTION -eq 'artifact-signing') {
    . (Join-Path $PSScriptRoot 'windows-signing-setup.ps1') -Directory $inputDirectory
  }
  $nodeVersion = (& node.exe -p process.versions.node).Trim()
  if ($LASTEXITCODE -ne 0) { throw 'Could not determine the Node build version.' }
  $nodeArch = if ($HostId -eq 'windows-arm64-msvc') { 'win-arm64' } else { 'win-x64' }
  $nodeBase = "https://nodejs.org/download/release/v$nodeVersion"
  $library = Join-Path $inputDirectory 'node.lib'
  Invoke-WebRequest -UseBasicParsing "$nodeBase/$nodeArch/node.lib" -OutFile $library
  $checksums = (Invoke-WebRequest -UseBasicParsing "$nodeBase/SHASUMS256.txt").Content
  $checksumPattern = '(?m)^([a-f0-9]{64})\s+' + [regex]::Escape($nodeArch) + '/node\.lib\r?$'
  $checksum = [regex]::Match($checksums, $checksumPattern)
  if (!$checksum.Success -or (Get-FileHash $library -Algorithm SHA256).Hash.ToLowerInvariant() -ne $checksum.Groups[1].Value) {
    throw 'Node import library integrity check failed.'
  }
  $env:MAGNITUDE_NODE_LIBRARY = $library
  if (Get-Command sccache -ErrorAction SilentlyContinue) {
    try { & sccache --start-server } catch {}
  }
  & bun.exe (Join-Path $PSScriptRoot 'host.ts') $HostId $CatalogDirectory $OutputDirectory
  if ($LASTEXITCODE -ne 0) { throw "Windows host build failed with exit $LASTEXITCODE." }
} finally {
  if (Get-Command sccache -ErrorAction SilentlyContinue) {
    try { & sccache --show-stats } catch {}
  }
  $env:MAGNITUDE_NODE_LIBRARY = $previousLibrary
  Remove-Item -LiteralPath $inputDirectory -Recurse -Force
}
