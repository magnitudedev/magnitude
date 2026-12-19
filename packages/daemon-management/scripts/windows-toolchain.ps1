param(
  [Alias("Architecture")]
  [ValidateSet("amd64", "x86", "arm64")]
  [string]$TargetArchitecture = "amd64"
)
$ErrorActionPreference = 'Stop'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path $vswhere)) { throw 'Visual Studio C++ Build Tools are required.' }
$requiredComponent = if ($TargetArchitecture -eq 'arm64') {
  'Microsoft.VisualStudio.Component.VC.Tools.ARM64'
} else {
  'Microsoft.VisualStudio.Component.VC.Tools.x86.x64'
}
$installation = & $vswhere -latest -products '*' -requires $requiredComponent -property installationPath
if (-not $installation) { throw "No Visual Studio $TargetArchitecture C++ toolchain is installed (required component: $requiredComponent)." }
$hostArch = 'amd64'
try {
  if ([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -eq [System.Runtime.InteropServices.Architecture]::Arm64) {
    $hostArch = 'arm64'
  }
} catch {
  if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64' -or $env:PROCESSOR_ARCHITEW6432 -eq 'ARM64') {
    $hostArch = 'arm64'
  }
}
$devCommand = Join-Path $installation 'Common7\Tools\VsDevCmd.bat'
$compilerEnvironment = & $env:ComSpec /d /s /c "`"$devCommand`" -arch=$TargetArchitecture -host_arch=$hostArch >nul && set"
if ($LASTEXITCODE -ne 0 -and $hostArch -eq 'arm64') {
  $compilerEnvironment = & $env:ComSpec /d /s /c "`"$devCommand`" -arch=$TargetArchitecture -host_arch=amd64 >nul && set"
}
if ($LASTEXITCODE -ne 0) { throw "Could not initialize the Visual Studio environment for $TargetArchitecture (host: $hostArch)." }
foreach ($line in $compilerEnvironment) {
  $parts = $line -split '=', 2
  if ($parts.Length -eq 2 -and $parts[0]) { [Environment]::SetEnvironmentVariable($parts[0], $parts[1], 'Process') }
}
