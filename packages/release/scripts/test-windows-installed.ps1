param(
  [Parameter(Mandatory = $true)][string]$Directory,
  [Parameter(Mandatory = $true)][string]$Version,
  [ValidateSet('windows-x64-msvc', 'windows-arm64-msvc')][string]$HostId = 'windows-x64-msvc',
  [switch]$RequireSignature
)
$ErrorActionPreference = 'Stop'
$Directory = [IO.Path]::GetFullPath($Directory)
if (-not $PSBoundParameters.ContainsKey('HostId') -and
    (Test-Path -LiteralPath (Join-Path $Directory 'desktop-windows-arm64-msvc.artifact.json') -PathType Leaf) -and
    -not (Test-Path -LiteralPath (Join-Path $Directory 'desktop-windows-x64-msvc.artifact.json') -PathType Leaf)) {
  $HostId = 'windows-arm64-msvc'
}
$installation = Join-Path $env:LOCALAPPDATA 'Programs\Magnitude'
if (Test-Path -LiteralPath $installation) { throw 'Installed acceptance requires a disposable Windows consumer without Magnitude installed.' }
if ($RequireSignature -and [string]::IsNullOrWhiteSpace($env:MAGNITUDE_WINDOWS_PUBLISHER)) { throw 'Missing expected Windows publisher.' }

function AssertSignature([string]$Path, [switch]$AllowMicrosoftRuntime, [switch]$AllowTrustedVendor) {
  if (!$RequireSignature) { return }
  $publisher = $env:MAGNITUDE_WINDOWS_PUBLISHER
  $signature = Get-AuthenticodeSignature -LiteralPath $Path
  if ($signature.Status -ne 'Valid' -or !$signature.TimeStamperCertificate) {
    throw "Invalid or untimestamped Authenticode signature: $Path (status=$($signature.Status))"
  }
  $signer = $signature.SignerCertificate.GetNameInfo([Security.Cryptography.X509Certificates.X509NameType]::SimpleName, $false)
  if ($AllowMicrosoftRuntime -and [IO.Path]::GetFileName($Path) -match '^(msvcp140(_[12]|_atomic_wait|_codecvt_ids)?|vcruntime140(_1|_threads)?|concrt140)\.dll$' -and
      $signer -cmatch '^(Microsoft Windows( Software Compatibility Publisher)?|Microsoft Corporation)$') {
    return
  }
  if ($AllowTrustedVendor -and $signer -cmatch '^Microsoft Windows') {
    return
  }
  if ($signer -cne $publisher) {
    throw "Unexpected publisher '$signer' (expected '$publisher'): $Path"
  }
}

$desktopId = "desktop-$HostId"
$record = Get-Content -Raw -LiteralPath (Join-Path $Directory "$desktopId.artifact.json") | ConvertFrom-Json
if ($record.id -ne $desktopId -or $record.filename -ne [IO.Path]::GetFileName($record.filename)) {
  throw 'Unexpected installer artifact identity.'
}
$installer = Join-Path $Directory $record.filename
if ((Get-Item -LiteralPath $installer).Length -ne $record.bytes -or
    (Get-FileHash -LiteralPath $installer -Algorithm SHA256).Hash.ToLowerInvariant() -cne $record.sha256) {
  throw 'Installer artifact bytes changed.'
}
AssertSignature $installer
$process = Start-Process -FilePath $installer -ArgumentList '/S' -Wait -PassThru
if ($process.ExitCode -ne 0) { throw "Installer exited $($process.ExitCode)." }
$ownedInstalled = @(
  'Magnitude.exe',
  'resources\magnitude.exe',
  'resources\magnitude-service.exe',
  'resources\magnitude-launcher.exe',
  'resources\desktop-host.node',
  'Uninstall Magnitude.exe'
)
foreach ($relative in $ownedInstalled) {
  $file = Join-Path $installation $relative
  if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing installed file: $relative" }
  AssertSignature $file
}
# Ensure zero unsigned executables/DLLs/native addons exist anywhere in the installed desktop tree
# (including Electron's ffmpeg.dll, dxcompiler.dll, libEGL.dll, libGLESv2.dll, vk_swiftshader.dll, vulkan-1.dll).
$ownedSet = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
foreach ($relative in $ownedInstalled) { [void]$ownedSet.Add((Join-Path $installation $relative)) }
foreach ($binary in Get-ChildItem -LiteralPath $installation -Recurse -File | Where-Object { $_.Extension -match '^\.(exe|dll|node)$' }) {
  if ($ownedSet.Contains($binary.FullName)) { continue }
  AssertSignature $binary.FullName -AllowTrustedVendor
}
$registered = Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\MagnitudeDesktop'
if ($registered.DisplayVersion -cne $Version) { throw 'Installed registration version mismatch.' }
$cliVersion = & (Join-Path $installation 'resources\magnitude.exe') --version
if ($LASTEXITCODE -ne 0 -or $cliVersion.Trim() -cne $Version) { throw 'Installed CLI version mismatch.' }
$doctorOutput = (& (Join-Path $installation 'resources\magnitude-service.exe') doctor) -join "`n"
if ($LASTEXITCODE -ne 0 -or $doctorOutput -notmatch '(?m)^path:\s*(.+)$') {
  throw 'Installed service doctor did not report extracted ripgrep path.'
}
$extractedRg = $Matches[1].Trim()
if (!(Test-Path -LiteralPath $extractedRg -PathType Leaf)) { throw "Extracted ripgrep missing: $extractedRg" }
AssertSignature $extractedRg

$scratch = Join-Path ([IO.Path]::GetTempPath()) ('magnitude-installed-consumer-' + [guid]::NewGuid())
New-Item -ItemType Directory $scratch | Out-Null
try {
  foreach ($kind in @('cli', 'acn', 'icn-base')) {
    & tar.exe -xzf (Join-Path $Directory "magnitude-$kind-$HostId.tar.gz") -C $scratch
    if ($LASTEXITCODE -ne 0) { throw "Could not extract accepted $kind archive." }
  }
  $engine = Join-Path $scratch 'bin\magnitude-inference.exe'
  if (!(Test-Path -LiteralPath $engine -PathType Leaf)) { throw 'Missing accepted inference executable.' }
  AssertSignature $engine
  # MSVC CRT DLLs must be app-local beside magnitude-inference.exe in bin\ so the Windows PE loader
  # binds them ahead of any older copy in System32 (PATH is searched after System32).
  foreach ($requiredCrt in @('msvcp140.dll', 'vcruntime140.dll')) {
    if (!(Test-Path -LiteralPath (Join-Path $scratch "bin\$requiredCrt") -PathType Leaf)) {
      throw "Missing app-local MSVC runtime library beside magnitude-inference.exe: bin\$requiredCrt"
    }
  }
  foreach ($library in Get-ChildItem -LiteralPath (Join-Path $scratch 'bin') -Filter '*.dll' -File) {
    AssertSignature $library.FullName -AllowMicrosoftRuntime
  }
  foreach ($library in Get-ChildItem -LiteralPath (Join-Path $scratch 'runtime') -Filter '*.dll' -File) {
    # NVIDIA publishes the NVRTC redistributable without Authenticode signatures; the build
    # verifies its pinned archive digest and ships the libraries unmodified.
    if ($library.Name -match '^nvrtc(-builtins)?64_\d+(_0)?\.dll$') { continue }
    AssertSignature $library.FullName -AllowMicrosoftRuntime
  }
  foreach ($pair in @(@('magnitude-cli.exe', 'magnitude.exe'), @('magnitude-service.exe', 'magnitude-service.exe'))) {
    $accepted = (Get-FileHash -LiteralPath (Join-Path $scratch "bin\$($pair[0])") -Algorithm SHA256).Hash
    $installed = (Get-FileHash -LiteralPath (Join-Path $installation "resources\$($pair[1])") -Algorithm SHA256).Hash
    if ($accepted -cne $installed) { throw 'Installed executable differs from its accepted archive.' }
  }
} finally {
  Remove-Item -LiteralPath $scratch -Recurse -Force
}
$uninstall = Start-Process -FilePath (Join-Path $installation 'Uninstall Magnitude.exe') -ArgumentList '/S' -Wait -PassThru
if ($uninstall.ExitCode -ne 0) { throw "Uninstaller exited $($uninstall.ExitCode)." }
# NSIS's self-copy completes removal in a separate process.
$deadline = [DateTime]::UtcNow.AddSeconds(30)
while ((Test-Path -LiteralPath $installation) -and [DateTime]::UtcNow -lt $deadline) { Start-Sleep -Milliseconds 200 }
if (Test-Path -LiteralPath $installation) { throw 'Installed payload remained after uninstall.' }
if (Test-Path 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\MagnitudeDesktop') { throw 'Uninstall registration remained.' }
Write-Output 'PASS accepted installer integrity, installed versions and bytes, and native uninstall'
if ($RequireSignature) { Write-Output 'PASS expected publisher and timestamp on installer, installed code, and uninstaller' }
