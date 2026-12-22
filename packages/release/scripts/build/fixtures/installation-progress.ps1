param([string]$Installer)
$ErrorActionPreference = 'Stop'
$parseErrors = $null
$tokens = $null
$tree = [Management.Automation.Language.Parser]::ParseFile($Installer, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count -gt 0) { throw ($parseErrors | Out-String) }
# Match `irm ... | iex` / `[scriptblock]::Create((irm ...))`: UTF8.GetString preserves a leading BOM,
# which must NOT be present or PowerShell throws `Unexpected attribute 'CmdletBinding'`.
$rawBytes = [IO.File]::ReadAllBytes($Installer)
if ($rawBytes.Length -ge 3 -and $rawBytes[0] -eq 0xEF -and $rawBytes[1] -eq 0xBB -and $rawBytes[2] -eq 0xBF) {
  throw 'install.ps1 must not start with a UTF-8 BOM.'
}
[void][scriptblock]::Create([Text.Encoding]::UTF8.GetString($rawBytes))
$source = [IO.File]::ReadAllText($Installer)
$start = $source.IndexOf('# Keep status off the success stream.')
$end = $source.IndexOf('function Assert-Publisher', $start)
Invoke-Expression $source.Substring($start, $end - $start)
$openStart = $source.IndexOf('function Open-InstalledDesktop(')
$openEnd = $source.IndexOf("`ntry {", $openStart)
Invoke-Expression $source.Substring($openStart, $openEnd - $openStart)
# The real bootstrap functions are loaded without executing downloads or touching HKCU.
foreach ($name in 'Get-DesktopInstallDirectory', 'Install-MagnitudeCli', 'Install-MagnitudeDesktop') {
  $function = $tree.Find({ param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name }, $false)
  Invoke-Expression $function.Extent.Text
}
& {
  $isWindowsHost = $env:OS -eq 'Windows_NT'
  $drive = if ($env:SystemDrive) { $env:SystemDrive } else { 'C:' }
  $script:FixtureLocation = $drive + '\Apps\Custom Magnitude\'
  # [IO.Path]::GetFullPath treats drive-letter paths as relative on POSIX pwsh hosts.
  $script:FixtureInstall = if ($isWindowsHost) {
    $drive + '\Apps\Custom Magnitude'
  } else {
    [IO.Path]::GetFullPath($script:FixtureLocation).TrimEnd('\', '/')
  }
  $script:FixtureExecutable = Join-Path $script:FixtureInstall 'Magnitude.exe'
  function Get-ItemProperty {
    param($LiteralPath, $ErrorAction)
    if ($LiteralPath -notlike '*\Uninstall\MagnitudeDesktop') { throw "Unexpected registry key: $LiteralPath" }
    [pscustomobject]@{InstallLocation=$script:FixtureLocation}
  }
  function Test-Path {
    param($LiteralPath, $PathType)
    if ($LiteralPath -ne $script:FixtureExecutable -or $PathType -ne 'Leaf') {
      throw "CLI conflict check did not use the registered desktop executable: $LiteralPath"
    }
    return $true
  }
  function Get-Process {
    [pscustomobject]@{Path=($script:FixtureInstall + '\resources\magnitude-service.exe')}
  }
  if ((Get-DesktopInstallDirectory) -ne $script:FixtureInstall) { throw 'Custom desktop path did not resolve.' }
  if ((Install-MagnitudeCli) -notlike '*desktop app is installed*') { throw 'CLI install missed the existing desktop.' }
  try {
    Install-MagnitudeDesktop
    throw 'Desktop installer failed to detect the running custom installation.'
  } catch {
    if ($_.Exception.Message -notlike 'Magnitude is running.*') { throw }
  }
  $script:FixtureLocation = $null
  if ((Get-DesktopInstallDirectory) -ne (Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Programs\Magnitude')) {
    throw 'Desktop path did not fall back when no registration exists.'
  }
  Write-Output 'Windows custom desktop registration checks passed'
}
# Launch selection is checked with fake process/CLI calls; no desktop is actually started.
& {
  $script:LaunchCalls = 0
  $script:TestDesktopSession = 0
  function Get-Process { param($Id) [pscustomobject]@{ SessionId = $script:TestDesktopSession } }
  function Invoke-InstallerProcess {
    param($File, $Arguments, $Label, $Completed, [switch]$Quiet)
    if ($File -ne 'fixture-cli' -or ($Arguments -join ' ') -ne 'app open') { throw 'Unexpected desktop launch.' }
    $script:LaunchCalls++
    if ($script:LaunchCalls -eq 2) { throw 'Fixture launch failure' }
  }
  $savedSsh = $env:SSH_CONNECTION
  try {
    Open-InstalledDesktop 'fixture-cli'
    if ($script:LaunchCalls -ne 0) { throw 'Opened a desktop from a service session.' }
    $script:TestDesktopSession = 1
    $env:SSH_CONNECTION = 'fixture'
    Open-InstalledDesktop 'fixture-cli'
    if ($script:LaunchCalls -ne 0) { throw 'Opened a desktop over SSH.' }
    $env:SSH_CONNECTION = $null
    if ([Environment]::UserInteractive -and -not $env:SSH_CLIENT -and -not $env:SSH_TTY) {
      Open-InstalledDesktop 'fixture-cli'
      Open-InstalledDesktop 'fixture-cli'
      if ($script:LaunchCalls -ne 2) { throw 'Desktop launch was not attempted.' }
    }
  } finally { $env:SSH_CONNECTION = $savedSsh }
}
Start-InstallerProgress 'Downloading app'
$script:InstallerProgress.Interactive = $false
$script:InstallerProgress.Clock = [pscustomobject]@{ Elapsed = [TimeSpan]::FromSeconds(12) }
Update-InstallerProgress 120000000 200000000
Complete-InstallerProgress 'Downloaded app'
Start-InstallerProgress 'Downloading app'
$script:InstallerProgress.Clock = [pscustomobject]@{ Elapsed = [TimeSpan]::FromSeconds(12) }
Update-InstallerProgress 0 200000000
Complete-InstallerProgress 'Finished zero-byte progress check'
Start-InstallerProgress 'Verifying app signature'
$script:InstallerProgress.Clock = [pscustomobject]@{ Elapsed = [TimeSpan]::FromSeconds(12) }
Update-InstallerProgress
Complete-InstallerProgress 'Verified app signature'
$root = Join-Path ([IO.Path]::GetTempPath()) ('magnitude-progress-' + [Guid]::NewGuid().ToString('N'))
$null = New-Item -ItemType Directory $root
try {
  $child = Join-Path $root 'child with spaces.ps1'
  [IO.File]::WriteAllText($child, 'param([string]$Value) if ($Value -cne ''argument with spaces'') { exit 9 }; Start-Sleep -Milliseconds 1200; [Console]::Error.WriteLine(''child output'')')
  $binary = [Diagnostics.Process]::GetCurrentProcess().MainModule.FileName
  Invoke-InstallerProcess $binary @('-NoLogo', '-NoProfile', '-NonInteractive', '-File', $child, 'argument with spaces') 'Installing app' 'Installed app'
  $failed = $false
  try { Invoke-InstallerProcess $binary @('-NoLogo', '-NoProfile', '-NonInteractive', '-Command', 'exit 37') 'Failing install' 'Unexpected success' }
  catch { if ($_.Exception.Message -notlike '*exit code 37*') { throw }; $failed = $true }
  if (-not $failed) { throw 'Native process failure was swallowed.' }

  Add-Type -AssemblyName System.Net.Http
  $compiler = @{}
  if ($PSVersionTable.PSVersion.Major -le 5) { $compiler.ReferencedAssemblies = @("System.dll", "System.Core.dll", [Net.Http.HttpClient].Assembly.Location) }
  Add-Type @compiler -TypeDefinition @'
using System;
using System.IO;
using System.Net;
using System.Net.Http;
using System.Threading;
using System.Threading.Tasks;
public class InstallerProgressStream : MemoryStream {
  public InstallerProgressStream(byte[] bytes) : base(bytes) {}
  public override async Task<int> ReadAsync(byte[] buffer, int offset, int count, CancellationToken cancellation) {
    await Task.Delay(80, cancellation);
    return Read(buffer, offset, Math.Min(count, 65536));
  }
}
public class InstallerProgressClient {
  private byte[] bytes;
  public InstallerProgressClient(byte[] data) { bytes = data; }
  public Task<HttpResponseMessage> GetAsync(string url, HttpCompletionOption option, CancellationToken cancellation) {
    var response = new HttpResponseMessage(HttpStatusCode.OK);
    response.RequestMessage = new HttpRequestMessage(HttpMethod.Get, url);
    response.Content = new StreamContent(new InstallerProgressStream(bytes));
    response.Content.Headers.ContentLength = bytes.Length;
    return Task.FromResult(response);
  }
}
'@
  $bytes = New-Object byte[] 1048576
  for ($i = 0; $i -lt $bytes.Length; $i++) { $bytes[$i] = $i % 251 }
  $client = [InstallerProgressClient]::new($bytes)
  $download = Join-Path $root 'download with spaces.bin'
  Get-InstallerFile 'https://fixture.invalid/app' $download 2097152 'Downloading app' 'Downloaded app' $bytes.Length
  if ([Convert]::ToBase64String([IO.File]::ReadAllBytes($download)) -cne [Convert]::ToBase64String($bytes)) { throw 'The progress reader changed the download.' }
  $failed = $false
  try { Get-InstallerFile 'https://fixture.invalid/large' (Join-Path $root 'too-large.bin') 1000 'Downloading app' 'Unexpected success' }
  catch { if ($_.Exception.Message -notlike '*exceeds*') { throw }; $failed = $true }
  if (-not $failed) { throw 'Download size protection was bypassed.' }
  $failed = $false
  try { Get-InstallerFile 'http://fixture.invalid/app' (Join-Path $root 'http.bin') 2097152 'Downloading app' 'Unexpected success' }
  catch { if ($_.Exception.Message -notlike '*HTTPS*') { throw }; $failed = $true }
  if (-not $failed) { throw 'HTTPS protection was bypassed.' }
  if ($null -ne $script:InstallerProgress) { throw 'Progress was left active.' }
} finally { Remove-Item $root -Recurse -Force }
Write-Output 'Windows progress checks passed'
