#include <windows.h>
#include <aclapi.h>
#include <shlobj.h>
#include <objbase.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include "windows-security.h"

#define RUN_KEY L"Software\\Microsoft\\Windows\\CurrentVersion\\Run"
#define APPROVAL_KEY L"Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\StartupApproved\\Run"
#define STARTUP_NAME L"dev.magnitude.desktop"

static void require(BOOL condition, const char *message) {
  if (!condition) { fprintf(stderr, "%s (Windows error %lu)\n", message, GetLastError()); ExitProcess(1); }
}
static void require_success(DWORD error, const char *message) {
  SetLastError(error); require(error == ERROR_SUCCESS, message);
}
static void set_value(HKEY root, LPCWSTR path, LPCWSTR name, LPCWSTR value) {
  HKEY key;
  require(RegCreateKeyExW(root, path, 0, NULL, 0, KEY_ALL_ACCESS, NULL, &key, NULL) == ERROR_SUCCESS, "create fixture key");
  require(RegSetValueExW(key, name, 0, REG_SZ, (const BYTE *)value,
    (DWORD)((wcslen(value) + 1) * sizeof(WCHAR))) == ERROR_SUCCESS, "write fixture value");
  RegCloseKey(key);
}
static void check_value(HKEY root, LPCWSTR path, LPCWSTR name, LPCWSTR expected) {
  HKEY key;
  require(RegOpenKeyExW(root, path, 0, KEY_QUERY_VALUE, &key) == ERROR_SUCCESS, "open fixture value");
  WCHAR value[1024]; DWORD bytes = sizeof(value), type = 0;
  LONG error = RegQueryValueExW(key, name, NULL, &type, (BYTE *)value, &bytes);
  RegCloseKey(key);
  if (!expected) { require(error == ERROR_FILE_NOT_FOUND, "owned value removed"); return; }
  require(error == ERROR_SUCCESS && type == REG_SZ && bytes == (wcslen(expected) + 1) * sizeof(WCHAR), "preserved value shape");
  require(wcscmp(value, expected) == 0, "preserved value contents");
}

static void write_fixture(LPCWSTR path, LPCWSTR contents) {
  HANDLE file = CreateFileW(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
  require(file != INVALID_HANDLE_VALUE, "create fixture file");
  DWORD bytes = (DWORD)(wcslen(contents) * sizeof(WCHAR)), written = 0;
  require(WriteFile(file, contents, bytes, &written, NULL) && written == bytes, "write fixture file");
  CloseHandle(file);
}
static HANDLE close_handle_after(HANDLE handle, DWORD delayMs);

#define RESOLVE_FUNCTION(library, variable, name) do { \
  FARPROC pointer = GetProcAddress(library, name); \
  require(pointer != NULL && sizeof(pointer) == sizeof(variable), "resolve " name); \
  memcpy(&variable, &pointer, sizeof(variable)); \
} while (0)

static void check_inventory(HMODULE library) {
  typedef DWORD (WINAPI *ValidateInstallation)(LPCWSTR, LPCWSTR);
  typedef DWORD (WINAPI *LogEvent)(LPCWSTR, LPCWSTR, LPCWSTR, DWORD);
  ValidateInstallation validate;
  LogEvent log_event;
  FARPROC symbol = GetProcAddress(library, "ValidateOwnedInstallation");
  require(symbol != NULL && sizeof(symbol) == sizeof(validate), "resolve inventory validation export");
  memcpy(&validate, &symbol, sizeof(validate));
  symbol = GetProcAddress(library, "LogInstallEvent");
  require(symbol != NULL && sizeof(symbol) == sizeof(log_event), "resolve diagnostic log export");
  memcpy(&log_event, &symbol, sizeof(log_event));
  WCHAR root[32768], resources[32768], inventory[32768], executable[32768], uninstaller[32768], unexpected[32768];
  require(GetCurrentDirectoryW(32768, root) > 0, "fixture working directory");
  require(wcslen(root) < 32000, "bounded fixture working directory");
  wcscat(root, L"\\owned installation");
  PSECURITY_DESCRIPTOR descriptor = NULL;
  require(magnitude_private_descriptor(TRUE, &descriptor) == ERROR_SUCCESS, "private fixture descriptor");
  SECURITY_ATTRIBUTES attributes = {sizeof(attributes), descriptor, FALSE};
  require(CreateDirectoryW(root, &attributes), "create private installation fixture");
  LocalFree(descriptor);
  swprintf(resources, 32768, L"%ls\\resources", root);
  swprintf(inventory, 32768, L"%ls\\installation-files.txt", resources);
  swprintf(executable, 32768, L"%ls\\Magnitude.exe", root);
  swprintf(uninstaller, 32768, L"%ls\\Uninstall Magnitude.exe", root);
  swprintf(unexpected, 32768, L"%ls\\user notes.txt", root);
  require(CreateDirectoryW(resources, NULL), "create resources fixture");
  LPCWSTR valid = L"\xFEFFmagnitude-installation-v1\n1.2.3\nF\tMagnitude.exe\nF\tUninstall Magnitude.exe\nF\tresources\\installation-files.txt\nD\tresources\n";
  write_fixture(inventory, valid); write_fixture(executable, L"application"); write_fixture(uninstaller, L"uninstaller");
  require(validate(root, L"1.2.3") == ERROR_SUCCESS, "complete owned inventory accepted");
  require(validate(root, L"1.2.4") != ERROR_SUCCESS, "wrong installed version rejected");
  write_fixture(unexpected, L"preserve my notes");
  require(validate(root, L"1.2.3") == ERROR_INVALID_DATA, "unknown files rejected with ERROR_INVALID_DATA");
  require(GetFileAttributesW(unexpected) != INVALID_FILE_ATTRIBUTES, "unknown files preserved");
  /* Diagnostic logging records the exact failing step, Win32 code, and offending path under <dataDir>\logs\update.log. */
  WCHAR logDirRoot[32768], logStateDir[32768], logFilePath[32768], prevStateEnv[32768];
  DWORD hadPrevState = GetEnvironmentVariableW(L"MAGNITUDE_DESKTOP_STATE_DIR", prevStateEnv, 32768);
  require(GetCurrentDirectoryW(32768, logDirRoot) > 0 && wcslen(logDirRoot) < 32000, "log fixture directory");
  wcscat(logDirRoot, L"\\diag-data");
  swprintf(logStateDir, 32768, L"%ls\\state", logDirRoot);
  require(SetEnvironmentVariableW(L"MAGNITUDE_DESKTOP_STATE_DIR", logStateDir), "set diagnostic log state dir");
  require_success(log_event(root, L"1.2.4", L"ValidateOwnedInstallation", ERROR_INVALID_DATA), "write installer diagnostic log");
  if (hadPrevState > 0) require(SetEnvironmentVariableW(L"MAGNITUDE_DESKTOP_STATE_DIR", prevStateEnv), "restore state env");
  else SetEnvironmentVariableW(L"MAGNITUDE_DESKTOP_STATE_DIR", NULL);
  swprintf(logFilePath, 32768, L"%ls\\logs\\update.log", logDirRoot);
  HANDLE logHandle = CreateFileW(logFilePath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  require(logHandle != INVALID_HANDLE_VALUE, "diagnostic update.log created");
  char logBuf[4096] = {0};
  DWORD logRead = 0;
  require(ReadFile(logHandle, logBuf, sizeof(logBuf) - 1, &logRead, NULL) && logRead > 0, "read diagnostic update.log");
  CloseHandle(logHandle);
  require(strstr(logBuf, "step=ValidateOwnedInstallation") != NULL, "log contains failing step");
  require(strstr(logBuf, "code=13") != NULL, "log contains Win32 error code");
  require(strstr(logBuf, "unexpected file: user notes.txt") != NULL, "log contains exact offending filename");
  typedef DWORD (WINAPI *GetDetail)(LPWSTR, DWORD);
  GetDetail get_detail;
  RESOLVE_FUNCTION(library, get_detail, "GetLastInstallDetail");
  WCHAR detailBuf[512];
  require(get_detail(detailBuf, 512) > 0 && wcsstr(detailBuf, L"unexpected file: user notes.txt") != NULL,
    "GetLastInstallDetail returns exact offending filename");
  require(DeleteFileW(logFilePath), "remove diagnostic log file");
  WCHAR logSubDir[32768];
  swprintf(logSubDir, 32768, L"%ls\\logs", logDirRoot);
  require(RemoveDirectoryW(logSubDir) && RemoveDirectoryW(logDirRoot), "remove diagnostic log directories");
  require(DeleteFileW(unexpected), "remove exact unknown fixture");
  /* Transient FileShare.None lock on installation-files.txt (e.g. antivirus scanner) must be retried. */
  HANDLE invLock = CreateFileW(inventory, GENERIC_READ, 0, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  require(invLock != INVALID_HANDLE_VALUE, "open transient FileShare.None lock on inventory");
  HANDLE invReleaser = close_handle_after(invLock, 250);
  require_success(validate(root, L"1.2.3"), "retry ValidateOwnedInstallation past transient inventory lock");
  require(WaitForSingleObject(invReleaser, 5000) == WAIT_OBJECT_0, "wait for inventory lock releaser");
  CloseHandle(invReleaser);
  require(DeleteFileW(executable), "remove exact payload fixture");
  require(validate(root, L"1.2.3") != ERROR_SUCCESS, "missing payload rejected");
  require(CreateHardLinkW(executable, uninstaller, NULL), "create hard-link fixture");
  require(validate(root, L"1.2.3") != ERROR_SUCCESS, "hard-linked payload rejected");
  require(DeleteFileW(executable), "remove fixture hard link"); write_fixture(executable, L"application");
  write_fixture(inventory, L"\xFEFFmagnitude-installation-v1\n1.2.3\nF\t..\\outside\n");
  require(validate(root, L"1.2.3") != ERROR_SUCCESS, "path traversal rejected");
  write_fixture(inventory, L"\xFEFFmagnitude-installation-v1\n1.2.3\nF\tMagnitude.exe\nF\tMAGNITUDE.EXE\nF\tUninstall Magnitude.exe\nF\tresources\\installation-files.txt\nD\tresources\n");
  require(validate(root, L"1.2.3") != ERROR_SUCCESS, "case-insensitive duplicate rejected");
  write_fixture(inventory, valid);
  require(validate(root, L"1.2.3") == ERROR_SUCCESS, "valid inventory remains usable after rejection");
  require(DeleteFileW(inventory) && DeleteFileW(executable) && DeleteFileW(uninstaller), "remove exact payload fixtures");
  require(RemoveDirectoryW(resources) && RemoveDirectoryW(root), "remove empty fixture directories");
}

static void fill_installation(LPCWSTR root, LPCWSTR version) {
  WCHAR path[32768], text[1024];
  swprintf(path, 32768, L"%ls\\resources", root);
  require(CreateDirectoryW(path, NULL), "create replacement resources");
  swprintf(path, 32768, L"%ls\\Magnitude.exe", root); write_fixture(path, version);
  swprintf(path, 32768, L"%ls\\Uninstall Magnitude.exe", root); write_fixture(path, version);
  swprintf(path, 32768, L"%ls\\resources\\installation-files.txt", root);
  swprintf(text, 1024, L"\xFEFFmagnitude-installation-v1\n%ls\nF\tMagnitude.exe\nF\tUninstall Magnitude.exe\nF\tresources\\installation-files.txt\nD\tresources\n", version);
  write_fixture(path, text);
}
static void remove_installation_fixture(LPCWSTR root) {
  WCHAR path[32768];
  LPCWSTR files[] = {L"Magnitude.exe", L"Uninstall Magnitude.exe", L"resources\\installation-files.txt"};
  for (size_t index = 0; index < sizeof(files) / sizeof(files[0]); ++index) {
    swprintf(path, 32768, L"%ls\\%ls", root, files[index]); require(DeleteFileW(path), "remove exact installation fixture file");
  }
  swprintf(path, 32768, L"%ls\\resources", root); require(RemoveDirectoryW(path), "remove empty fixture resources");
  require(RemoveDirectoryW(root), "remove empty installation fixture");
}
static void require_stage_removed(LPCWSTR payload, const char *message) {
  WCHAR container[32768]; wcscpy(container, payload);
  WCHAR *leaf = wcsrchr(container, L'\\'); require(leaf != NULL, "stage payload has a container"); *leaf = 0;
  require(GetFileAttributesW(container) == INVALID_FILE_ATTRIBUTES && GetLastError() == ERROR_FILE_NOT_FOUND, message);
}
/* Windows 10 and Server 2022 open a rename's target directory sharing only read and write, so
   any retained handle with DELETE on the stage makes every rename into it fail. Opening the
   container the same way reproduces that conflict on every Windows version. */
static void require_stage_accepts_renames(LPCWSTR payload, const char *message) {
  WCHAR container[32768]; wcscpy(container, payload);
  WCHAR *leaf = wcsrchr(container, L'\\'); require(leaf != NULL, "stage payload has a container"); *leaf = 0;
  HANDLE target = CreateFileW(container, FILE_LIST_DIRECTORY | FILE_ADD_SUBDIRECTORY, FILE_SHARE_READ | FILE_SHARE_WRITE,
    NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
  require(target != INVALID_HANDLE_VALUE, message);
  CloseHandle(target);
}
typedef struct {
  HANDLE handle;
  DWORD delayMs;
} delayed_close_args;

static DWORD WINAPI delayed_close_thread(LPVOID parameter) {
  delayed_close_args *args = (delayed_close_args *)parameter;
  Sleep(args->delayMs);
  CloseHandle(args->handle);
  free(args);
  return 0;
}

static HANDLE close_handle_after(HANDLE handle, DWORD delayMs) {
  delayed_close_args *args = calloc(1, sizeof(*args));
  require(args != NULL, "allocate delayed close args");
  args->handle = handle;
  args->delayMs = delayMs;
  HANDLE thread = CreateThread(NULL, 0, delayed_close_thread, args, 0, NULL);
  require(thread != NULL, "spawn delayed close thread");
  return thread;
}

static void check_replacement(HMODULE library) {
  DWORD (WINAPI *hold)(void), (WINAPI *rollback)(void), (WINAPI *retire_previous)(LPCWSTR), (WINAPI *cleanup)(void);
  DWORD (WINAPI *create_stage)(LPCWSTR, LPWSTR, DWORD);
  DWORD (WINAPI *begin)(LPCWSTR, LPCWSTR, LPCWSTR);
  DWORD (WINAPI *finish)(LPCWSTR);
  DWORD (WINAPI *validate)(LPCWSTR, LPCWSTR), (WINAPI *recover)(LPCWSTR, LPCWSTR);
  DWORD (WINAPI *validate_destination)(LPCWSTR, LPCWSTR);
  DWORD (WINAPI *remove_commands)(LPCWSTR, LPCWSTR, LPCWSTR, LPWSTR, DWORD);
  DWORD (WINAPI *commit_stage)(LPCWSTR);
  DWORD (WINAPI *check_disk_space)(LPCWSTR, DWORD);
  DWORD (WINAPI *get_detail)(LPWSTR, DWORD);
  RESOLVE_FUNCTION(library, hold, "HoldOwnership");
  RESOLVE_FUNCTION(library, create_stage, "CreateStage");
  RESOLVE_FUNCTION(library, begin, "BeginReplacement");
  RESOLVE_FUNCTION(library, rollback, "RollbackReplacement");
  RESOLVE_FUNCTION(library, cleanup, "CleanupStage");
  RESOLVE_FUNCTION(library, retire_previous, "RetirePreviousForRemoval");
  require(retire_previous(L"C:\\unused") == ERROR_INVALID_HANDLE, "previous removal requires the exact installed uninstaller");
  RESOLVE_FUNCTION(library, finish, "FinishReplacement");
  RESOLVE_FUNCTION(library, validate, "ValidateOwnedInstallation");
  RESOLVE_FUNCTION(library, recover, "RecoverReplacement");
  RESOLVE_FUNCTION(library, validate_destination, "ValidateCliDestination");
  RESOLVE_FUNCTION(library, remove_commands, "RemovePreviousCliCommands");
  RESOLVE_FUNCTION(library, commit_stage, "CommitStage");
  RESOLVE_FUNCTION(library, check_disk_space, "CheckDiskSpace");
  RESOLVE_FUNCTION(library, get_detail, "GetLastInstallDetail");
  WCHAR originalState[4096];
  DWORD stateLength = GetEnvironmentVariableW(L"MAGNITUDE_DESKTOP_STATE_DIR", originalState, 4096);
  require(stateLength > 0 && stateLength < 4096, "isolated test state directory");
  require(SetEnvironmentVariableW(L"MAGNITUDE_DESKTOP_STATE_DIR", L"\\\\server\\profile\\.magnitude\\state"), "set network state fixture");
  require(hold() == ERROR_BAD_PATHNAME, "reject network coordination before opening a lock");
  /* Verify HoldOwnership surfaces granular ACL rejection details when returning ERROR_ACCESS_DENIED. */
  WCHAR badState[4096], holdDetail[512];
  require(GetCurrentDirectoryW(4096, badState) > 0 && wcslen(badState) < 3500, "bad state fixture cwd");
  wcscat(badState, L"\\bad-inherited-state");
  PSECURITY_DESCRIPTOR badStateDescriptor = NULL;
  require_success(magnitude_private_descriptor(TRUE, &badStateDescriptor), "bad state base descriptor");
  SECURITY_ATTRIBUTES badStateAttrs = {sizeof(badStateAttrs), badStateDescriptor, FALSE};
  require(CreateDirectoryW(badState, &badStateAttrs), "create bad state directory");
  PACL badStateDacl = NULL; BOOL badPresent = FALSE, badDefaulted = FALSE;
  require(GetSecurityDescriptorDacl(badStateDescriptor, &badPresent, &badStateDacl, &badDefaulted) && badPresent, "extract bad state DACL");
  require_success(SetNamedSecurityInfoW(badState, SE_FILE_OBJECT,
    DACL_SECURITY_INFORMATION | UNPROTECTED_DACL_SECURITY_INFORMATION, NULL, NULL, badStateDacl, NULL),
    "mark bad state DACL inherited");
  LocalFree(badStateDescriptor);
  require(SetEnvironmentVariableW(L"MAGNITUDE_DESKTOP_STATE_DIR", badState), "point HoldOwnership at inherited state dir");
  require(hold() == ERROR_ACCESS_DENIED, "HoldOwnership rejects inherited state directory with ERROR_ACCESS_DENIED");
  require(get_detail(holdDetail, 512) > 0 && wcsstr(holdDetail, L"state directory") != NULL &&
    wcsstr(holdDetail, L"permissions are inherited") != NULL,
    "HoldOwnership records granular inherited-DACL detail");
  require(RemoveDirectoryW(badState), "remove bad state directory");
  require(SetEnvironmentVariableW(L"MAGNITUDE_DESKTOP_STATE_DIR", originalState), "restore isolated test state");
  require(hold() == ERROR_SUCCESS, "hold actual application lease");
  WCHAR payload[4096], root[4096], file[4096];
  require(GetCurrentDirectoryW(4096, root) > 0 && wcslen(root) < 32000, "replacement fixture working directory");
  WCHAR parent[4096], grandparent[4096];
  swprintf(grandparent, 4096, L"%ls\\missing install parent", root);
  swprintf(parent, 4096, L"%ls\\nested", grandparent);
  swprintf(root, 4096, L"%ls\\replacement installation", parent);
  require(GetFileAttributesW(grandparent) == INVALID_FILE_ATTRIBUTES, "installation parents start absent");
  require(validate_destination(L"C:\\Programs\\Magnitude CLI", L"C:\\Programs\\Magnitude CLI") == ERROR_ALREADY_EXISTS,
    "the shared launcher directory cannot be the destination");
  require(validate_destination(L"C:\\Programs\\Magnitude CLI\\Nested", L"C:\\Programs\\Magnitude CLI") == ERROR_ALREADY_EXISTS,
    "a child of the launcher directory cannot be the destination");
  require(validate_destination(L"C:\\Programs", L"C:\\Programs\\Magnitude CLI") == ERROR_ALREADY_EXISTS,
    "a parent of the launcher directory cannot be the destination");
  require_success(validate_destination(L"C:\\Programs\\Magnitude CLI sibling", L"C:\\Programs\\Magnitude CLI"), "similarly named sibling is allowed");
  require_success(create_stage(root, payload, 4096), "prepare private stage beside the custom installation");
  WCHAR expected[4096];
  swprintf(expected, 4096, L"%ls-installation-stage\\payload", root);
  require(!wcscmp(payload, expected), "stage uses the custom destination's parent and volume");
  require_stage_accepts_renames(payload, "the retained stage accepts renames into it on Windows 10");
  PSECURITY_DESCRIPTOR descriptor = NULL;
  require(magnitude_private_descriptor(TRUE, &descriptor) == ERROR_SUCCESS, "replacement fixture descriptor");
  SECURITY_ATTRIBUTES attributes = {sizeof(attributes), descriptor, FALSE};
  require(CreateDirectoryW(root, &attributes), "create old private installation"); LocalFree(descriptor);
  fill_installation(root, L"1.2.3"); fill_installation(payload, L"1.2.4");
  WCHAR bundled[4096], obsolete[4096], conflict[4096];
  swprintf(bundled, 4096, L"%ls\\resources", root);
  swprintf(obsolete, 4096, L"%ls\\magnitude.cmd", parent);
  write_fixture(obsolete, L"obsolete command");
  WCHAR *oldPath = calloc(32768, sizeof(WCHAR));
  require(oldPath != NULL && GetEnvironmentVariableW(L"PATH", oldPath, 32768) < 32768, "save fixture PATH");
  WCHAR path[4096];
  swprintf(path, 4096, L"%ls;\"%ls\";%ls", parent, root, bundled);
  require(SetEnvironmentVariableW(L"PATH", path), "set isolated fixture PATH");
  require_success(remove_commands(L"C:\\UnusedLauncherDirectory", root, bundled, conflict, 4096), "remove only obsolete commands");
  require(SetEnvironmentVariableW(L"PATH", oldPath), "restore PATH");
  free(oldPath);
  require(GetFileAttributesW(obsolete) == INVALID_FILE_ATTRIBUTES, "legacy command was removed");
  require_success(validate(root, L"1.2.3"), "PATH cleanup preserves desktop app on PATH");
  require(begin(root, L"1.2.2", L"1.2.4") != ERROR_SUCCESS, "wrong old version cannot replace installation");
  require(validate(root, L"1.2.3") == ERROR_SUCCESS, "rejected replacement preserves old payload");
  require_success(begin(root, L"1.2.3", L"1.2.4"), "publish replacement by native directory handles");
  require_success(rollback(), "roll back unpublished registration");
  require(validate(root, L"1.2.3") == ERROR_SUCCESS, "rollback restores old version");
  require(validate(payload, L"1.2.4") == ERROR_SUCCESS, "rollback retains staged new version");
  /* Transient file and directory locks (exiting child processes, antivirus scanners)
     must be retried across BeginReplacement instead of aborting on the first attempt. */
  swprintf(file, 4096, L"%ls\\Magnitude.exe", root);
  HANDLE lockedFile = CreateFileW(file, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  require(lockedFile != INVALID_HANDLE_VALUE, "open transient file lock fixture");
  HANDLE lockReleaser = close_handle_after(lockedFile, 250);
  require_success(begin(root, L"1.2.3", L"1.2.4"), "retry replacement past transient locked file");
  require(WaitForSingleObject(lockReleaser, 5000) == WAIT_OBJECT_0, "wait for file lock releaser");
  CloseHandle(lockReleaser);
  require_success(rollback(), "roll back after transient file lock test");
  HANDLE lockedDir = CreateFileW(root, FILE_LIST_DIRECTORY, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
  require(lockedDir != INVALID_HANDLE_VALUE, "open transient directory lock fixture");
  HANDLE dirReleaser = close_handle_after(lockedDir, 250);
  require_success(begin(root, L"1.2.3", L"1.2.4"), "retry replacement past transient directory lock");
  require(WaitForSingleObject(dirReleaser, 5000) == WAIT_OBJECT_0, "wait for directory lock releaser");
  CloseHandle(dirReleaser);
  require_success(finish(L"1.2.3"), "retire exact old inventory after commit");
  require(validate(root, L"1.2.4") == ERROR_SUCCESS, "committed replacement has complete new inventory");
  require_success(cleanup(), "remove the stage after a committed replacement");
  require_stage_removed(payload, "a committed replacement leaves no stage container");
  swprintf(file, 4096, L"%ls\\Magnitude.exe", root); require(DeleteFileW(file), "remove new fixture executable");
  swprintf(file, 4096, L"%ls\\Uninstall Magnitude.exe", root); require(DeleteFileW(file), "remove new fixture uninstaller");
  swprintf(file, 4096, L"%ls\\resources\\installation-files.txt", root); require(DeleteFileW(file), "remove new fixture inventory");
  swprintf(file, 4096, L"%ls\\resources", root); require(RemoveDirectoryW(file), "remove new fixture resources");
  require(RemoveDirectoryW(root), "remove empty replacement fixture");

  /* Fresh install CommitStage retries transient locks on the staged payload too. */
  require_success(check_disk_space(root, 1), "check_disk_space accepts 1 KiB on missing nested destination");
  ULARGE_INTEGER freeBytes = {0};
  require(GetDiskFreeSpaceExW(parent, &freeBytes, NULL, NULL), "query fixture drive free space");
  ULONGLONG availableKiB = freeBytes.QuadPart / 1024ULL;
  if (availableKiB < 0xFFF00000ULL) {
    require(check_disk_space(root, (DWORD)(availableKiB + 1024ULL)) == ERROR_DISK_FULL, "check_disk_space rejects insufficient space");
  }
  require_success(create_stage(root, payload, 4096), "create stage for CommitStage lock test");
  fill_installation(payload, L"1.2.5");
  swprintf(file, 4096, L"%ls\\Magnitude.exe", payload);
  HANDLE stageLock = CreateFileW(file, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
  require(stageLock != INVALID_HANDLE_VALUE, "open transient stage file lock");
  HANDLE stageReleaser = close_handle_after(stageLock, 250);
  require_success(commit_stage(root), "commit fresh installation stage past transient lock");
  require(WaitForSingleObject(stageReleaser, 5000) == WAIT_OBJECT_0, "wait for stage lock releaser");
  CloseHandle(stageReleaser);
  require_success(cleanup(), "clean stage after CommitStage");
  require(validate(root, L"1.2.5") == ERROR_SUCCESS, "CommitStage published valid fresh installation");
  remove_installation_fixture(root);

  /* A crash before marker creation, or a failed final directory removal, leaves this state. */
  WCHAR stage[4096], unrelated[4096];
  swprintf(stage, 4096, L"%ls-installation-stage", root);
  require(magnitude_private_descriptor(TRUE, &descriptor) == ERROR_SUCCESS, "markerless stage descriptor");
  attributes.lpSecurityDescriptor = descriptor;
  require(CreateDirectoryW(stage, &attributes), "create empty private markerless stage"); LocalFree(descriptor);
  swprintf(unrelated, 4096, L"%ls\\unrelated.txt", stage);
  write_fixture(unrelated, L"preserve this file");
  require(recover(root, L"") == ERROR_INVALID_DATA, "populated markerless stage cannot be recovered");
  require(create_stage(root, payload, 4096) == ERROR_INVALID_DATA, "populated markerless stage cannot be claimed");
  require(DeleteFileW(unrelated), "unrelated markerless file was preserved");
  require_success(recover(root, L""), "empty markerless stage does not block recovery");
  require_success(create_stage(root, payload, 4096), "retry restores the marker");
  require_success(cleanup(), "remove restored stage");
  require_stage_removed(payload, "empty markerless stage was recovered and removed");
  require(RemoveDirectoryW(parent) && RemoveDirectoryW(grandparent), "remove created fixture parents");
  puts("PASS custom destination overlap, PATH protection, missing parents, and marker recovery");
}

/* Separate invocations exit with native handles still held, reproducing an
   installer interruption without a test-only production failure switch. */
static void check_interrupted_replacement(HMODULE library, LPCWSTR mode) {
  DWORD (WINAPI *hold)(void), (WINAPI *cleanup)(void);
  DWORD (WINAPI *create_stage)(LPCWSTR, LPWSTR, DWORD);
  DWORD (WINAPI *begin)(LPCWSTR, LPCWSTR, LPCWSTR);
  DWORD (WINAPI *recover)(LPCWSTR, LPCWSTR);
  DWORD (WINAPI *validate)(LPCWSTR, LPCWSTR);
  RESOLVE_FUNCTION(library, hold, "HoldOwnership");
  RESOLVE_FUNCTION(library, cleanup, "CleanupStage");
  RESOLVE_FUNCTION(library, create_stage, "CreateStage");
  RESOLVE_FUNCTION(library, begin, "BeginReplacement");
  RESOLVE_FUNCTION(library, recover, "RecoverReplacement");
  RESOLVE_FUNCTION(library, validate, "ValidateOwnedInstallation");
  require_success(hold(), "acquire interrupted-installation lease");
  WCHAR root[32768], payload[32768];
  require(GetCurrentDirectoryW(32768, root) > 0 && wcslen(root) < 32000, "recovery fixture working directory");
  wcscat(root, L"\\interrupted installation");
  BOOL setup = !wcsncmp(mode, L"setup-", 6);
  require(setup || !wcsncmp(mode, L"recover-", 8), "recognized interruption mode");
  LPCWSTR scenario = setup ? mode + 6 : mode + 8;
  require(!wcscmp(scenario, L"old-moved") || !wcscmp(scenario, L"uncommitted") || !wcscmp(scenario, L"committed"), "recognized interruption scenario");
  if (setup) {
    require_success(create_stage(root, payload, 32768), "create interrupted extraction stage");
    PSECURITY_DESCRIPTOR descriptor = NULL;
    require_success(magnitude_private_descriptor(TRUE, &descriptor), "private interrupted fixture descriptor");
    SECURITY_ATTRIBUTES attributes = {sizeof(attributes), descriptor, FALSE};
    require(CreateDirectoryW(root, &attributes), "create interrupted old installation"); LocalFree(descriptor);
    fill_installation(root, L"1.2.3"); fill_installation(payload, L"1.2.4");
    if (!wcscmp(scenario, L"old-moved")) {
      WCHAR previous[32768]; wcscpy(previous, payload);
      WCHAR *leaf = wcsrchr(previous, L'\\'); require(leaf != NULL, "stage has a parent"); wcscpy(leaf + 1, L"previous");
      require(MoveFileExW(root, previous, 0), "interrupt after old directory moved");
    } else require_success(begin(root, L"1.2.3", L"1.2.4"), "interrupt after new directory published");
    ExitProcess(0);
  }
  LPCWSTR registered = !wcscmp(scenario, L"committed") ? L"1.2.4" : L"1.2.3";
  require_success(recover(root, registered), "recover interrupted replacement using registered version");
  require_success(validate(root, registered), "recovery publishes the registered complete version");
  require_success(recover(root, registered), "recovery is repeatable");
  remove_installation_fixture(root);
  require_success(create_stage(root, payload, 32768), "previous installation is no longer treated as scratch");
  require_success(cleanup(), "clean remaining extraction scratch");
  require_stage_removed(payload, "cleanup leaves no empty stage container");
  puts("PASS interrupted installation recovery");
}

static void check_cli_path(HMODULE library, HKEY isolated) {
  DWORD (WINAPI *configure)(LPCWSTR, LPCWSTR, BOOL);
  RESOLVE_FUNCTION(library, configure, "ConfigureCliPath");
  LPCWSTR directory = L"C:\\Users\\Fixture User\\Magnitude\\resources";
  LPCWSTR original = L"C:\\Tools;C:\\Other";
  LPCWSTR installed = L"C:\\Users\\Fixture User\\Magnitude\\resources;C:\\Tools;C:\\Other";
  set_value(isolated, L"Installation", L"DisplayName", L"Magnitude");
  set_value(isolated, L"Environment", L"Path", original);
  require_success(configure(directory, L"Installation", FALSE), "register bundled CLI PATH");
  check_value(isolated, L"Environment", L"Path", installed);
  check_value(isolated, L"Installation", L"OwnedCliPath", directory);
  require_success(configure(directory, L"Installation", FALSE), "repeat installation preserves ownership");
  check_value(isolated, L"Environment", L"Path", installed);
  require_success(configure(directory, L"Installation", TRUE), "remove owned CLI PATH");
  check_value(isolated, L"Environment", L"Path", original);
  check_value(isolated, L"Installation", L"OwnedCliPath", NULL);
  require_success(configure(directory, L"Installation", TRUE), "repeat removal is harmless");

  set_value(isolated, L"Environment", L"Path", installed);
  require_success(configure(directory, L"Installation", FALSE), "claim pre-existing CLI PATH without duplicating");
  check_value(isolated, L"Environment", L"Path", installed);
  check_value(isolated, L"Installation", L"OwnedCliPath", directory);
  require_success(configure(directory, L"Installation", TRUE), "remove claimed CLI PATH on uninstall");
  check_value(isolated, L"Environment", L"Path", original);
  check_value(isolated, L"Installation", L"OwnedCliPath", NULL);

  /* Uninstall removes stale duplicate entries even if an earlier install never wrote OwnedCliPath. */
  LPCWSTR duplicated = L"C:\\Users\\Fixture User\\Magnitude\\resources;C:\\Tools;C:\\Users\\Fixture User\\Magnitude\\resources\\;C:\\Other";
  set_value(isolated, L"Environment", L"Path", duplicated);
  require_success(configure(directory, L"Installation", TRUE), "remove stale unrecorded and duplicate CLI PATH entries");
  check_value(isolated, L"Environment", L"Path", original);
  check_value(isolated, L"Installation", L"OwnedCliPath", NULL);

  set_value(isolated, L"Environment", L"Path", original);
  require_success(configure(directory, L"Installation", FALSE), "install before external edit");
  set_value(isolated, L"Environment", L"Path", L"C:\\User replacement");
  require_success(configure(directory, L"Installation", TRUE), "remove obsolete ownership after external edit");
  check_value(isolated, L"Environment", L"Path", L"C:\\User replacement");
  check_value(isolated, L"Installation", L"OwnedCliPath", NULL);
  require_success(configure(directory, L"MissingInstallation", TRUE), "missing registration needs no cleanup");
  puts("PASS actual installer DLL: CLI PATH registration, idempotence, pre-existing takeover, and uninstall cleanup");
}

static void require_private_directory(LPCWSTR path, const char *message) {
  HANDLE directory = CreateFileW(path, READ_CONTROL | FILE_READ_ATTRIBUTES | FILE_LIST_DIRECTORY,
    FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING,
    FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
  require(directory != INVALID_HANDLE_VALUE, message);
  DWORD error = magnitude_validate_private_directory(directory);
  CloseHandle(directory);
  require_success(error, message);
}

static void require_inherited_directory(LPCWSTR path, const char *message) {
  HANDLE directory = CreateFileW(path, READ_CONTROL | FILE_READ_ATTRIBUTES,
    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING,
    FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
  require(directory != INVALID_HANDLE_VALUE, message);
  PSECURITY_DESCRIPTOR descriptor = NULL;
  DWORD error = GetSecurityInfo(directory, SE_FILE_OBJECT, DACL_SECURITY_INFORMATION,
    NULL, NULL, NULL, NULL, &descriptor);
  CloseHandle(directory);
  require_success(error, message);
  SECURITY_DESCRIPTOR_CONTROL control = 0;
  DWORD revision = 0;
  require(GetSecurityDescriptorControl(descriptor, &control, &revision), message);
  LocalFree(descriptor);
  require((control & SE_DACL_PROTECTED) == 0, message);
}

static void check_cli_launcher(HMODULE library) {
  typedef DWORD (WINAPI *InstallLauncher)(LPCWSTR, LPCWSTR);
  InstallLauncher install;
  DWORD (WINAPI *remove_launcher)(LPCWSTR);
  RESOLVE_FUNCTION(library, install, "InstallCliLauncher");
  RESOLVE_FUNCTION(library, remove_launcher, "RemoveCliLauncher");
  WCHAR cwd[4096], source[4096], grandparent[4096], parent[4096], directory[4096], executable[4096], command[4096];
  DWORD sourceLength = GetModuleFileNameW(NULL, source, 4096);
  require(sourceLength > 0 && sourceLength < 4096, "read mapped fixture image");
  DWORD cwdLength = GetCurrentDirectoryW(4096, cwd);
  require(cwdLength > 0 && cwdLength < 3500, "launcher fixture directory");
  swprintf(grandparent, 4096, L"%ls\\missing cli parent", cwd);
  swprintf(parent, 4096, L"%ls\\Programs", grandparent);
  swprintf(directory, 4096, L"%ls\\Magnitude CLI", parent);
  swprintf(executable, 4096, L"%ls\\magnitude.exe", directory);
  require(GetFileAttributesW(grandparent) == INVALID_FILE_ATTRIBUTES, "CLI launcher parents start absent");
  require_success(install(source, directory), "publish initial native launcher with missing parents");
  require(GetFileAttributesW(executable) != INVALID_FILE_ATTRIBUTES, "published launcher binary exists");
  require_private_directory(directory, "CLI launcher directory has a private protected ACL");
  require_inherited_directory(grandparent, "created grandparent preserves inherited ACL");
  require_inherited_directory(parent, "created shared parent preserves inherited ACL");
  WCHAR ready_name[128];
  swprintf(ready_name, 128, L"Local\\MagnitudeLauncherTest-%lu", GetCurrentProcessId());
  HANDLE ready = CreateEventW(NULL, TRUE, FALSE, ready_name);
  require(ready != NULL, "create launcher readiness event");
  swprintf(command, 4096, L"\"%ls\" --launcher-image-probe %ls", executable, ready_name);
  STARTUPINFOW startup = {sizeof(startup)};
  PROCESS_INFORMATION child = {0};
  require(CreateProcessW(executable, command, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &startup, &child), "map installed launcher image");
  CloseHandle(child.hThread);
  require(WaitForSingleObject(ready, 10000) == WAIT_OBJECT_0, "wait for the mapped launcher to finish loading");
  CloseHandle(ready);
  for (int attempt = 0; attempt < 2; ++attempt) {
    require_success(install(source, directory), "replace launcher while original image remains mapped");
    require(WaitForSingleObject(child.hProcess, 0) == WAIT_TIMEOUT, "launcher publication preserves existing command");
  }
  require(remove_launcher(directory) != ERROR_SUCCESS && GetFileAttributesW(executable) != INVALID_FILE_ATTRIBUTES, "mapped retired launcher defers removal without deleting current command");
  require(TerminateProcess(child.hProcess, 0), "retire owned launcher fixture");
  require(WaitForSingleObject(child.hProcess, 10000) == WAIT_OBJECT_0, "observe fixture retirement");
  CloseHandle(child.hProcess);
  require_success(install(source, directory), "retire inactive launcher images on next publication");
  swprintf(command, 4096, L"%ls\\magnitude-retired-{00000000-0000-0000-0000-000000000001}.exe", directory);
  require(MoveFileW(executable, command), "simulate interruption after retiring the current launcher");
  WCHAR abandoned[4096];
  swprintf(abandoned, 4096, L"%ls\\magnitude-incoming-{00000000-0000-0000-0000-000000000001}.exe", directory);
  require(CopyFileW(source, abandoned, TRUE), "simulate an unpublished incoming launcher");
  require_success(install(source, directory), "repair an interrupted launcher publication");
  require(GetFileAttributesW(executable) != INVALID_FILE_ATTRIBUTES &&
    GetFileAttributesW(command) == INVALID_FILE_ATTRIBUTES && GetFileAttributesW(abandoned) == INVALID_FILE_ATTRIBUTES,
    "repair publishes the command and retires abandoned images");
  swprintf(command, 4096, L"%ls\\notes.txt", directory);
  write_fixture(command, L"preserve");
  require(remove_launcher(directory) == ERROR_DIR_NOT_EMPTY && GetFileAttributesW(executable) != INVALID_FILE_ATTRIBUTES, "unknown command-directory files preserve the installed launcher");
  require(DeleteFileW(command), "retire owned unexpected-file fixture");
  require_success(remove_launcher(directory), "remove launcher and all inactive images");
  require(GetFileAttributesW(directory) == INVALID_FILE_ATTRIBUTES && GetFileAttributesW(parent) != INVALID_FILE_ATTRIBUTES,
    "launcher removal deletes only the leaf directory and preserves shared parents");
  require_success(remove_launcher(directory), "repeat command removal is harmless");
  require(RemoveDirectoryW(parent) && RemoveDirectoryW(grandparent), "remove created CLI launcher fixture parents");

  WCHAR blockingFile[4096], blockedLauncher[4096];
  swprintf(blockingFile, 4096, L"%ls\\cli parent file", cwd);
  swprintf(blockedLauncher, 4096, L"%ls\\Programs\\Magnitude CLI", blockingFile);
  write_fixture(blockingFile, L"not a directory");
  require(install(source, blockedLauncher) != ERROR_SUCCESS, "refuse file in CLI launcher parent path");
  require(DeleteFileW(blockingFile), "remove blocking parent file fixture");

  WCHAR target[4096], junction[4096], redirected[4096], redirectedTarget[4096], mklink[4096];
  swprintf(target, 4096, L"%ls\\cli junction target", cwd);
  swprintf(junction, 4096, L"%ls\\cli junction parent", cwd);
  swprintf(redirected, 4096, L"%ls\\Magnitude CLI", junction);
  swprintf(redirectedTarget, 4096, L"%ls\\Magnitude CLI", target);
  require(CreateDirectoryW(target, NULL), "create junction target fixture");
  swprintf(mklink, 4096, L"cmd.exe /c mklink /J \"%ls\" \"%ls\"", junction, target);
  STARTUPINFOW mklinkStartup = {sizeof(mklinkStartup)};
  PROCESS_INFORMATION mklinkProcess = {0};
  require(CreateProcessW(NULL, mklink, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &mklinkStartup, &mklinkProcess), "create parent junction fixture");
  CloseHandle(mklinkProcess.hThread);
  require(WaitForSingleObject(mklinkProcess.hProcess, 10000) == WAIT_OBJECT_0, "wait for junction fixture");
  DWORD mklinkExit = 1;
  require(GetExitCodeProcess(mklinkProcess.hProcess, &mklinkExit) && mklinkExit == 0, "junction fixture exited cleanly");
  CloseHandle(mklinkProcess.hProcess);
  require(install(source, redirected) == ERROR_ACCESS_DENIED, "refuse junction parent for CLI launcher");
  require(GetFileAttributesW(redirectedTarget) == INVALID_FILE_ATTRIBUTES, "junction target remains untouched");
  require(RemoveDirectoryW(junction) && RemoveDirectoryW(target), "remove junction fixture");
  puts("PASS actual installer DLL: missing CLI parents, reparse rejection, repeated launcher publication, and image retirement");
}

static void write_shortcut_fixture(LPCWSTR shortcutPath, LPCWSTR targetPath) {
  HRESULT hr = CoInitializeEx(NULL, COINIT_APARTMENTTHREADED);
  BOOL comInit = SUCCEEDED(hr);
  require(comInit || hr == RPC_E_CHANGED_MODE, "initialize COM for shortcut fixture");
  IShellLinkW *link = NULL;
  require(SUCCEEDED(CoCreateInstance(&CLSID_ShellLink, NULL, CLSCTX_INPROC_SERVER, &IID_IShellLinkW, (void **)&link)) && link != NULL, "create ShellLink fixture");
  require(SUCCEEDED(link->lpVtbl->SetPath(link, targetPath)), "set ShellLink target");
  IPersistFile *persist = NULL;
  require(SUCCEEDED(link->lpVtbl->QueryInterface(link, &IID_IPersistFile, (void **)&persist)) && persist != NULL, "query IPersistFile fixture");
  require(SUCCEEDED(persist->lpVtbl->Save(persist, shortcutPath, TRUE)), "save shortcut fixture");
  persist->lpVtbl->Release(persist);
  link->lpVtbl->Release(link);
  if (comInit) CoUninitialize();
}

static void check_stale_registration_and_shortcuts(HMODULE library, HKEY isolated) {
  DWORD (WINAPI *resolve_location)(LPCWSTR, LPWSTR, DWORD);
  DWORD (WINAPI *retire_stale)(LPCWSTR, LPCWSTR);
  DWORD (WINAPI *require_unused)(LPCWSTR, LPCWSTR);
  DWORD (WINAPI *get_detail)(LPWSTR, DWORD);
  RESOLVE_FUNCTION(library, resolve_location, "ResolveRegisteredInstallLocation");
  RESOLVE_FUNCTION(library, retire_stale, "RetireStaleRegistration");
  RESOLVE_FUNCTION(library, require_unused, "RequireUnusedRegistration");
  RESOLVE_FUNCTION(library, get_detail, "GetLastInstallDetail");

  WCHAR cwd[4096], missingDir[4096], emptyDir[4096], liveDir[4096], liveExe[4096], shortcut[4096], resolved[4096], detail[512];
  require(GetCurrentDirectoryW(4096, cwd) > 0 && wcslen(cwd) < 3500, "stale registration cwd");
  swprintf(missingDir, 4096, L"%ls\\missing-stale-install", cwd);
  swprintf(emptyDir, 4096, L"%ls\\empty-stale-install", cwd);
  swprintf(liveDir, 4096, L"%ls\\live-install", cwd);
  swprintf(liveExe, 4096, L"%ls\\Magnitude.exe", liveDir);
  swprintf(shortcut, 4096, L"%ls\\Magnitude.lnk", cwd);
  LPCWSTR regKey = L"Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\MagnitudeDesktop";

  /* 1. Missing install directory + stale registry key + dangling Magnitude shortcut -> cleanly retired. */
  set_value(isolated, regKey, L"InstallLocation", missingDir);
  set_value(isolated, regKey, L"DisplayVersion", L"0.3.46");
  WCHAR danglingExe[4096];
  swprintf(danglingExe, 4096, L"%ls\\Magnitude.exe", missingDir);
  write_shortcut_fixture(shortcut, danglingExe);
  require(resolve_location(regKey, resolved, 4096) == ERROR_FILE_NOT_FOUND, "missing directory registration is treated as stale");
  require_success(retire_stale(regKey, shortcut), "retire stale missing-directory registration and dangling shortcut");
  require(GetFileAttributesW(shortcut) == INVALID_FILE_ATTRIBUTES, "dangling Magnitude shortcut was removed");
  require_success(require_unused(shortcut, regKey), "fresh install registration check passes after retirement");

  /* 2. Empty install directory (e.g. AV wiped all files) -> treated as stale and retired. */
  require(CreateDirectoryW(emptyDir, NULL), "create empty stale install fixture");
  set_value(isolated, regKey, L"InstallLocation", emptyDir);
  set_value(isolated, regKey, L"DisplayVersion", L"0.3.46");
  require(resolve_location(regKey, resolved, 4096) == ERROR_FILE_NOT_FOUND, "empty directory registration is treated as stale");
  require_success(retire_stale(regKey, shortcut), "retire stale empty-directory registration");
  require(RemoveDirectoryW(emptyDir), "remove empty stale install fixture");

  /* 3. Live non-empty installation -> preserved by ResolveRegisteredInstallLocation and RetireStaleRegistration. */
  require(CreateDirectoryW(liveDir, NULL), "create live install fixture");
  write_fixture(liveExe, L"live binary");
  set_value(isolated, regKey, L"InstallLocation", liveDir);
  set_value(isolated, regKey, L"DisplayVersion", L"0.3.46");
  require_success(resolve_location(regKey, resolved, 4096), "live installation location resolves");
  require(_wcsicmp(resolved, liveDir) == 0, "resolved live installation matches registered path");
  require(retire_stale(regKey, shortcut) == ERROR_ALREADY_EXISTS, "live installation registration is preserved");
  require(RegDeleteTreeW(isolated, regKey) == ERROR_SUCCESS, "cleanup live registration fixture");

  /* 4. RequireUnusedRegistration removes a dangling Magnitude.lnk, but refuses a live shortcut with detail. */
  write_shortcut_fixture(shortcut, danglingExe);
  require_success(require_unused(shortcut, regKey), "dangling Magnitude shortcut is safely cleaned on fresh install");
  require(GetFileAttributesW(shortcut) == INVALID_FILE_ATTRIBUTES, "dangling shortcut removed");

  write_shortcut_fixture(shortcut, liveExe);
  require(require_unused(shortcut, regKey) == ERROR_ALREADY_EXISTS, "live Magnitude shortcut is preserved");
  require(get_detail(detail, 512) > 0 && wcsstr(detail, L"existing shortcut") != NULL, "live shortcut conflict sets diagnostic detail");
  require(DeleteFileW(shortcut) && DeleteFileW(liveExe) && RemoveDirectoryW(liveDir), "cleanup live shortcut fixture");
  puts("PASS actual installer DLL: stale registration fallback, empty-dir recovery, and dangling vs live shortcut handling");
}

static void check_uninstall_tolerates_directory_cwd_lock(HMODULE library) {
  DWORD (WINAPI *acquire_removal)(LPCWSTR);
  DWORD (WINAPI *remove_removal)(void);
  RESOLVE_FUNCTION(library, acquire_removal, "AcquireRemovalExecutable");
  RESOLVE_FUNCTION(library, remove_removal, "RemoveRemovalExecutable");
  WCHAR cwd[4096], selfPath[4096], dir[4096], uninst[4096];
  require(GetCurrentDirectoryW(4096, cwd) > 0 && wcslen(cwd) < 3500, "uninstall lock fixture cwd");
  require(GetModuleFileNameW(NULL, selfPath, 4096) > 0, "uninstall lock fixture self path");
  swprintf(dir, 4096, L"%ls\\uninstall-cwd-lock", cwd);
  swprintf(uninst, 4096, L"%ls\\Uninstall Magnitude.exe", dir);
  require(CreateDirectoryW(dir, NULL), "create uninstall lock fixture dir");
  require(CopyFileW(selfPath, uninst, FALSE), "copy self as uninstaller fixture");
  /* Simulate Explorer / terminal CWD handle (FILE_SHARE_READ | FILE_SHARE_WRITE, NO FILE_SHARE_DELETE). */
  HANDLE cwdHandle = CreateFileW(dir, FILE_TRAVERSE | SYNCHRONIZE, FILE_SHARE_READ | FILE_SHARE_WRITE,
    NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
  require(cwdHandle != INVALID_HANDLE_VALUE, "open simulated CWD handle without FILE_SHARE_DELETE");
  require_success(acquire_removal(uninst), "AcquireRemovalExecutable succeeds even while another process holds directory CWD");
  require_success(remove_removal(), "RemoveRemovalExecutable deletes uninstaller and leaves locked directory gracefully");
  require(GetFileAttributesW(uninst) == INVALID_FILE_ATTRIBUTES, "installed uninstaller was removed");
  CloseHandle(cwdHandle);
  require(RemoveDirectoryW(dir), "remove uninstall lock fixture dir");
  puts("PASS actual installer DLL: uninstall tolerates external directory CWD handle without code 32");
}

int wmain(int argc, wchar_t **argv) {
  if (argc == 3 && !wcscmp(argv[1], L"--launcher-image-probe")) {
    HANDLE ready = OpenEventW(EVENT_MODIFY_STATE, FALSE, argv[2]);
    require(ready != NULL && SetEvent(ready), "signal mapped launcher readiness");
    CloseHandle(ready);
    Sleep(60000);
    return 0;
  }
  require(argc == 2 || argc == 3, "expected absolute helper DLL path and optional interruption mode");
  HMODULE library = LoadLibraryW(argv[1]); require(library != NULL, "load actual x86 helper DLL");
  if (argc == 3) { check_interrupted_replacement(library, argv[2]); return 0; }
  check_inventory(library);
  check_replacement(library);
  check_cli_launcher(library);
  check_uninstall_tolerates_directory_cwd_lock(library);
  typedef DWORD (WINAPI *RemoveStartup)(LPCWSTR);
  RemoveStartup remove_startup;
  FARPROC symbol = GetProcAddress(library, "RemoveOwnedStartup");
  require(symbol != NULL && sizeof(symbol) == sizeof(remove_startup), "resolve undecorated startup export");
  memcpy(&remove_startup, &symbol, sizeof(remove_startup));

  // Override HKCU only in this process. The DLL never sees real startup entries.
  WCHAR fixture[256];
  require(swprintf(fixture, 256, L"Software\\MagnitudeInstallerTest-%lu-%llu",
    GetCurrentProcessId(), GetTickCount64()) > 0, "fixture registry path");
  HKEY original, isolated; DWORD disposition;
  require(RegOpenKeyExW(HKEY_CURRENT_USER, L"", 0, KEY_ALL_ACCESS, &original) == ERROR_SUCCESS, "retain real registry root");
  require(RegCreateKeyExW(original, fixture, 0, NULL, 0, KEY_ALL_ACCESS, NULL, &isolated, &disposition) == ERROR_SUCCESS &&
    disposition == REG_CREATED_NEW_KEY, "create unique registry fixture");
  require(RegOverridePredefKey(HKEY_CURRENT_USER, isolated) == ERROR_SUCCESS, "isolate registry operations");

  check_cli_path(library, isolated);
  check_stale_registration_and_shortcuts(library, isolated);

  LPCWSTR executable = L"C:\\Users\\Fixture User\\Magnitude\\Magnitude.exe";
  LPCWSTR command = L"\"C:\\Users\\Fixture User\\Magnitude\\Magnitude.exe\" --background";
  require(remove_startup(executable) == ERROR_SUCCESS, "absent startup is already removed");
  set_value(isolated, RUN_KEY, STARTUP_NAME, command);
  set_value(isolated, APPROVAL_KEY, STARTUP_NAME, L"owned approval");
  set_value(isolated, RUN_KEY, L"unrelated", L"keep");
  set_value(isolated, APPROVAL_KEY, L"unrelated", L"keep");
  require(remove_startup(executable) == ERROR_SUCCESS, "remove exact spaced-path startup");
  check_value(isolated, RUN_KEY, STARTUP_NAME, NULL);
  check_value(isolated, APPROVAL_KEY, STARTUP_NAME, NULL);
  check_value(isolated, RUN_KEY, L"unrelated", L"keep");
  check_value(isolated, APPROVAL_KEY, L"unrelated", L"keep");

  LPCWSTR replacements[] = { L"\"C:\\Other\\Magnitude.exe\" --background",
    L"\"C:\\Users\\Fixture User\\Magnitude\\Magnitude.exe\" --other", L"malformed" };
  for (size_t index = 0; index < sizeof(replacements) / sizeof(replacements[0]); ++index) {
    set_value(isolated, RUN_KEY, STARTUP_NAME, replacements[index]);
    set_value(isolated, APPROVAL_KEY, STARTUP_NAME, L"keep approval");
    require(remove_startup(executable) == ERROR_SUCCESS, "external replacement is preserved");
    check_value(isolated, RUN_KEY, STARTUP_NAME, replacements[index]);
    check_value(isolated, APPROVAL_KEY, STARTUP_NAME, L"keep approval");
  }
  set_value(isolated, RUN_KEY, STARTUP_NAME, command);
  require(remove_startup(executable) == ERROR_SUCCESS, "remove owned replacement");
  set_value(isolated, APPROVAL_KEY, STARTUP_NAME, L"orphan approval");
  require(remove_startup(executable) == ERROR_SUCCESS, "absent command establishes no approval ownership");
  check_value(isolated, APPROVAL_KEY, STARTUP_NAME, L"orphan approval");

  require(RegOverridePredefKey(HKEY_CURRENT_USER, NULL) == ERROR_SUCCESS, "restore registry root");
  RegCloseKey(isolated);
  require(RegDeleteTreeW(original, fixture) == ERROR_SUCCESS, "remove exact fixture registry tree");
  RegCloseKey(original); FreeLibrary(library);
  puts("PASS actual installer DLL: exact startup removal and external/unrelated/orphan configuration preservation");
  return 0;
}
