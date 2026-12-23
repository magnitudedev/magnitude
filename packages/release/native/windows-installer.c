#define _WIN32_WINNT 0x0A00
#include <windows.h>
#include <winternl.h>
#include <shlobj.h>
#include <objbase.h>
#include <tlhelp32.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include "windows-security.h"

#ifndef STATUS_INFO_LENGTH_MISMATCH
#define STATUS_INFO_LENGTH_MISMATCH ((NTSTATUS)0xC0000004L)
#endif

static BOOL leaseHeld = FALSE;
static HANDLE removalExecutable = INVALID_HANDLE_VALUE;
static HANDLE removalDirectory = INVALID_HANDLE_VALUE;
static WCHAR removalDirectoryPath[32768];
static HANDLE stageDirectory = INVALID_HANDLE_VALUE;
static HANDLE replacementDirectory = INVALID_HANDLE_VALUE;
static HANDLE previousDirectory = INVALID_HANDLE_VALUE;
static HANDLE installationParent = INVALID_HANDLE_VALUE;
static WCHAR installationLeaf[256];
static WCHAR lastDetail[512];

static BOOL same_name(LPCWSTR left, LPCWSTR right);
static DWORD first_stage_entry(HANDLE directory, BYTE *buffer, BOOL ignoreMarker, WCHAR name[256], BOOL *present);
static DWORD stage_paths(LPCWSTR path, WCHAR parent[32768], WCHAR container[32768], WCHAR payload[32768]);
static DWORD read_registration_string(HKEY key, LPCWSTR name, LPWSTR output, DWORD capacity);
__declspec(dllexport) DWORD WINAPI RemoveOwnedStartup(LPCWSTR executable);

static const DWORD transient_lock_delays_ms[] = {
  50, 100, 200, 400, 500, 500, 500, 500, 500, 500,
  500, 500, 500, 500, 500, 500, 500, 500, 500,
};
static const size_t transient_lock_retry_count = sizeof(transient_lock_delays_ms) / sizeof(transient_lock_delays_ms[0]);

static BOOL is_sharing_or_lock_error(DWORD error) {
  return error == ERROR_SHARING_VIOLATION || error == ERROR_LOCK_VIOLATION;
}
static BOOL is_transient_lock_error(DWORD error) {
  return error == ERROR_ACCESS_DENIED || is_sharing_or_lock_error(error);
}
static void clear_detail(void) {
  lastDetail[0] = 0;
}
static void set_detail(LPCWSTR text) {
  if (!text) { lastDetail[0] = 0; return; }
  wcsncpy(lastDetail, text, 511);
  lastDetail[511] = 0;
}
static void set_detail_path(LPCWSTR prefix, LPCWSTR path) {
  if (!prefix) prefix = L"";
  if (!path) path = L"";
  _snwprintf(lastDetail, 511, L"%ls: %ls", prefix, path);
  lastDetail[511] = 0;
}
static void append_detail_locked_by(LPCWSTR processes) {
  if (!processes || !processes[0]) return;
  size_t used = wcslen(lastDetail);
  if (used >= 490) return;
  if (used > 0) {
    _snwprintf(lastDetail + used, 511 - used, L" (locked by: %ls)", processes);
  } else {
    _snwprintf(lastDetail, 511, L"locked by: %ls", processes);
  }
  lastDetail[511] = 0;
}

__declspec(dllexport) DWORD WINAPI GetLastInstallDetail(LPWSTR output, DWORD capacity) {
  if (!output || capacity == 0) return 0;
  output[0] = 0;
  if (!lastDetail[0]) return 0;
  wcsncpy(output, lastDetail, capacity - 1);
  output[capacity - 1] = 0;
  return (DWORD)wcslen(output);
}

static LPCWSTR strip_extended_prefix(LPCWSTR path) {
  if (!path) return L"";
  return !wcsncmp(path, L"\\\\?\\", 4) ? path + 4 : path;
}

static BOOL path_is_inside_directory(LPCWSTR candidate, LPCWSTR directory) {
  if (!candidate || !directory || !directory[0]) return FALSE;
  LPCWSTR cand = strip_extended_prefix(candidate);
  LPCWSTR dir = strip_extended_prefix(directory);
  size_t dirLen = wcslen(dir);
  while (dirLen > 3 && (dir[dirLen - 1] == L'\\' || dir[dirLen - 1] == L'/')) --dirLen;
  size_t candLen = wcslen(cand);
  if (candLen <= dirLen) return FALSE;
  if (CompareStringOrdinal(cand, (int)dirLen, dir, (int)dirLen, TRUE) != CSTR_EQUAL) return FALSE;
  return cand[dirLen] == L'\\' || cand[dirLen] == L'/';
}

static BOOL is_parent_process_dead(DWORD parentPid, FILETIME childCreation) {
  if (!parentPid) return FALSE;
  HANDLE parent = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | SYNCHRONIZE, FALSE, parentPid);
  if (!parent) {
    return GetLastError() == ERROR_INVALID_PARAMETER;
  }
  BOOL dead = FALSE;
  if (WaitForSingleObject(parent, 0) == WAIT_OBJECT_0) {
    dead = TRUE;
  } else {
    FILETIME parentCreate = {0}, exited = {0}, kernel = {0}, user = {0};
    if (GetProcessTimes(parent, &parentCreate, &exited, &kernel, &user)) {
      ULARGE_INTEGER pTime, cTime;
      pTime.LowPart = parentCreate.dwLowDateTime;
      pTime.HighPart = parentCreate.dwHighDateTime;
      cTime.LowPart = childCreation.dwLowDateTime;
      cTime.HighPart = childCreation.dwHighDateTime;
      if (pTime.QuadPart > cTime.QuadPart) dead = TRUE;
    }
  }
  CloseHandle(parent);
  return dead;
}

/* Terminates only verified orphaned subprocesses (dead/reused parent PID) whose executable
   image lives strictly inside installDir, after HoldOwnership has proved no live owner exists. */
static DWORD terminate_orphaned_install_processes(LPCWSTR installDir) {
  if (!leaseHeld || !installDir || !installDir[0]) return 0;
  HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
  if (snapshot == INVALID_HANDLE_VALUE) return 0;
  DWORD selfPid = GetCurrentProcessId();
  DWORD terminated = 0;
  PROCESSENTRY32W entry;
  ZeroMemory(&entry, sizeof(entry));
  entry.dwSize = sizeof(entry);
  WCHAR *image = calloc(32768, sizeof(WCHAR));
  if (image && Process32FirstW(snapshot, &entry)) {
    do {
      if (!entry.th32ProcessID || entry.th32ProcessID == selfPid) continue;
      HANDLE proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE | SYNCHRONIZE,
        FALSE, entry.th32ProcessID);
      if (!proc) continue;
      DWORD imageLen = 32768;
      if (QueryFullProcessImageNameW(proc, 0, image, &imageLen) &&
          path_is_inside_directory(image, installDir)) {
        FILETIME created = {0}, exited = {0}, kernel = {0}, user = {0};
        if (GetProcessTimes(proc, &created, &exited, &kernel, &user) &&
            is_parent_process_dead(entry.th32ParentProcessID, created)) {
          if (TerminateProcess(proc, 1)) {
            WaitForSingleObject(proc, 3000);
            ++terminated;
          }
        }
      }
      CloseHandle(proc);
    } while (Process32NextW(snapshot, &entry));
  }
  free(image);
  CloseHandle(snapshot);
  return terminated;
}

typedef struct {
  ULONG NumberOfProcessIdsInList;
  ULONG_PTR ProcessIdList[1];
} magnitude_process_id_list;

static void add_unique_pid(DWORD *pids, size_t *count, size_t limit, DWORD pid, DWORD selfPid) {
  if (!pid || pid == selfPid || *count >= limit) return;
  for (size_t i = 0; i < *count; ++i) {
    if (pids[i] == pid) return;
  }
  pids[(*count)++] = pid;
}

/* Best-effort identification of processes locking target or running from installDir. */
static void describe_locking_processes(HANDLE target, LPCWSTR installDir, WCHAR *out, size_t capacity) {
  if (!out || !capacity) return;
  out[0] = 0;
  DWORD pids[8];
  size_t pidCount = 0;
  DWORD selfPid = GetCurrentProcessId();

  if (target != INVALID_HANDLE_VALUE) {
    typedef NTSTATUS (NTAPI *QueryInformationFile)(HANDLE, PIO_STATUS_BLOCK, PVOID, ULONG, FILE_INFORMATION_CLASS);
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    FARPROC symbol = ntdll ? GetProcAddress(ntdll, "NtQueryInformationFile") : NULL;
    QueryInformationFile queryInformation = NULL;
    if (symbol && sizeof(symbol) == sizeof(queryInformation)) {
      memcpy(&queryInformation, &symbol, sizeof(queryInformation));
      ULONG bufSize = 4096;
      BYTE *buf = malloc(bufSize);
      if (buf) {
        IO_STATUS_BLOCK iosb;
        ZeroMemory(&iosb, sizeof(iosb));
        NTSTATUS status = queryInformation(target, &iosb, buf, bufSize, (FILE_INFORMATION_CLASS)47);
        if (status == STATUS_INFO_LENGTH_MISMATCH) {
          free(buf);
          bufSize = 65536;
          buf = malloc(bufSize);
          if (buf) status = queryInformation(target, &iosb, buf, bufSize, (FILE_INFORMATION_CLASS)47);
        }
        if (buf && status >= 0) {
          magnitude_process_id_list *list = (magnitude_process_id_list *)buf;
          for (ULONG i = 0; i < list->NumberOfProcessIdsInList && pidCount < 8; ++i) {
            add_unique_pid(pids, &pidCount, 8, (DWORD)list->ProcessIdList[i], selfPid);
          }
        }
        free(buf);
      }
    }
  }

  if (installDir && installDir[0] && pidCount < 8) {
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snapshot != INVALID_HANDLE_VALUE) {
      PROCESSENTRY32W entry;
      ZeroMemory(&entry, sizeof(entry));
      entry.dwSize = sizeof(entry);
      WCHAR *image = calloc(32768, sizeof(WCHAR));
      if (image && Process32FirstW(snapshot, &entry)) {
        do {
          if (!entry.th32ProcessID || entry.th32ProcessID == selfPid) continue;
          HANDLE proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, entry.th32ProcessID);
          if (!proc) continue;
          DWORD imageLen = 32768;
          if (QueryFullProcessImageNameW(proc, 0, image, &imageLen) &&
              path_is_inside_directory(image, installDir)) {
            add_unique_pid(pids, &pidCount, 8, entry.th32ProcessID, selfPid);
          }
          CloseHandle(proc);
        } while (Process32NextW(snapshot, &entry) && pidCount < 8);
      }
      free(image);
      CloseHandle(snapshot);
    }
  }

  WCHAR *image = calloc(32768, sizeof(WCHAR));
  size_t used = 0;
  for (size_t i = 0; i < pidCount && used + 32 < capacity; ++i) {
    LPCWSTR name = L"process";
    if (image) {
      HANDLE proc = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pids[i]);
      if (proc) {
        DWORD imageLen = 32768;
        if (QueryFullProcessImageNameW(proc, 0, image, &imageLen) && imageLen > 0) {
          LPCWSTR slash = wcsrchr(image, L'\\');
          name = slash ? slash + 1 : image;
        }
        CloseHandle(proc);
      }
    }
    int written = _snwprintf(out + used, capacity - used - 1, L"%ls%ls (PID %lu)",
      i > 0 ? L", " : L"", name, (unsigned long)pids[i]);
    if (written > 0) used += (size_t)written;
    if (used >= capacity) used = capacity - 1;
    out[used] = 0;
  }
  free(image);
}

/* Name resolution must reject every reparse point, not only the final component.
   Deletion then acts on the opened object rather than resolving its path again. */
static DWORD resolve_file_object(HANDLE root, LPCWSTR path, ACCESS_MASK access,
    ULONG share, ULONG options, ULONG objectFlags, ULONG disposition, HANDLE *output) {
  size_t length = wcslen(path);
  if (!length || length > 32766) return ERROR_BAD_PATHNAME;
  UNICODE_STRING name = {(USHORT)(length * sizeof(WCHAR)), (USHORT)(length * sizeof(WCHAR)), (PWSTR)path};
  OBJECT_ATTRIBUTES attributes;
  InitializeObjectAttributes(&attributes, &name, OBJ_CASE_INSENSITIVE | objectFlags, root, NULL);
  IO_STATUS_BLOCK status;
  NTSTATUS result = NtCreateFile(output, access | SYNCHRONIZE, &attributes, &status,
    NULL, 0, share, disposition, options | FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT, NULL, 0);
  return result < 0 ? RtlNtStatusToDosError(result) : ERROR_SUCCESS;
}
static DWORD open_file_object(HANDLE root, LPCWSTR path, ACCESS_MASK access,
    ULONG share, ULONG options, ULONG objectFlags, HANDLE *output) {
  return resolve_file_object(root, path, access, share, options, objectFlags, FILE_OPEN, output);
}
static BOOL missing_path(DWORD error) {
  return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND;
}
static DWORD open_without_reparse(HANDLE root, LPCWSTR path, ACCESS_MASK access,
    ULONG share, ULONG options, HANDLE *output) {
  return open_file_object(root, path, access, share, options, OBJ_DONT_REPARSE, output);
}
static DWORD open_without_reparse_retry(HANDLE root, LPCWSTR path, ACCESS_MASK access,
    ULONG share, ULONG options, HANDLE *output) {
  DWORD error = ERROR_SUCCESS;
  for (size_t attempt = 0;; ++attempt) {
    error = open_without_reparse(root, path, access, share, options, output);
    if (!error || !is_sharing_or_lock_error(error) || attempt >= transient_lock_retry_count) break;
    Sleep(transient_lock_delays_ms[attempt]);
  }
  return error;
}
/* A drive letter is an object-manager symbolic link, which Windows 10 refuses to
   traverse under OBJ_DONT_REPARSE. Resolve only the volume root, then reject every
   file-system reparse point below it. */
static DWORD open_absolute_without_reparse(LPCWSTR path, size_t length, ACCESS_MASK access,
    ULONG share, ULONG options, HANDLE *output) {
  if (!path || length < 3 || length > 32760 || path[1] != L':' || path[2] != L'\\' ||
      !((path[0] >= L'A' && path[0] <= L'Z') || (path[0] >= L'a' && path[0] <= L'z'))) return ERROR_BAD_PATHNAME;
  WCHAR volume[] = L"\\??\\X:\\";
  volume[4] = path[0];
  if (length == 3) return open_file_object(NULL, volume, access, share, options, 0, output);
  HANDLE root = INVALID_HANDLE_VALUE;
  DWORD error = open_file_object(NULL, volume, FILE_TRAVERSE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
    FILE_DIRECTORY_FILE, 0, &root);
  if (error) return error;
  WCHAR *relative = calloc(length - 2, sizeof(WCHAR));
  if (!relative) { CloseHandle(root); return ERROR_NOT_ENOUGH_MEMORY; }
  wmemcpy(relative, path + 3, length - 3);
  error = open_without_reparse(root, relative, access, share, options, output);
  free(relative); CloseHandle(root);
  return error;
}
static BOOL safe_relative_path(LPCWSTR path) {
  if (!path || !path[0]) return FALSE;
  LPCWSTR segment = path;
  for (LPCWSTR cursor = path;; ++cursor) {
    if ((*cursor && *cursor < 32) || *cursor == 127 || *cursor == L':' || *cursor == L'/' ||
        *cursor == L'*' || *cursor == L'?' || *cursor == L'<' || *cursor == L'>' || *cursor == L'|' || *cursor == L'\"') return FALSE;
    if (*cursor == L'\\' || !*cursor) {
      size_t length = (size_t)(cursor - segment);
      if (!length || segment[length - 1] == L'.' || segment[length - 1] == L' ') return FALSE;
      if (!*cursor) return TRUE;
      segment = cursor + 1;
    }
  }
}
__declspec(dllexport) DWORD WINAPI RemovePayload(LPCWSTR relative, BOOL directory) {
  if (!leaseHeld || removalDirectory == INVALID_HANDLE_VALUE ||
      removalExecutable == INVALID_HANDLE_VALUE || !safe_relative_path(relative)) return ERROR_INVALID_PARAMETER;
  HANDLE file = INVALID_HANDLE_VALUE;
  DWORD error = open_without_reparse_retry(removalDirectory, relative, DELETE | FILE_READ_ATTRIBUTES,
    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
    directory ? FILE_DIRECTORY_FILE : FILE_NON_DIRECTORY_FILE, &file);
  if (error) return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND ? ERROR_SUCCESS : error;
  BY_HANDLE_FILE_INFORMATION info;
  if (!GetFileInformationByHandle(file, &info)) error = GetLastError();
  else if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) error = ERROR_ACCESS_DENIED;
  else {
    FILE_DISPOSITION_INFO remove = {TRUE};
    if (!SetFileInformationByHandle(file, FileDispositionInfo, &remove, sizeof(remove))) error = GetLastError();
  }
  CloseHandle(file);
  return directory && error == ERROR_DIR_NOT_EMPTY ? ERROR_SUCCESS : error;
}

#define INVENTORY_LIMIT 4096
#define INVENTORY_FILE L"resources\\installation-files.txt"
typedef struct {
  WCHAR *path;
  BOOL directory;
  BOOL seen;
} inventory_entry;
typedef struct {
  WCHAR *text;
  WCHAR *version;
  inventory_entry *entries;
  DWORD count;
} installation_inventory;
static void release_inventory(installation_inventory *inventory) {
  free(inventory->entries); free(inventory->text); ZeroMemory(inventory, sizeof(*inventory));
}
static BOOL same_name(LPCWSTR left, LPCWSTR right) {
  return CompareStringOrdinal(left, -1, right, -1, TRUE) == CSTR_EQUAL;
}
static DWORD read_inventory(HANDLE directory, installation_inventory *inventory) {
  ZeroMemory(inventory, sizeof(*inventory));
  HANDLE file = INVALID_HANDLE_VALUE;
  DWORD error = open_without_reparse_retry(directory, INVENTORY_FILE, GENERIC_READ,
    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_NON_DIRECTORY_FILE, &file);
  if (error) { set_detail_path(L"open inventory failed", INVENTORY_FILE); return error; }
  LARGE_INTEGER size; BY_HANDLE_FILE_INFORMATION info;
  if (!GetFileSizeEx(file, &size) || !GetFileInformationByHandle(file, &info)) {
    error = GetLastError();
    set_detail_path(L"stat inventory failed", INVENTORY_FILE);
  } else if (size.QuadPart < 64 || size.QuadPart > 1048576 || size.QuadPart % sizeof(WCHAR) ||
      info.nNumberOfLinks != 1 || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
    error = ERROR_INVALID_DATA;
    set_detail(L"invalid inventory metadata");
  }
  if (!error) {
    inventory->text = calloc((size_t)size.QuadPart / sizeof(WCHAR) + 1, sizeof(WCHAR));
    inventory->entries = calloc(INVENTORY_LIMIT, sizeof(inventory_entry));
    if (!inventory->text || !inventory->entries) error = ERROR_NOT_ENOUGH_MEMORY;
  }
  if (!error) {
    DWORD read = 0;
    if (!ReadFile(file, inventory->text, (DWORD)size.QuadPart, &read, NULL)) error = GetLastError();
    else if (read != (DWORD)size.QuadPart) error = ERROR_INVALID_DATA;
  }
  CloseHandle(file);
  if (!error) {
    size_t characters = (size_t)size.QuadPart / sizeof(WCHAR);
    if (inventory->text[0] != 0xFEFF || inventory->text[characters - 1] != L'\n') error = ERROR_INVALID_DATA;
    for (size_t index = 1; index < characters && !error; ++index)
      if (!inventory->text[index]) error = ERROR_INVALID_DATA;
  }
  WCHAR *line = !error ? inventory->text + 1 : NULL;
  unsigned header = 0;
  BOOL hasExecutable = FALSE, hasUninstaller = FALSE, hasInventory = FALSE;
  while (!error && line && *line) {
    WCHAR *next = wcschr(line, L'\n');
    if (!next) { error = ERROR_INVALID_DATA; break; }
    *next++ = 0;
    if (header == 0) {
      if (wcscmp(line, L"magnitude-installation-v1")) error = ERROR_INVALID_DATA;
    } else if (header == 1) {
      if (!line[0] || wcslen(line) > 255) error = ERROR_INVALID_DATA;
      for (WCHAR *cursor = line; *cursor; ++cursor)
        if (!((*cursor >= L'0' && *cursor <= L'9') || (*cursor >= L'A' && *cursor <= L'Z') ||
            (*cursor >= L'a' && *cursor <= L'z') || *cursor == L'.' || *cursor == L'+' || *cursor == L'-')) error = ERROR_INVALID_DATA;
      inventory->version = line;
    } else {
      if ((line[0] != L'F' && line[0] != L'D') || line[1] != L'\t' ||
          !safe_relative_path(line + 2) || inventory->count == INVENTORY_LIMIT) { error = ERROR_INVALID_DATA; break; }
      for (DWORD index = 0; index < inventory->count; ++index)
        if (same_name(inventory->entries[index].path, line + 2)) error = ERROR_INVALID_DATA;
      inventory_entry *entry = &inventory->entries[inventory->count++];
      entry->path = line + 2; entry->directory = line[0] == L'D';
      if (!entry->directory) {
        if (same_name(entry->path, L"Magnitude.exe")) hasExecutable = TRUE;
        if (same_name(entry->path, L"Uninstall Magnitude.exe")) hasUninstaller = TRUE;
        if (same_name(entry->path, INVENTORY_FILE)) hasInventory = TRUE;
      }
    }
    ++header; line = next;
  }
  if (!error && (!hasExecutable || !hasUninstaller || !hasInventory)) error = ERROR_INVALID_DATA;
  if (error) release_inventory(inventory);
  return error;
}
static DWORD inspect_inventory_directory(HANDLE directory, installation_inventory *inventory,
    WCHAR *relative, size_t prefix, unsigned depth) {
  if (depth > 128) return ERROR_DIRECTORY;
  BYTE *buffer = malloc(65536);
  if (!buffer) return ERROR_NOT_ENOUGH_MEMORY;
  DWORD error = ERROR_SUCCESS;
  FILE_INFO_BY_HANDLE_CLASS query = FileIdBothDirectoryRestartInfo;
  for (;;) {
    if (!GetFileInformationByHandleEx(directory, query, buffer, 65536)) {
      error = GetLastError();
      if (error == ERROR_NO_MORE_FILES) error = ERROR_SUCCESS;
      break;
    }
    FILE_ID_BOTH_DIR_INFO *entry = (FILE_ID_BOTH_DIR_INFO *)buffer;
    for (;;) {
      size_t length = entry->FileNameLength / sizeof(WCHAR);
      if (entry->FileNameLength % sizeof(WCHAR) || !length || prefix + length >= 32767) { error = ERROR_BAD_PATHNAME; break; }
      BOOL dot = (length == 1 && entry->FileName[0] == L'.') ||
        (length == 2 && entry->FileName[0] == L'.' && entry->FileName[1] == L'.');
      if (!dot) {
        wmemcpy(relative + prefix, entry->FileName, length); relative[prefix + length] = 0;
        inventory_entry *known = NULL;
        for (DWORD index = 0; index < inventory->count; ++index)
          if (same_name(inventory->entries[index].path, relative)) { known = &inventory->entries[index]; break; }
        BOOL isDirectory = (entry->FileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
        if (!known || known->seen || known->directory != isDirectory || (entry->FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
          if (entry->FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) set_detail_path(L"reparse point", relative);
          else if (!known) set_detail_path(isDirectory ? L"unexpected directory" : L"unexpected file", relative);
          else if (known->seen) set_detail_path(L"duplicate entry", relative);
          else set_detail_path(L"entry type mismatch", relative);
          error = ERROR_INVALID_DATA; break;
        }
        known->seen = TRUE;
        HANDLE child = INVALID_HANDLE_VALUE;
        error = open_without_reparse_retry(directory, relative + prefix, FILE_READ_ATTRIBUTES | (isDirectory ? FILE_LIST_DIRECTORY : 0),
          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, isDirectory ? FILE_DIRECTORY_FILE : FILE_NON_DIRECTORY_FILE, &child);
        if (error) { set_detail_path(L"open entry failed", relative); break; }
        BY_HANDLE_FILE_INFORMATION childInfo;
        if (!GetFileInformationByHandle(child, &childInfo)) {
          error = GetLastError();
          set_detail_path(L"stat entry failed", relative);
        } else if ((!isDirectory && childInfo.nNumberOfLinks != 1) || (childInfo.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
          set_detail_path((childInfo.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) ? L"reparse point" : L"hard-linked file", relative);
          error = ERROR_INVALID_DATA;
        }
        if (!error && isDirectory) {
          relative[prefix + length] = L'\\'; relative[prefix + length + 1] = 0;
          error = inspect_inventory_directory(child, inventory, relative, prefix + length + 1, depth + 1);
        }
        CloseHandle(child);
        relative[prefix] = 0;
        if (error) break;
      }
      if (!entry->NextEntryOffset) break;
      entry = (FILE_ID_BOTH_DIR_INFO *)((BYTE *)entry + entry->NextEntryOffset);
    }
    if (error) break;
    query = FileIdBothDirectoryInfo;
  }
  free(buffer); return error;
}
static DWORD inspect_inventory(HANDLE directory, installation_inventory *inventory, BOOL allowMissing) {
  WCHAR *relative = calloc(32768, sizeof(WCHAR));
  if (!relative) return ERROR_NOT_ENOUGH_MEMORY;
  for (DWORD index = 0; index < inventory->count; ++index) inventory->entries[index].seen = FALSE;
  DWORD error = inspect_inventory_directory(directory, inventory, relative, 0, 0);
  free(relative);
  if (!error && !allowMissing) for (DWORD index = 0; index < inventory->count; ++index)
    if (!inventory->entries[index].seen) {
      set_detail_path(inventory->entries[index].directory ? L"missing directory" : L"missing file", inventory->entries[index].path);
      error = ERROR_FILE_NOT_FOUND; break;
    }
  return error;
}

/* Request DELETE only to rename or remove the directory itself. Windows 10 refuses to
   rename an entry into a directory while a handle to it holds DELETE. */
static DWORD open_installation_directory(LPCWSTR path, ACCESS_MASK access, HANDLE *directory) {
  if (!path) return ERROR_BAD_PATHNAME;
  DWORD error = ERROR_SUCCESS;
  for (size_t attempt = 0;; ++attempt) {
    error = open_absolute_without_reparse(path, wcslen(path), READ_CONTROL | FILE_READ_ATTRIBUTES | FILE_LIST_DIRECTORY | access,
      FILE_SHARE_READ | FILE_SHARE_WRITE, FILE_DIRECTORY_FILE, directory);
    if (!error || !is_sharing_or_lock_error(error) || attempt >= transient_lock_retry_count) break;
    Sleep(transient_lock_delays_ms[attempt]);
  }
  if (error) set_detail_path(L"open installation directory failed", path);
  if (!error) {
    WCHAR detail[512];
    error = magnitude_validate_private_directory_detail(*directory, detail, 512);
    if (error) set_detail_path(detail[0] ? detail : L"private directory ACL validation failed", path);
  }
  if (error && *directory != INVALID_HANDLE_VALUE) { CloseHandle(*directory); *directory = INVALID_HANDLE_VALUE; }
  return error;
}
static DWORD open_staged_payload(HANDLE stage, HANDLE *payload) {
  DWORD error = open_without_reparse_retry(stage, L"payload", READ_CONTROL | WRITE_DAC | DELETE | FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES,
    FILE_SHARE_READ | FILE_SHARE_WRITE, FILE_DIRECTORY_FILE, payload);
  if (error) set_detail(L"open staged payload failed");
  return error;
}
/* Inspection grants no replacement rights and never changes an existing installation. */
__declspec(dllexport) DWORD WINAPI ValidateOwnedInstallation(LPCWSTR path, LPCWSTR version) {
  clear_detail();
  if (!version || !version[0]) { set_detail(L"missing expected version"); return ERROR_INVALID_PARAMETER; }
  HANDLE directory = INVALID_HANDLE_VALUE;
  DWORD error = open_installation_directory(path, 0, &directory);
  if (error) return error;
  installation_inventory inventory;
  error = read_inventory(directory, &inventory);
  if (!error && wcscmp(inventory.version, version)) {
    set_detail_path(L"inventory version mismatch", inventory.version);
    error = ERROR_INVALID_DATA;
  }
  if (!error) error = inspect_inventory(directory, &inventory, FALSE);
  release_inventory(&inventory); CloseHandle(directory);
  return error;
}

static DWORD rename_directory(HANDLE directory, HANDLE parent, LPCWSTR leaf) {
  if (!safe_relative_path(leaf) || wcschr(leaf, L'\\')) return ERROR_BAD_PATHNAME;
  size_t nameBytes = wcslen(leaf) * sizeof(WCHAR);
  size_t size = sizeof(FILE_RENAME_INFO) + nameBytes;
  FILE_RENAME_INFO *rename = calloc(1, size);
  if (!rename) return ERROR_NOT_ENOUGH_MEMORY;
  rename->RootDirectory = parent;
  rename->FileNameLength = (DWORD)nameBytes;
  memcpy(rename->FileName, leaf, nameBytes);
  typedef NTSTATUS (NTAPI *SetInformationFile)(HANDLE, PIO_STATUS_BLOCK, PVOID, ULONG, FILE_INFORMATION_CLASS);
  HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
  FARPROC symbol = ntdll ? GetProcAddress(ntdll, "NtSetInformationFile") : NULL;
  SetInformationFile setInformation;
  if (!symbol || sizeof(symbol) != sizeof(setInformation)) { free(rename); return ERROR_PROC_NOT_FOUND; }
  memcpy(&setInformation, &symbol, sizeof(setInformation));
  IO_STATUS_BLOCK status;
  /* FileRenameInformation (10) accepts a name relative to the retained target.
     Retry transient NTFS handle locks (exiting child processes, antivirus scanners). */
  DWORD error = ERROR_SUCCESS;
  for (size_t attempt = 0;; ++attempt) {
    NTSTATUS result = setInformation(directory, &status, rename, (ULONG)size, (FILE_INFORMATION_CLASS)10);
    error = result < 0 ? RtlNtStatusToDosError(result) : ERROR_SUCCESS;
    if (!error || !is_transient_lock_error(error) || attempt >= transient_lock_retry_count) break;
    Sleep(transient_lock_delays_ms[attempt]);
  }
  if (error) set_detail_path(L"rename directory failed", leaf);
  free(rename); return error;
}
static DWORD require_absent_child(HANDLE parent, LPCWSTR leaf) {
  HANDLE child = INVALID_HANDLE_VALUE;
  DWORD error = open_without_reparse(parent, leaf, FILE_READ_ATTRIBUTES,
    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, 0, &child);
  if (!error) { CloseHandle(child); return ERROR_ALREADY_EXISTS; }
  return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND ? ERROR_SUCCESS : error;
}
static void close_replacement(void) {
  if (replacementDirectory != INVALID_HANDLE_VALUE) CloseHandle(replacementDirectory);
  if (previousDirectory != INVALID_HANDLE_VALUE) CloseHandle(previousDirectory);
  if (installationParent != INVALID_HANDLE_VALUE) CloseHandle(installationParent);
  replacementDirectory = previousDirectory = installationParent = INVALID_HANDLE_VALUE;
  installationLeaf[0] = 0;
}
static DWORD retain_installation_parent(LPCWSTR path) {
  if (!path || installationParent != INVALID_HANDLE_VALUE) return ERROR_INVALID_PARAMETER;
  LPCWSTR leaf = wcsrchr(path, L'\\');
  if (!leaf || leaf == path || wcslen(leaf + 1) >= 256 || !safe_relative_path(leaf + 1)) return ERROR_BAD_PATHNAME;
  DWORD error = ERROR_SUCCESS;
  size_t parentLen = leaf == path + 2 ? 3 : (size_t)(leaf - path);
  for (size_t attempt = 0;; ++attempt) {
    error = open_absolute_without_reparse(path, parentLen, FILE_LIST_DIRECTORY | FILE_ADD_SUBDIRECTORY,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_DIRECTORY_FILE, &installationParent);
    if (!error || !is_sharing_or_lock_error(error) || attempt >= transient_lock_retry_count) break;
    Sleep(transient_lock_delays_ms[attempt]);
  }
  if (error) set_detail_path(L"open installation parent failed", path);
  else wcscpy(installationLeaf, leaf + 1);
  return error;
}
/* Both trees are validated before the first rename. Retained handles keep the
   rollback targets stable until registration commits or rollback completes. */
__declspec(dllexport) DWORD WINAPI BeginReplacement(LPCWSTR path, LPCWSTR oldVersion, LPCWSTR newVersion) {
  clear_detail();
  if (!leaseHeld || stageDirectory == INVALID_HANDLE_VALUE || installationParent != INVALID_HANDLE_VALUE ||
      !path || !oldVersion || !newVersion) return ERROR_INVALID_PARAMETER;
  DWORD error = retain_installation_parent(path);
  if (!error) error = require_absent_child(stageDirectory, L"previous");
  if (!error) {
    error = open_installation_directory(path, DELETE | WRITE_DAC, &previousDirectory);
    if (error && is_transient_lock_error(error) && terminate_orphaned_install_processes(path) > 0) {
      error = open_installation_directory(path, DELETE | WRITE_DAC, &previousDirectory);
    }
    if (error && is_transient_lock_error(error)) {
      HANDLE probe = INVALID_HANDLE_VALUE;
      WCHAR lockers[256];
      open_absolute_without_reparse(path, wcslen(path), FILE_READ_ATTRIBUTES,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_DIRECTORY_FILE, &probe);
      describe_locking_processes(probe, path, lockers, 256);
      if (probe != INVALID_HANDLE_VALUE) CloseHandle(probe);
      append_detail_locked_by(lockers);
    }
  }
  if (!error) {
    WCHAR detail[512];
    error = magnitude_upgrade_private_directory_detail(previousDirectory, detail, 512);
    if (error) set_detail_path(detail[0] ? detail : L"installation directory ACL validation failed", path);
  }
  if (!error) error = open_staged_payload(stageDirectory, &replacementDirectory);
  if (!error) {
    WCHAR detail[512];
    error = magnitude_upgrade_private_directory_detail(replacementDirectory, detail, 512);
    if (error) set_detail(detail[0] ? detail : L"staged payload ACL validation failed");
  }
  installation_inventory oldInventory = {0}, newInventory = {0};
  if (!error) error = read_inventory(previousDirectory, &oldInventory);
  if (!error && wcscmp(oldInventory.version, oldVersion)) { set_detail_path(L"old inventory version mismatch", oldInventory.version); error = ERROR_INVALID_DATA; }
  if (!error) error = inspect_inventory(previousDirectory, &oldInventory, FALSE);
  if (!error) error = read_inventory(replacementDirectory, &newInventory);
  if (!error && wcscmp(newInventory.version, newVersion)) { set_detail_path(L"new inventory version mismatch", newInventory.version); error = ERROR_INVALID_DATA; }
  if (!error) error = inspect_inventory(replacementDirectory, &newInventory, FALSE);
  release_inventory(&oldInventory); release_inventory(&newInventory);
  if (error) { close_replacement(); return error; }
  error = rename_directory(previousDirectory, stageDirectory, L"previous");
  if (error && is_transient_lock_error(error) && terminate_orphaned_install_processes(path) > 0) {
    error = rename_directory(previousDirectory, stageDirectory, L"previous");
  }
  if (error) {
    if (is_transient_lock_error(error)) {
      WCHAR lockers[256];
      describe_locking_processes(previousDirectory, path, lockers, 256);
      append_detail_locked_by(lockers);
    }
    close_replacement(); return error;
  }
  error = rename_directory(replacementDirectory, installationParent, installationLeaf);
  if (error) {
    DWORD rollback = rename_directory(previousDirectory, installationParent, installationLeaf);
    if (!rollback) close_replacement();
    /* An incomplete rollback retains previous; scratch cleanup must refuse it. */
    return rollback ? rollback : error;
  }
  return ERROR_SUCCESS;
}
__declspec(dllexport) DWORD WINAPI RollbackReplacement(void) {
  clear_detail();
  if (!leaseHeld || installationParent == INVALID_HANDLE_VALUE || replacementDirectory == INVALID_HANDLE_VALUE ||
      previousDirectory == INVALID_HANDLE_VALUE) return ERROR_INVALID_HANDLE;
  DWORD error = rename_directory(replacementDirectory, stageDirectory, L"payload");
  if (!error) error = rename_directory(previousDirectory, installationParent, installationLeaf);
  if (!error) close_replacement();
  return error;
}
/* Publishes a fresh installation from the private stage using the same handle-relative
   rename and transient-lock retry path as in-place upgrades. */
__declspec(dllexport) DWORD WINAPI CommitStage(LPCWSTR path) {
  clear_detail();
  if (!leaseHeld || stageDirectory == INVALID_HANDLE_VALUE || installationParent != INVALID_HANDLE_VALUE ||
      !path) return ERROR_INVALID_PARAMETER;
  DWORD error = retain_installation_parent(path);
  if (!error) error = open_staged_payload(stageDirectory, &replacementDirectory);
  if (!error) {
    WCHAR detail[512];
    error = magnitude_upgrade_private_directory_detail(replacementDirectory, detail, 512);
    if (error) set_detail(detail[0] ? detail : L"staged payload ACL validation failed");
  }
  if (!error) error = rename_directory(replacementDirectory, installationParent, installationLeaf);
  close_replacement();
  return error;
}
/* Verifies free space on the destination volume before extracting the payload. */
__declspec(dllexport) DWORD WINAPI CheckDiskSpace(LPCWSTR path, DWORD requiredKiB) {
  clear_detail();
  if (!leaseHeld || !path || !path[0]) return ERROR_INVALID_PARAMETER;
  if (!requiredKiB) return ERROR_SUCCESS;
  WCHAR probe[32768];
  DWORD length = GetFullPathNameW(path, 32768, probe, NULL);
  if (!length || length >= 32768) return ERROR_BAD_PATHNAME;
  for (;;) {
    DWORD attributes = GetFileAttributesW(probe);
    if (attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY)) break;
    WCHAR *separator = wcsrchr(probe, L'\\');
    if (!separator || separator <= probe + 2) {
      if (wcslen(probe) >= 3 && probe[1] == L':' && probe[2] == L'\\') {
        probe[3] = 0;
        break;
      }
      return ERROR_PATH_NOT_FOUND;
    }
    *separator = 0;
  }
  ULARGE_INTEGER available = {0};
  if (!GetDiskFreeSpaceExW(probe, &available, NULL, NULL)) return GetLastError();
  ULONGLONG requiredBytes = (ULONGLONG)requiredKiB * 1024ULL;
  return available.QuadPart < requiredBytes ? ERROR_DISK_FULL : ERROR_SUCCESS;
}

static DWORD retire_entry(HANDLE directory, const inventory_entry *entry) {
  HANDLE file = INVALID_HANDLE_VALUE;
  DWORD error = open_without_reparse_retry(directory, entry->path, DELETE | FILE_READ_ATTRIBUTES,
    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
    entry->directory ? FILE_DIRECTORY_FILE : FILE_NON_DIRECTORY_FILE, &file);
  if (error) return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND ? ERROR_SUCCESS : error;
  BY_HANDLE_FILE_INFORMATION info;
  if (!GetFileInformationByHandle(file, &info)) error = GetLastError();
  else if ((!entry->directory && info.nNumberOfLinks != 1) || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) error = ERROR_INVALID_DATA;
  if (!error) {
    FILE_DISPOSITION_INFO remove = {TRUE};
    if (!SetFileInformationByHandle(file, FileDispositionInfo, &remove, sizeof(remove))) error = GetLastError();
  }
  CloseHandle(file); return error;
}
/* Never recursively clear the previous installation: the inventory authorizes
   exact owned names, and unexpected files must survive even after commit. */
static DWORD retire_inventory(HANDLE directory, LPCWSTR version) {
  installation_inventory inventory;
  DWORD error = read_inventory(directory, &inventory);
  if (!error && wcscmp(inventory.version, version)) error = ERROR_INVALID_DATA;
  if (!error) error = inspect_inventory(directory, &inventory, TRUE);
  for (DWORD index = 0; !error && index < inventory.count; ++index) {
    inventory_entry *entry = &inventory.entries[index];
    if (!entry->directory && !same_name(entry->path, INVENTORY_FILE)) error = retire_entry(directory, entry);
  }
  for (int depth = 128; !error && depth >= 0; --depth) {
    for (DWORD index = 0; !error && index < inventory.count; ++index) {
      inventory_entry *entry = &inventory.entries[index];
      if (!entry->directory || same_name(entry->path, L"resources")) continue;
      int count = 0;
      for (LPCWSTR cursor = entry->path; *cursor; ++cursor) if (*cursor == L'\\') ++count;
      if (count == depth) error = retire_entry(directory, entry);
    }
  }
  /* Retain the inventory until the rest has retired, so partial cleanup can retry. */
  if (!error) error = inspect_inventory(directory, &inventory, TRUE);
  inventory_entry record = {(WCHAR *)INVENTORY_FILE, FALSE, FALSE};
  inventory_entry resources = {L"resources", TRUE, FALSE};
  if (!error) error = retire_entry(directory, &record);
  if (!error) error = retire_entry(directory, &resources);
  if (!error) {
    FILE_DISPOSITION_INFO remove = {TRUE};
    if (!SetFileInformationByHandle(directory, FileDispositionInfo, &remove, sizeof(remove))) error = GetLastError();
  }
  release_inventory(&inventory); return error;
}
__declspec(dllexport) DWORD WINAPI FinishReplacement(LPCWSTR previousVersion) {
  if (!leaseHeld || installationParent == INVALID_HANDLE_VALUE || previousDirectory == INVALID_HANDLE_VALUE ||
      !previousVersion) return ERROR_INVALID_HANDLE;
  DWORD error = retire_inventory(previousDirectory, previousVersion);
  close_replacement();
  return error;
}

#define STARTUP_NAME L"dev.magnitude.desktop"
#define RUN_KEY L"Software\\Microsoft\\Windows\\CurrentVersion\\Run"
#define APPROVAL_KEY L"Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\StartupApproved\\Run"

/* Retain deletion access before mutation, rejecting existing/future incompatible
   opens. Final retirement acts on this exact file after other removal succeeds. */
static DWORD open_removal_metadata(LPCWSTR path, HANDLE *output) {
  DWORD error = open_without_reparse_retry(removalDirectory, path, GENERIC_READ | DELETE,
    FILE_SHARE_READ | FILE_SHARE_DELETE, FILE_NON_DIRECTORY_FILE, output);
  if (error) return error;
  BY_HANDLE_FILE_INFORMATION info;
  if (!GetFileInformationByHandle(*output, &info)) return GetLastError();
  if (GetFileType(*output) != FILE_TYPE_DISK || info.nNumberOfLinks != 1 ||
      (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_READONLY)))
    return ERROR_ACCESS_DENIED;
  return ERROR_SUCCESS;
}
/* The retained installed uninstaller is the removal record. Its bytes must match
   this executing NSIS self-copy before any payload or registration is changed.
   Keep removalDirectory without DELETE so an unrelated Explorer/terminal CWD does not
   abort uninstall; optional empty-root deletion reopens by verified file identity. */
__declspec(dllexport) DWORD WINAPI AcquireRemovalExecutable(LPCWSTR executable) {
  clear_detail();
  if (!leaseHeld || !executable) return ERROR_INVALID_PARAMETER;
  if (removalExecutable != INVALID_HANDLE_VALUE) return ERROR_ALREADY_EXISTS;
  LPCWSTR leaf = wcsrchr(executable, L'\\');
  if (!leaf || leaf == executable || executable[1] != L':' || executable[2] != L'\\' ||
      wcscmp(leaf + 1, L"Uninstall Magnitude.exe")) return ERROR_BAD_PATHNAME;
  size_t dirLen = (size_t)(leaf - executable);
  if (dirLen >= 32768) return ERROR_BAD_PATHNAME;
  wmemcpy(removalDirectoryPath, executable, dirLen);
  removalDirectoryPath[dirLen] = 0;
  DWORD error = ERROR_SUCCESS;
  for (size_t attempt = 0;; ++attempt) {
    error = open_absolute_without_reparse(executable, dirLen, FILE_READ_ATTRIBUTES | FILE_TRAVERSE,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_DIRECTORY_FILE, &removalDirectory);
    if (!error || !is_sharing_or_lock_error(error) || attempt >= transient_lock_retry_count) break;
    Sleep(transient_lock_delays_ms[attempt]);
  }
  if (!error) {
    BY_HANDLE_FILE_INFORMATION info;
    if (!GetFileInformationByHandle(removalDirectory, &info)) error = GetLastError();
    else if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) error = ERROR_ACCESS_DENIED;
  } else {
    set_detail_path(L"open installation directory for removal failed", removalDirectoryPath);
  }
  if (!error) {
    error = open_removal_metadata(leaf + 1, &removalExecutable);
    if (error && is_transient_lock_error(error) && terminate_orphaned_install_processes(removalDirectoryPath) > 0) {
      error = open_removal_metadata(leaf + 1, &removalExecutable);
    }
    if (error) {
      set_detail_path(L"open installed uninstaller failed", leaf + 1);
      if (is_transient_lock_error(error)) {
        WCHAR lockers[256];
        describe_locking_processes(removalDirectory, removalDirectoryPath, lockers, 256);
        append_detail_locked_by(lockers);
      }
    }
  }
  HANDLE current = INVALID_HANDLE_VALUE;
  WCHAR path[32768];
  if (!error) {
    DWORD count = GetModuleFileNameW(NULL, path, 32768);
    if (!count || count >= 32768) error = ERROR_BAD_PATHNAME;
  }
  if (!error) {
    current = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
      NULL, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    if (current == INVALID_HANDLE_VALUE) error = GetLastError();
  }
  if (!error) {
    BY_HANDLE_FILE_INFORMATION installedInfo, currentInfo;
    LARGE_INTEGER installedSize, currentSize;
    if (!GetFileInformationByHandle(removalExecutable, &installedInfo) ||
        !GetFileInformationByHandle(current, &currentInfo) ||
        !GetFileSizeEx(removalExecutable, &installedSize) || !GetFileSizeEx(current, &currentSize))
      error = GetLastError();
    else if (currentInfo.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY))
      error = ERROR_ACCESS_DENIED;
    else if (installedInfo.dwVolumeSerialNumber == currentInfo.dwVolumeSerialNumber &&
        installedInfo.nFileIndexHigh == currentInfo.nFileIndexHigh &&
        installedInfo.nFileIndexLow == currentInfo.nFileIndexLow)
      error = ERROR_NOT_SUPPORTED; /* Never mutate when invoked in place with _?=. */
    else if (installedSize.QuadPart != currentSize.QuadPart || installedSize.QuadPart <= 0)
      error = ERROR_INVALID_DATA;
  }
  BYTE installedBytes[16384], currentBytes[16384];
  while (!error) {
    DWORD installedCount = 0, currentCount = 0;
    if (!ReadFile(removalExecutable, installedBytes, sizeof(installedBytes), &installedCount, NULL) ||
        !ReadFile(current, currentBytes, sizeof(currentBytes), &currentCount, NULL)) {
      error = GetLastError(); break;
    }
    if (installedCount != currentCount || memcmp(installedBytes, currentBytes, installedCount)) {
      error = ERROR_INVALID_DATA; break;
    }
    if (!installedCount) break;
  }
  if (current != INVALID_HANDLE_VALUE) CloseHandle(current);
  if (error && removalExecutable != INVALID_HANDLE_VALUE) {
    CloseHandle(removalExecutable); removalExecutable = INVALID_HANDLE_VALUE;
  }
  if (error && removalDirectory != INVALID_HANDLE_VALUE) {
    CloseHandle(removalDirectory); removalDirectory = INVALID_HANDLE_VALUE;
    removalDirectoryPath[0] = 0;
  }
  return error;
}
__declspec(dllexport) DWORD WINAPI RemoveRemovalExecutable(void) {
  if (!leaseHeld || removalExecutable == INVALID_HANDLE_VALUE) return ERROR_INVALID_HANDLE;
  FILE_DISPOSITION_INFO remove = {TRUE};
  if (!SetFileInformationByHandle(removalExecutable, FileDispositionInfo, &remove, sizeof(remove)))
    return GetLastError();
  CloseHandle(removalExecutable); removalExecutable = INVALID_HANDLE_VALUE;
  /* Empty root cleanup is optional: unrelated files or an open Explorer/CWD keep their directory. */
  BY_HANDLE_FILE_INFORMATION retained = {0};
  BOOL known = removalDirectory != INVALID_HANDLE_VALUE && GetFileInformationByHandle(removalDirectory, &retained);
  if (removalDirectory != INVALID_HANDLE_VALUE) {
    CloseHandle(removalDirectory); removalDirectory = INVALID_HANDLE_VALUE;
  }
  if (known && removalDirectoryPath[0]) {
    HANDLE directory = INVALID_HANDLE_VALUE;
    if (!open_absolute_without_reparse(removalDirectoryPath, wcslen(removalDirectoryPath), DELETE | FILE_READ_ATTRIBUTES,
        FILE_SHARE_READ | FILE_SHARE_WRITE, FILE_DIRECTORY_FILE, &directory)) {
      BY_HANDLE_FILE_INFORMATION reopened = {0};
      if (GetFileInformationByHandle(directory, &reopened) &&
          reopened.dwVolumeSerialNumber == retained.dwVolumeSerialNumber &&
          reopened.nFileIndexHigh == retained.nFileIndexHigh &&
          reopened.nFileIndexLow == retained.nFileIndexLow) {
        SetFileInformationByHandle(directory, FileDispositionInfo, &remove, sizeof(remove));
      }
      CloseHandle(directory);
    }
  }
  removalDirectoryPath[0] = 0;
  return ERROR_SUCCESS;
}

/* This directory is installer-owned scratch, unlike the published installation.
   Single-component opens are relative to retained handles and never follow links. */
#define STAGE_MARKER L".magnitude-installation-stage"
static DWORD first_stage_entry(HANDLE directory, BYTE *buffer, BOOL ignoreMarker, WCHAR name[256], BOOL *present) {
  BOOL found = FALSE;
  DWORD error = ERROR_SUCCESS;
  FILE_INFO_BY_HANDLE_CLASS query = FileIdBothDirectoryRestartInfo;
  for (;;) {
    if (!GetFileInformationByHandleEx(directory, query, buffer, 65536)) {
      error = GetLastError();
      if (error == ERROR_NO_MORE_FILES) error = ERROR_SUCCESS;
      break;
    }
    FILE_ID_BOTH_DIR_INFO *entry = (FILE_ID_BOTH_DIR_INFO *)buffer;
    for (;;) {
      DWORD length = entry->FileNameLength / sizeof(WCHAR);
      if (entry->FileNameLength % sizeof(WCHAR) || length >= 256) { error = ERROR_BAD_PATHNAME; break; }
      if (!(length == 1 && entry->FileName[0] == L'.') &&
          !(length == 2 && entry->FileName[0] == L'.' && entry->FileName[1] == L'.')) {
        wmemcpy(name, entry->FileName, length); name[length] = 0;
        if (!ignoreMarker || !same_name(name, STAGE_MARKER)) { found = TRUE; break; }
      }
      if (!entry->NextEntryOffset) break;
      entry = (FILE_ID_BOTH_DIR_INFO *)((BYTE *)entry + entry->NextEntryOffset);
    }
    if (found || error) break;
    query = FileIdBothDirectoryInfo;
  }
  *present = found;
  return error;
}

static DWORD clear_scratch(HANDLE directory, unsigned depth) {
  if (depth > 128) return ERROR_DIRECTORY;
  BYTE *buffer = HeapAlloc(GetProcessHeap(), 0, 65536);
  if (!buffer) return ERROR_NOT_ENOUGH_MEMORY;
  DWORD error = ERROR_SUCCESS;
  for (;;) {
    WCHAR name[256]; BOOL found = FALSE;
    error = first_stage_entry(directory, buffer, depth == 0, name, &found);
    if (!found || error) break;
    HANDLE child = INVALID_HANDLE_VALUE;
    error = open_file_object(directory, name, DELETE | FILE_READ_ATTRIBUTES | FILE_LIST_DIRECTORY,
      FILE_SHARE_READ | FILE_SHARE_WRITE, FILE_OPEN_FOR_BACKUP_INTENT, 0, &child);
    if (error) break;
    BY_HANDLE_FILE_INFORMATION info;
    if (!GetFileInformationByHandle(child, &info)) error = GetLastError();
    else if ((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) &&
             !(info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT))
      error = clear_scratch(child, depth + 1);
    if (!error) {
      FILE_DISPOSITION_INFO remove = {TRUE};
      if (!SetFileInformationByHandle(child, FileDispositionInfo, &remove, sizeof(remove))) error = GetLastError();
    }
    CloseHandle(child);
    if (error) break;
    /* Restart enumeration after deletion; directory offsets are not stable. */
  }
  HeapFree(GetProcessHeap(), 0, buffer);
  return error;
}
static WCHAR activeStagePath[32768];

/* Start from a verified volume and create only missing components relative to retained
   directories. Opening with OBJ_DONT_REPARSE prevents a junction redirect. */
static DWORD ensure_parent_directory(LPWSTR path, HANDLE *parent) {
  size_t length = wcslen(path);
  if (length < 3 || (length > 3 && !safe_relative_path(path + 3))) return ERROR_BAD_PATHNAME;
  HANDLE directory = INVALID_HANDLE_VALUE;
  DWORD error = open_absolute_without_reparse(path, 3, FILE_TRAVERSE,
    FILE_SHARE_READ | FILE_SHARE_WRITE, FILE_DIRECTORY_FILE, &directory);
  LPWSTR segment = path + 3;
  while (!error && *segment) {
    LPWSTR separator = wcschr(segment, L'\\');
    if (separator) *separator = 0;
    HANDLE child = INVALID_HANDLE_VALUE;
    error = open_without_reparse(directory, segment, FILE_TRAVERSE | FILE_READ_ATTRIBUTES,
      FILE_SHARE_READ | FILE_SHARE_WRITE, FILE_DIRECTORY_FILE, &child);
    if (missing_path(error)) {
      error = resolve_file_object(directory, segment, FILE_TRAVERSE | FILE_READ_ATTRIBUTES,
        FILE_SHARE_READ | FILE_SHARE_WRITE, FILE_DIRECTORY_FILE, OBJ_DONT_REPARSE, FILE_OPEN_IF, &child);
    }
    if (!error) {
      BY_HANDLE_FILE_INFORMATION info;
      if (!GetFileInformationByHandle(child, &info)) error = GetLastError();
      else if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) error = ERROR_ACCESS_DENIED;
    }
    CloseHandle(directory);
    directory = child;
    if (!separator) break;
    *separator = L'\\';
    segment = separator + 1;
  }
  if (error) {
    if (directory != INVALID_HANDLE_VALUE) CloseHandle(directory);
  } else *parent = directory;
  return error;
}

static DWORD split_parent_path(LPCWSTR path, WCHAR parent[32768], LPCWSTR *leafOut) {
  if (!path) return ERROR_BAD_PATHNAME;
  size_t length = wcslen(path);
  if (length < 4 || length > 32760 || path[1] != L':' || path[2] != L'\\' ||
      !((path[0] >= L'A' && path[0] <= L'Z') || (path[0] >= L'a' && path[0] <= L'z')) ||
      !safe_relative_path(path + 3)) return ERROR_BAD_PATHNAME;
  LPCWSTR leaf = wcsrchr(path, L'\\');
  size_t parentLength = leaf == path + 2 ? 3 : (size_t)(leaf - path);
  wmemcpy(parent, path, parentLength);
  parent[parentLength] = 0;
  if (leafOut) *leafOut = leaf + 1;
  return ERROR_SUCCESS;
}

static DWORD stage_paths(LPCWSTR path, WCHAR parent[32768], WCHAR container[32768], WCHAR payload[32768]) {
  LPCWSTR leaf = NULL;
  DWORD error = split_parent_path(path, parent, &leaf);
  if (error) return error;
  if (wcslen(leaf) + wcslen(L"-installation-stage") > 255)
    return ERROR_BAD_PATHNAME;
  if (swprintf(container, 32768, L"%ls-installation-stage", path) < 0 ||
      swprintf(payload, 32768, L"%ls\\payload", container) < 0) return ERROR_BAD_PATHNAME;
  return ERROR_SUCCESS;
}

/* A legacy default stage predates the marker. Only that exact historical
   location can be recovered without a marker. */
static BOOL legacy_stage(LPCWSTR container) {
  PWSTR local = NULL;
  if (FAILED(SHGetKnownFolderPath(&FOLDERID_LocalAppData, 0, NULL, &local)) || !local) return FALSE;
  WCHAR expected[32768];
  int count = swprintf(expected, 32768, L"%ls\\Programs\\Magnitude-installation-stage", local);
  CoTaskMemFree(local);
  return count > 0 && same_name(expected, container);
}

static DWORD check_stage_marker(HANDLE directory, LPCWSTR container, BOOL *needsMarker) {
  if (needsMarker) *needsMarker = FALSE;
  if (legacy_stage(container)) return ERROR_SUCCESS;
  HANDLE file = INVALID_HANDLE_VALUE;
  DWORD error = open_without_reparse(directory, STAGE_MARKER, FILE_READ_ATTRIBUTES,
    FILE_SHARE_READ | FILE_SHARE_WRITE, FILE_NON_DIRECTORY_FILE, &file);
  if (missing_path(error)) {
    BYTE *buffer = HeapAlloc(GetProcessHeap(), 0, 65536);
    if (!buffer) return ERROR_NOT_ENOUGH_MEMORY;
    WCHAR name[256]; BOOL populated = FALSE;
    error = first_stage_entry(directory, buffer, FALSE, name, &populated);
    HeapFree(GetProcessHeap(), 0, buffer);
    if (error) return error;
    if (populated) return ERROR_INVALID_DATA;
    if (needsMarker) *needsMarker = TRUE;
    return ERROR_SUCCESS;
  }
  if (error) return error;
  BY_HANDLE_FILE_INFORMATION info;
  if (!GetFileInformationByHandle(file, &info)) error = GetLastError();
  else if (info.nNumberOfLinks != 1 || info.nFileSizeHigh || info.nFileSizeLow ||
      (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) error = ERROR_INVALID_DATA;
  CloseHandle(file);
  return error;
}
/* The retained stage handle never holds DELETE, because replacement and rollback rename
   directories into the stage (see open_installation_directory). Removal reopens the container
   only after that handle is released, and deletes it only while it is the same directory. An
   empty container is harmless and reused, so removing it is optional. */
static void remove_empty_stage(void) {
  BY_HANDLE_FILE_INFORMATION retained, reopened;
  BOOL known = GetFileInformationByHandle(stageDirectory, &retained);
  CloseHandle(stageDirectory); stageDirectory = INVALID_HANDLE_VALUE;
  if (!known) return;
  HANDLE directory = INVALID_HANDLE_VALUE;
  if (open_absolute_without_reparse(activeStagePath, wcslen(activeStagePath), DELETE | FILE_READ_ATTRIBUTES,
      FILE_SHARE_READ | FILE_SHARE_WRITE, FILE_DIRECTORY_FILE, &directory)) return;
  if (GetFileInformationByHandle(directory, &reopened) &&
      reopened.dwVolumeSerialNumber == retained.dwVolumeSerialNumber &&
      reopened.nFileIndexHigh == retained.nFileIndexHigh && reopened.nFileIndexLow == retained.nFileIndexLow) {
    FILE_DISPOSITION_INFO remove = {TRUE};
    HANDLE marker = INVALID_HANDLE_VALUE;
    if (!open_without_reparse(directory, STAGE_MARKER, DELETE, FILE_SHARE_READ,
        FILE_NON_DIRECTORY_FILE, &marker)) {
      SetFileInformationByHandle(marker, FileDispositionInfo, &remove, sizeof(remove));
      CloseHandle(marker);
    }
    SetFileInformationByHandle(directory, FileDispositionInfo, &remove, sizeof(remove));
  }
  CloseHandle(directory);
}
/* Clears extraction scratch and removes the then-empty container, after a finished or a
   failed install alike. A retained previous tree keeps the container for recovery. */
__declspec(dllexport) DWORD WINAPI CleanupStage(void) {
  if (!leaseHeld || stageDirectory == INVALID_HANDLE_VALUE) return ERROR_INVALID_HANDLE;
  DWORD error = require_absent_child(stageDirectory, L"previous");
  if (!error) error = clear_scratch(stageDirectory, 0);
  if (!error) remove_empty_stage();
  return error;
}
/* A fixed, private scratch container makes interrupted extraction recoverable.
   The application lease serializes callers; there is no second owner election. */
__declspec(dllexport) DWORD WINAPI CreateStage(LPCWSTR path, LPWSTR output, DWORD capacity) {
  clear_detail();
  if (!output || capacity < 1 || capacity > 32768) return ERROR_INVALID_PARAMETER;
  output[0] = 0;
  if (!leaseHeld) return ERROR_INVALID_HANDLE;
  if (stageDirectory != INVALID_HANDLE_VALUE) return ERROR_ALREADY_EXISTS;
  WCHAR parent[32768], container[32768], payload[32768];
  DWORD error = stage_paths(path, parent, container, payload);
  if (error) return error;
  if (wcslen(payload) >= capacity) return ERROR_BAD_PATHNAME;
  HANDLE parentHandle = INVALID_HANDLE_VALUE;
  error = ensure_parent_directory(parent, &parentHandle);
  if (error) { set_detail_path(L"ensure stage parent failed", parent); return error; }
  PSECURITY_DESCRIPTOR descriptor = NULL;
  error = magnitude_private_descriptor(TRUE, &descriptor);
  if (error) { CloseHandle(parentHandle); return error; }
  SECURITY_ATTRIBUTES attributes = {sizeof(attributes), descriptor, FALSE};
  if (!CreateDirectoryW(container, &attributes) && GetLastError() != ERROR_ALREADY_EXISTS) {
    error = GetLastError();
    set_detail_path(L"create stage directory failed", container);
  }
  if (!error) {
    for (size_t attempt = 0;; ++attempt) {
      stageDirectory = CreateFileW(container, READ_CONTROL | WRITE_DAC | FILE_READ_ATTRIBUTES | FILE_LIST_DIRECTORY | FILE_ADD_SUBDIRECTORY,
        FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING,
        FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
      error = stageDirectory == INVALID_HANDLE_VALUE ? GetLastError() : ERROR_SUCCESS;
      if (!error || !is_sharing_or_lock_error(error) || attempt >= transient_lock_retry_count) break;
      Sleep(transient_lock_delays_ms[attempt]);
    }
    if (error) set_detail_path(L"open stage directory failed", container);
    else {
      WCHAR detail[512];
      error = magnitude_upgrade_private_directory_detail(stageDirectory, detail, 512);
      if (error) set_detail_path(detail[0] ? detail : L"stage ACL validation failed", container);
    }
  }
  BOOL needsMarker = FALSE;
  if (!error) error = check_stage_marker(stageDirectory, container, &needsMarker);
  if (!error && needsMarker) {
    WCHAR markerPath[32768];
    if (swprintf(markerPath, 32768, L"%ls\\%ls", container, STAGE_MARKER) < 0) error = ERROR_BAD_PATHNAME;
    else {
      HANDLE marker = CreateFileW(markerPath, GENERIC_WRITE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
      if (marker == INVALID_HANDLE_VALUE) error = GetLastError();
      else CloseHandle(marker);
    }
  }
  if (!error) error = require_absent_child(stageDirectory, L"previous");
  if (!error) error = clear_scratch(stageDirectory, 0);
  if (!error && !CreateDirectoryW(payload, &attributes)) error = GetLastError();
  LocalFree(descriptor);
  CloseHandle(parentHandle);
  if (error) {
    if (stageDirectory != INVALID_HANDLE_VALUE) CloseHandle(stageDirectory);
    stageDirectory = INVALID_HANDLE_VALUE;
  } else {
    wcscpy(activeStagePath, container);
    wcscpy(output, payload);
  }
  return error;
}

/* The inventory is removed last. A retry may find only empty owned directories. */
static DWORD retire_previous_directory(HANDLE directory) {
  installation_inventory inventory = {0};
  DWORD error = read_inventory(directory, &inventory);
  if (!error) error = retire_inventory(directory, inventory.version);
  else if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) {
    inventory_entry resources = {L"resources", TRUE, FALSE};
    error = retire_entry(directory, &resources);
    if (!error) {
      FILE_DISPOSITION_INFO remove = {TRUE};
      if (!SetFileInformationByHandle(directory, FileDispositionInfo, &remove, sizeof(remove))) error = GetLastError();
    }
  }
  release_inventory(&inventory);
  return error;
}

/* Removal is authorized by the exact installed uninstaller. Retire the previous
   tree before discarding the current payload or its recovery registration. */
__declspec(dllexport) DWORD WINAPI RetirePreviousForRemoval(LPCWSTR path) {
  if (!leaseHeld || removalExecutable == INVALID_HANDLE_VALUE || removalDirectory == INVALID_HANDLE_VALUE)
    return ERROR_INVALID_HANDLE;
  WCHAR parent[32768], container[32768], payload[32768];
  DWORD error = stage_paths(path, parent, container, payload);
  if (error) return error;
  HANDLE stage = INVALID_HANDLE_VALUE, previous = INVALID_HANDLE_VALUE;
  error = open_installation_directory(container, DELETE, &stage);
  if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) return ERROR_SUCCESS;
  if (error) return error;
  error = check_stage_marker(stage, container, NULL);
  if (!error) error = open_without_reparse(stage, L"previous", READ_CONTROL | DELETE | FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES,
    FILE_SHARE_READ | FILE_SHARE_WRITE, FILE_DIRECTORY_FILE, &previous);
  if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) error = ERROR_SUCCESS;
  else {
    if (!error) error = magnitude_validate_private_directory(previous);
    if (!error) error = retire_previous_directory(previous);
  }
  if (previous != INVALID_HANDLE_VALUE) CloseHandle(previous);
  /* Only extraction scratch remains after owned previous-file retirement. */
  if (!error) error = require_absent_child(stage, L"previous");
  if (!error) error = clear_scratch(stage, 0);
  if (!error) {
    FILE_DISPOSITION_INFO remove = {TRUE};
    HANDLE marker = INVALID_HANDLE_VALUE;
    if (!open_without_reparse(stage, STAGE_MARKER, DELETE, FILE_SHARE_READ,
        FILE_NON_DIRECTORY_FILE, &marker)) {
      SetFileInformationByHandle(marker, FileDispositionInfo, &remove, sizeof(remove));
      CloseHandle(marker);
    }
    SetFileInformationByHandle(stage, FileDispositionInfo, &remove, sizeof(remove));
  }
  CloseHandle(stage);
  return error;
}

/* DisplayVersion is the commit point. A retained previous tree is either retired
   after that commit or restored before it; it is never extraction scratch. */
__declspec(dllexport) DWORD WINAPI RecoverReplacement(LPCWSTR path, LPCWSTR registeredVersion) {
  clear_detail();
  if (!leaseHeld || stageDirectory != INVALID_HANDLE_VALUE || installationParent != INVALID_HANDLE_VALUE ||
      !path || !registeredVersion) return ERROR_INVALID_PARAMETER;
  WCHAR parent[32768], container[32768], payload[32768];
  DWORD error = stage_paths(path, parent, container, payload);
  if (error) return error;
  error = open_installation_directory(container, WRITE_DAC, &stageDirectory);
  if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) return ERROR_SUCCESS;
  if (error) return error;
  error = check_stage_marker(stageDirectory, container, NULL);
  if (error) { CloseHandle(stageDirectory); stageDirectory = INVALID_HANDLE_VALUE; return error; }
  error = open_without_reparse(stageDirectory, L"previous", READ_CONTROL | WRITE_DAC | DELETE | FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES,
    FILE_SHARE_READ | FILE_SHARE_WRITE, FILE_DIRECTORY_FILE, &previousDirectory);
  if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) {
    CloseHandle(stageDirectory); stageDirectory = INVALID_HANDLE_VALUE; return ERROR_SUCCESS;
  }
  if (!error && !registeredVersion[0]) error = ERROR_INVALID_DATA;
  if (!error) {
    WCHAR detail[512];
    error = magnitude_upgrade_private_directory_detail(stageDirectory, detail, 512);
    if (error) set_detail_path(detail[0] ? detail : L"stage ACL validation failed", container);
  }
  if (!error) {
    WCHAR detail[512];
    error = magnitude_upgrade_private_directory_detail(previousDirectory, detail, 512);
    if (error) set_detail(detail[0] ? detail : L"previous installation ACL validation failed");
  }
  installation_inventory previous = {0}, current = {0};
  DWORD previousRead = error ? error : read_inventory(previousDirectory, &previous);
  BOOL currentMissing = FALSE;
  if (!error) {
    error = open_installation_directory(path, DELETE | WRITE_DAC, &replacementDirectory);
    if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) { currentMissing = TRUE; error = ERROR_SUCCESS; }
    else if (!error) {
      WCHAR detail[512];
      error = magnitude_upgrade_private_directory_detail(replacementDirectory, detail, 512);
      if (error) set_detail_path(detail[0] ? detail : L"installation directory ACL validation failed", path);
    }
  }
  if (!error && !currentMissing) error = read_inventory(replacementDirectory, &current);
  if (!error && !currentMissing) error = inspect_inventory(replacementDirectory, &current, FALSE);
  if (!error && !currentMissing && !wcscmp(current.version, registeredVersion)) {
    error = retire_previous_directory(previousDirectory);
  } else if (!error) {
    error = previousRead;
    if (!error && wcscmp(previous.version, registeredVersion)) error = ERROR_INVALID_DATA;
    if (!error) error = inspect_inventory(previousDirectory, &previous, FALSE);
    if (!error) error = retain_installation_parent(path);
    if (!error && !currentMissing) error = require_absent_child(stageDirectory, L"payload");
    if (!error && !currentMissing) error = rename_directory(replacementDirectory, stageDirectory, L"payload");
    if (!error) error = rename_directory(previousDirectory, installationParent, installationLeaf);
  }
  release_inventory(&previous); release_inventory(&current); close_replacement();
  CloseHandle(stageDirectory); stageDirectory = INVALID_HANDLE_VALUE;
  return error;
}

__declspec(dllexport) DWORD WINAPI RequireAbsentPath(LPCWSTR path) {
  if (GetFileAttributesW(path) != INVALID_FILE_ATTRIBUTES) return ERROR_ALREADY_EXISTS;
  DWORD error = GetLastError();
  return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND ? ERROR_SUCCESS : error;
}

/* An empty directory can remain after successful final record removal. Delete
   only that exact empty directory; the kernel refuses any nonempty directory. */
__declspec(dllexport) DWORD WINAPI PrepareInstallationDirectory(LPCWSTR path) {
  clear_detail();
  if (!leaseHeld || !path || !path[0]) return ERROR_INVALID_PARAMETER;
  HANDLE directory = INVALID_HANDLE_VALUE;
  DWORD opened = open_absolute_without_reparse(path, wcslen(path), FILE_READ_ATTRIBUTES | DELETE,
    FILE_SHARE_READ | FILE_SHARE_WRITE, FILE_DIRECTORY_FILE, &directory);
  if (opened) {
    DWORD error = opened;
    if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) return ERROR_SUCCESS;
    set_detail_path(L"open installation directory failed", path);
    return error;
  }
  BY_HANDLE_FILE_INFORMATION info;
  DWORD error = ERROR_SUCCESS;
  if (!GetFileInformationByHandle(directory, &info)) error = GetLastError();
  else if (!(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
      (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) error = ERROR_ACCESS_DENIED;
  else {
    FILE_DISPOSITION_INFO remove = {TRUE};
    if (!SetFileInformationByHandle(directory, FileDispositionInfo, &remove, sizeof(remove)))
      error = GetLastError();
  }
  CloseHandle(directory);
  if (error) set_detail_path(error == ERROR_DIR_NOT_EMPTY ? L"installation directory is not empty" : L"prepare installation directory failed", path);
  return error;
}

static BOOL is_dangling_magnitude_shortcut(LPCWSTR shortcutPath, LPCWSTR expectedInstallDir) {
  if (!shortcutPath || !shortcutPath[0]) return FALSE;
  DWORD attrs = GetFileAttributesW(shortcutPath);
  if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) return FALSE;
  HRESULT hr = CoInitializeEx(NULL, COINIT_APARTMENTTHREADED);
  BOOL comInitialized = SUCCEEDED(hr);
  if (FAILED(hr) && hr != RPC_E_CHANGED_MODE) return FALSE;
  BOOL dangling = FALSE;
  IShellLinkW *link = NULL;
  if (SUCCEEDED(CoCreateInstance(&CLSID_ShellLink, NULL, CLSCTX_INPROC_SERVER, &IID_IShellLinkW, (void **)&link)) && link) {
    IPersistFile *persist = NULL;
    if (SUCCEEDED(link->lpVtbl->QueryInterface(link, &IID_IPersistFile, (void **)&persist)) && persist) {
      if (SUCCEEDED(persist->lpVtbl->Load(persist, shortcutPath, STGM_READ))) {
        WCHAR *target = calloc(32768, sizeof(WCHAR));
        if (target) {
          if (SUCCEEDED(link->lpVtbl->GetPath(link, target, 32768, NULL, SLGP_RAWPATH)) && target[0]) {
            LPCWSTR leaf = wcsrchr(target, L'\\');
            if (leaf && same_name(leaf + 1, L"Magnitude.exe")) {
              BOOL matchesExpected = expectedInstallDir && expectedInstallDir[0] &&
                path_is_inside_directory(target, expectedInstallDir);
              DWORD targetAttrs = GetFileAttributesW(target);
              BOOL targetMissing = targetAttrs == INVALID_FILE_ATTRIBUTES && missing_path(GetLastError());
              if (targetMissing || matchesExpected) dangling = TRUE;
            }
          }
          free(target);
        }
      }
      persist->lpVtbl->Release(persist);
    }
    link->lpVtbl->Release(link);
  }
  if (comInitialized) CoUninitialize();
  return dangling;
}

/* Returns ERROR_SUCCESS with *missingOrEmpty=TRUE only when path does not exist or is a
   verified non-reparse empty directory. Non-empty, non-directory, or inaccessible paths
   keep *missingOrEmpty=FALSE so existing files are never discarded. */
static DWORD check_installation_directory_state(LPCWSTR path, BOOL *missingOrEmpty) {
  *missingOrEmpty = FALSE;
  if (!path || !path[0]) return ERROR_BAD_PATHNAME;
  HANDLE directory = INVALID_HANDLE_VALUE;
  DWORD error = open_absolute_without_reparse(path, wcslen(path), FILE_READ_ATTRIBUTES | FILE_LIST_DIRECTORY,
    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_DIRECTORY_FILE, &directory);
  if (missing_path(error)) { *missingOrEmpty = TRUE; return ERROR_SUCCESS; }
  if (error) return error;
  BY_HANDLE_FILE_INFORMATION info;
  if (!GetFileInformationByHandle(directory, &info)) {
    error = GetLastError();
  } else if (!(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
      (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
    error = ERROR_ACCESS_DENIED;
  } else {
    BYTE *buffer = HeapAlloc(GetProcessHeap(), 0, 65536);
    if (!buffer) {
      error = ERROR_NOT_ENOUGH_MEMORY;
    } else {
      WCHAR name[256];
      BOOL populated = FALSE;
      error = first_stage_entry(directory, buffer, FALSE, name, &populated);
      HeapFree(GetProcessHeap(), 0, buffer);
      if (!error && !populated) *missingOrEmpty = TRUE;
    }
  }
  CloseHandle(directory);
  return error;
}

static BOOL has_stage_previous(LPCWSTR path) {
  WCHAR *parent = calloc(32768, sizeof(WCHAR));
  WCHAR *container = calloc(32768, sizeof(WCHAR));
  WCHAR *payload = calloc(32768, sizeof(WCHAR));
  BOOL present = FALSE;
  if (parent && container && payload && stage_paths(path, parent, container, payload) == ERROR_SUCCESS) {
    HANDLE stage = INVALID_HANDLE_VALUE;
    DWORD error = open_absolute_without_reparse(container, wcslen(container), FILE_READ_ATTRIBUTES | FILE_TRAVERSE,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_DIRECTORY_FILE, &stage);
    if (!error) {
      HANDLE previous = INVALID_HANDLE_VALUE;
      DWORD prevError = open_without_reparse(stage, L"previous", FILE_READ_ATTRIBUTES,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_DIRECTORY_FILE, &previous);
      if (!prevError) {
        present = TRUE;
        CloseHandle(previous);
      } else if (!missing_path(prevError)) {
        /* Conservatively assume recovery may be needed if previous cannot be ruled absent. */
        present = TRUE;
      }
      CloseHandle(stage);
    } else if (!missing_path(error)) {
      present = TRUE;
    }
  }
  free(parent); free(container); free(payload);
  return present;
}

static DWORD open_registration_key_any_view(LPCWSTR registration, REGSAM access, HKEY *output) {
  *output = NULL;
  REGSAM views[] = {KEY_WOW64_32KEY, KEY_WOW64_64KEY};
  for (int index = 0; index < 2; ++index) {
    LONG result = RegOpenKeyExW(HKEY_CURRENT_USER, registration, 0, access | views[index], output);
    if (result == ERROR_SUCCESS) return ERROR_SUCCESS;
    if (result != ERROR_FILE_NOT_FOUND) return (DWORD)result;
  }
  return ERROR_FILE_NOT_FOUND;
}

static DWORD delete_registration_all_views(LPCWSTR registration) {
  REGSAM views[] = {KEY_WOW64_32KEY, KEY_WOW64_64KEY};
  for (int index = 0; index < 2; ++index) {
    HKEY key = NULL;
    LONG opened = RegOpenKeyExW(HKEY_CURRENT_USER, registration, 0, DELETE | KEY_ENUMERATE_SUB_KEYS | KEY_QUERY_VALUE | views[index], &key);
    if (opened == ERROR_FILE_NOT_FOUND) continue;
    if (opened != ERROR_SUCCESS) return (DWORD)opened;
    RegDeleteTreeW(key, NULL);
    RegCloseKey(key);
    LONG deleted = RegDeleteKeyExW(HKEY_CURRENT_USER, registration, views[index], 0);
    if (deleted != ERROR_SUCCESS && deleted != ERROR_FILE_NOT_FOUND) return (DWORD)deleted;
  }
  return ERROR_SUCCESS;
}

/* Resolves InstallLocation only while the registered installation is live (non-empty) or
   has an interrupted stage\previous awaiting recovery. Stale registrations return ERROR_FILE_NOT_FOUND. */
__declspec(dllexport) DWORD WINAPI ResolveRegisteredInstallLocation(LPCWSTR registration, LPWSTR output, DWORD capacity) {
  clear_detail();
  if (!registration || !registration[0] || !output || !capacity || capacity > 32768) return ERROR_INVALID_PARAMETER;
  output[0] = 0;
  HKEY key = NULL;
  DWORD error = open_registration_key_any_view(registration, KEY_QUERY_VALUE, &key);
  if (error) return error;
  WCHAR *location = calloc(32768, sizeof(WCHAR));
  if (!location) { RegCloseKey(key); return ERROR_NOT_ENOUGH_MEMORY; }
  error = read_registration_string(key, L"InstallLocation", location, 32768);
  RegCloseKey(key);
  if (error || !location[0] || wcslen(location) >= capacity) {
    free(location);
    return ERROR_FILE_NOT_FOUND;
  }
  BOOL missingOrEmpty = FALSE;
  DWORD stateError = check_installation_directory_state(location, &missingOrEmpty);
  if (!stateError && missingOrEmpty && !has_stage_previous(location)) {
    set_detail_path(L"stale registration for missing directory", location);
    free(location);
    return ERROR_FILE_NOT_FOUND;
  }
  wcscpy(output, location);
  free(location);
  return ERROR_SUCCESS;
}

/* Retires a stale uninstall registration (and dangling Start Menu shortcut / startup entry)
   when its registered InstallLocation is missing or empty and has no stage\previous for recovery.
   Returns ERROR_SUCCESS when retired, ERROR_FILE_NOT_FOUND when no registration exists, or
   ERROR_ALREADY_EXISTS when a live or recoverable installation owns the registration. */
__declspec(dllexport) DWORD WINAPI RetireStaleRegistration(LPCWSTR registration, LPCWSTR shortcut) {
  clear_detail();
  if (!leaseHeld || !registration || !registration[0]) return ERROR_INVALID_PARAMETER;
  HKEY key = NULL;
  DWORD error = open_registration_key_any_view(registration, KEY_QUERY_VALUE, &key);
  if (error) return error;
  WCHAR *location = calloc(32768, sizeof(WCHAR));
  if (!location) { RegCloseKey(key); return ERROR_NOT_ENOUGH_MEMORY; }
  DWORD locError = read_registration_string(key, L"InstallLocation", location, 32768);
  RegCloseKey(key);
  BOOL stale = FALSE;
  if (locError == ERROR_FILE_NOT_FOUND || locError == ERROR_INVALID_DATA || !location[0]) {
    stale = TRUE;
  } else if (!locError) {
    BOOL missingOrEmpty = FALSE;
    DWORD stateError = check_installation_directory_state(location, &missingOrEmpty);
    if (!stateError && missingOrEmpty && !has_stage_previous(location)) stale = TRUE;
  }
  if (!stale) {
    if (location[0]) set_detail_path(L"existing installation at", location);
    free(location);
    return ERROR_ALREADY_EXISTS;
  }
  set_detail_path(L"retired stale registration", location[0] ? location : registration);
  error = delete_registration_all_views(registration);
  if (!error && shortcut && shortcut[0] && is_dangling_magnitude_shortcut(shortcut, location[0] ? location : NULL)) {
    DeleteFileW(shortcut);
  }
  if (!error && location[0]) {
    WCHAR *exe = calloc(32768, sizeof(WCHAR));
    if (exe) {
      if (swprintf(exe, 32768, L"%ls\\Magnitude.exe", location) > 0) RemoveOwnedStartup(exe);
      free(exe);
    }
  }
  free(location);
  return error;
}

__declspec(dllexport) DWORD WINAPI RequireUnusedRegistration(LPCWSTR shortcut, LPCWSTR registration) {
  clear_detail();
  if (!leaseHeld || !shortcut || !registration || !registration[0]) return ERROR_INVALID_PARAMETER;
  DWORD error = RequireAbsentPath(shortcut);
  if (error == ERROR_ALREADY_EXISTS) {
    if (is_dangling_magnitude_shortcut(shortcut, NULL)) {
      if (!DeleteFileW(shortcut)) {
        DWORD delError = GetLastError();
        set_detail_path(L"remove dangling shortcut failed", shortcut);
        return delError;
      }
      error = ERROR_SUCCESS;
    } else {
      set_detail_path(L"existing shortcut blocks installation", shortcut);
      return ERROR_ALREADY_EXISTS;
    }
  }
  if (error) { set_detail_path(L"check shortcut failed", shortcut); return error; }
  REGSAM views[] = {KEY_WOW64_32KEY, KEY_WOW64_64KEY};
  for (int index = 0; index < 2; ++index) {
    HKEY key;
    LONG result = RegOpenKeyExW(HKEY_CURRENT_USER,
      registration,
      0, KEY_QUERY_VALUE | views[index], &key);
    if (result == ERROR_SUCCESS) {
      RegCloseKey(key);
      set_detail_path(L"existing uninstall registration", registration);
      return ERROR_ALREADY_EXISTS;
    }
    if (result != ERROR_FILE_NOT_FOUND) return result;
  }
  return ERROR_SUCCESS;
}

static DWORD read_registration_string(HKEY key, LPCWSTR name, LPWSTR output, DWORD capacity) {
  DWORD bytes = capacity * sizeof(WCHAR), type = 0;
  DWORD error = (DWORD)RegQueryValueExW(key, name, NULL, &type, (BYTE *)output, &bytes);
  if (error) return error;
  if (type != REG_SZ || bytes < sizeof(WCHAR) || bytes % sizeof(WCHAR) || bytes > capacity * sizeof(WCHAR) ||
      output[bytes / sizeof(WCHAR) - 1] || wcslen(output) + 1 != bytes / sizeof(WCHAR)) return ERROR_INVALID_DATA;
  return ERROR_SUCCESS;
}
#include "windows-cli-path.h"

__declspec(dllexport) DWORD WINAPI ReadInstallationVersion(LPCWSTR path, LPCWSTR registration, LPWSTR output, DWORD capacity) {
  clear_detail();
  if (!leaseHeld || !path || !registration || !output || !capacity || capacity > 32768) return ERROR_INVALID_PARAMETER;
  output[0] = 0;
  HKEY key;
  DWORD error = (DWORD)RegOpenKeyExW(HKEY_CURRENT_USER, registration, 0, KEY_QUERY_VALUE | KEY_WOW64_32KEY, &key);
  if (error) return error;
  WCHAR *value = calloc(32768, sizeof(WCHAR)), *expected = calloc(32768, sizeof(WCHAR));
  if (!value || !expected) error = ERROR_NOT_ENOUGH_MEMORY;
  if (!error) error = read_registration_string(key, L"InstallLocation", value, 32768);
  if (!error && !same_name(value, path)) {
    set_detail_path(L"registered installation path differs", value);
    error = ERROR_INVALID_DATA;
  }
  if (!error && swprintf(expected, 32768, L"\"%ls\\Uninstall Magnitude.exe\"", path) < 0) error = ERROR_BAD_PATHNAME;
  if (!error) error = read_registration_string(key, L"UninstallString", value, 32768);
  if (!error && !same_name(value, expected)) error = ERROR_INVALID_DATA;
  if (!error) error = read_registration_string(key, L"DisplayVersion", value, 32768);
  if (!error && (!value[0] || wcslen(value) >= capacity || wcslen(value) > 255)) error = ERROR_INVALID_DATA;
  if (!error) wcscpy(output, value);
  free(value); free(expected); RegCloseKey(key);
  /* Only an absent registration admits a fresh install; missing fields do not. */
  return error == ERROR_FILE_NOT_FOUND ? ERROR_INVALID_DATA : error;
}
__declspec(dllexport) DWORD WINAPI FlushInstallationRegistration(LPCWSTR registration) {
  if (!leaseHeld || !registration) return ERROR_INVALID_PARAMETER;
  HKEY key;
  DWORD error = (DWORD)RegOpenKeyExW(HKEY_CURRENT_USER, registration, 0, KEY_QUERY_VALUE | KEY_WOW64_32KEY, &key);
  if (error) return error;
  error = (DWORD)RegFlushKey(key); RegCloseKey(key); return error;
}

/* A retry may follow failure before an uninstall key was created. */
__declspec(dllexport) DWORD WINAPI RemoveRegistration(LPCWSTR keyPath) {
  if (!keyPath || !keyPath[0]) return ERROR_INVALID_PARAMETER;
  LONG error = RegDeleteTreeW(HKEY_CURRENT_USER, keyPath);
  return error == ERROR_FILE_NOT_FOUND ? ERROR_SUCCESS : error;
}

/* Remove only this installation's exact Electron registration. A missing or
   externally replaced command does not establish ownership of approval data. */
__declspec(dllexport) DWORD WINAPI RemoveOwnedStartup(LPCWSTR executable) {
  WCHAR expected[32768], value[32768];
  if (!executable || swprintf(expected, 32768, L"\"%ls\" --background", executable) < 0)
    return ERROR_BAD_PATHNAME;
  HKEY run;
  LONG error = RegOpenKeyExW(HKEY_CURRENT_USER, RUN_KEY, 0, KEY_QUERY_VALUE | KEY_SET_VALUE, &run);
  if (error == ERROR_FILE_NOT_FOUND) return ERROR_SUCCESS;
  if (error) return error;
  DWORD bytes = sizeof(value), type = 0;
  error = RegQueryValueExW(run, STARTUP_NAME, NULL, &type, (BYTE*)value, &bytes);
  if (error == ERROR_FILE_NOT_FOUND || error == ERROR_MORE_DATA) { RegCloseKey(run); return ERROR_SUCCESS; }
  if (error) { RegCloseKey(run); return error; }
  if (type != REG_SZ || bytes < sizeof(WCHAR) || bytes % sizeof(WCHAR) ||
      bytes > sizeof(value) || value[bytes / sizeof(WCHAR) - 1] != 0 ||
      bytes != (wcslen(expected) + 1) * sizeof(WCHAR) || wcscmp(value, expected)) {
    RegCloseKey(run); return ERROR_SUCCESS;
  }
  error = RegDeleteValueW(run, STARTUP_NAME);
  RegCloseKey(run);
  if (error) return error;
  HKEY approval;
  error = RegOpenKeyExW(HKEY_CURRENT_USER, APPROVAL_KEY, 0, KEY_SET_VALUE, &approval);
  if (error == ERROR_FILE_NOT_FOUND) return ERROR_SUCCESS;
  if (error) return error;
  error = RegDeleteValueW(approval, STARTUP_NAME);
  RegCloseKey(approval);
  return error == ERROR_FILE_NOT_FOUND ? ERROR_SUCCESS : error;
}

/* Asks the folder's owner to step aside. A CLI-only `serve` yields as it does to the desktop app and keeps
   waiting for its turn; a running desktop app ignores the request and keeps the lock. */
static void request_owner_yield(LPCWSTR endpoint) {
  HANDLE pipe = CreateFileW(endpoint, GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING, 0, NULL);
  if (pipe == INVALID_HANDLE_VALUE && GetLastError() == ERROR_PIPE_BUSY && WaitNamedPipeW(endpoint, 2000))
    pipe = CreateFileW(endpoint, GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING, 0, NULL);
  if (pipe == INVALID_HANDLE_VALUE) return;
  static const char request[] = "{\"version\":1,\"intent\":\"Yield\"}\n";
  char reply[4096];
  DWORD written = 0, read = 0;
  if (WriteFile(pipe, request, (DWORD)(sizeof(request) - 1), &written, NULL)) ReadFile(pipe, reply, (DWORD)sizeof(reply), &read, NULL);
  CloseHandle(pipe);
}

static DWORD resolve_magnitude_directories(WCHAR root[32768], WCHAR state[32768], BOOL *createRoot) {
  *createRoot = FALSE;
  root[0] = 0; state[0] = 0;
  DWORD length = GetEnvironmentVariableW(L"MAGNITUDE_DESKTOP_STATE_DIR", state, 32768);
  if (length >= 32768) return ERROR_BAD_PATHNAME;
  if (length) {
    wcscpy(root, state);
    while (length > 3 && (root[length - 1] == L'\\' || root[length - 1] == L'/')) root[--length] = 0;
    if (length > 6 && (root[length - 6] == L'\\' || root[length - 6] == L'/') && same_name(root + length - 5, L"state")) {
      root[length - 6] = 0;
    }
    return ERROR_SUCCESS;
  }
  length = GetEnvironmentVariableW(L"MAGNITUDE_DEV_DATA_DIR", root, 32768);
  if (length >= 32768) return ERROR_BAD_PATHNAME;
  if (!length) {
    WCHAR profile[32768];
    length = GetEnvironmentVariableW(L"USERPROFILE", profile, 32768);
    if (length >= 32768) return ERROR_BAD_PATHNAME;
    if (!length) {
      PWSTR known = NULL;
      if (FAILED(SHGetKnownFolderPath(&FOLDERID_Profile, 0, NULL, &known)) || !known) return ERROR_PATH_NOT_FOUND;
      int copied = swprintf(profile, 32768, L"%ls", known);
      CoTaskMemFree(known);
      if (copied < 0) return ERROR_BAD_PATHNAME;
    }
    if (swprintf(root, 32768, L"%ls\\.magnitude", profile) < 0) return ERROR_BAD_PATHNAME;
  }
  if (swprintf(state, 32768, L"%ls\\state", root) < 0) return ERROR_BAD_PATHNAME;
  *createRoot = TRUE;
  return ERROR_SUCCESS;
}

static void sanitize_log_field(LPCWSTR input, WCHAR *output, size_t capacity) {
  if (!output || !capacity) return;
  size_t out = 0;
  if (input) {
    for (size_t i = 0; input[i] && out + 1 < capacity; ++i) {
      WCHAR ch = input[i];
      if (ch == L'\r' || ch == L'\n' || ch == L'\t') ch = L' ';
      else if (ch == L'"') ch = L'\'';
      output[out++] = ch;
    }
  }
  output[out] = 0;
}

/* Best-effort diagnostic log written beside desktop.log/service.log in <dataDir>\logs\update.log.
   Rejects reparse points and bounds log size; never fails the installer. */
__declspec(dllexport) DWORD WINAPI LogInstallEvent(LPCWSTR instdir, LPCWSTR version, LPCWSTR step, DWORD code) {
  WCHAR *root = calloc(32768, sizeof(WCHAR));
  WCHAR *state = calloc(32768, sizeof(WCHAR));
  WCHAR *logsPath = calloc(32768, sizeof(WCHAR));
  WCHAR *line = calloc(4096, sizeof(WCHAR));
  if (!root || !state || !logsPath || !line) {
    free(root); free(state); free(logsPath); free(line);
    return ERROR_NOT_ENOUGH_MEMORY;
  }
  BOOL createRoot = FALSE;
  DWORD error = resolve_magnitude_directories(root, state, &createRoot);
  if (!error) {
    for (WCHAR *p = root; *p; ++p) if (*p == L'/') *p = L'\\';
    LPCWSTR drive = !wcsncmp(root, L"\\\\?\\", 4) ? root + 4 : root;
    if (!((drive[0] >= L'A' && drive[0] <= L'Z') || (drive[0] >= L'a' && drive[0] <= L'z')) ||
        drive[1] != L':' || drive[2] != L'\\') error = ERROR_BAD_PATHNAME;
    else {
      WCHAR volume[] = {drive[0], L':', L'\\', 0};
      UINT type = GetDriveTypeW(volume);
      if (type != DRIVE_FIXED && type != DRIVE_REMOVABLE && type != DRIVE_RAMDISK) error = ERROR_NOT_SUPPORTED;
      else if (swprintf(logsPath, 32768, L"%ls\\logs", drive) < 0) error = ERROR_BAD_PATHNAME;
    }
  }
  HANDLE logsDir = INVALID_HANDLE_VALUE;
  if (!error) error = ensure_parent_directory(logsPath, &logsDir);
  HANDLE logFile = INVALID_HANDLE_VALUE;
  if (!error) {
    error = resolve_file_object(logsDir, L"update.log", FILE_APPEND_DATA | FILE_READ_ATTRIBUTES,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_NON_DIRECTORY_FILE,
      OBJ_DONT_REPARSE, FILE_OPEN_IF, &logFile);
  }
  if (!error) {
    BY_HANDLE_FILE_INFORMATION info;
    LARGE_INTEGER fileSize = {0};
    if (!GetFileInformationByHandle(logFile, &info) || !GetFileSizeEx(logFile, &fileSize)) {
      error = GetLastError();
    } else if (info.nNumberOfLinks != 1 || (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) {
      error = ERROR_ACCESS_DENIED;
    } else if (fileSize.QuadPart > 2LL * 1024LL * 1024LL) {
      CloseHandle(logFile); logFile = INVALID_HANDLE_VALUE;
      error = resolve_file_object(logsDir, L"update.log", FILE_APPEND_DATA | FILE_WRITE_DATA | FILE_READ_ATTRIBUTES,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_NON_DIRECTORY_FILE,
        OBJ_DONT_REPARSE, FILE_OVERWRITE_IF, &logFile);
    }
  }
  if (!error && logFile != INVALID_HANDLE_VALUE) {
    SYSTEMTIME st;
    GetSystemTime(&st);
    WCHAR cleanDir[512], cleanVer[128], cleanStep[128], cleanDetail[512];
    sanitize_log_field(instdir, cleanDir, 512);
    sanitize_log_field(version, cleanVer, 128);
    sanitize_log_field(step, cleanStep, 128);
    sanitize_log_field(lastDetail, cleanDetail, 512);
    int writtenChars = _snwprintf(line, 4095,
      L"%04u-%02u-%02uT%02u:%02u:%02u.%03uZ [installer] version=%ls instdir=\"%ls\" step=%ls code=%lu%ls%ls%ls\r\n",
      st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond, st.wMilliseconds,
      cleanVer[0] ? cleanVer : L"unknown",
      cleanDir,
      cleanStep[0] ? cleanStep : L"unknown",
      (unsigned long)code,
      cleanDetail[0] ? L" detail=\"" : L"",
      cleanDetail[0] ? cleanDetail : L"",
      cleanDetail[0] ? L"\"" : L"");
    if (writtenChars > 0) {
      line[4095] = 0;
      int utf8Len = WideCharToMultiByte(CP_UTF8, 0, line, -1, NULL, 0, NULL, NULL);
      if (utf8Len > 1) {
        char *utf8 = malloc((size_t)utf8Len);
        if (utf8) {
          int encoded = WideCharToMultiByte(CP_UTF8, 0, line, -1, utf8, utf8Len, NULL, NULL);
          if (encoded > 1) {
            DWORD written = 0;
            WriteFile(logFile, utf8, (DWORD)(encoded - 1), &written, NULL);
          }
          free(utf8);
        }
      }
    }
  }
  if (logFile != INVALID_HANDLE_VALUE) CloseHandle(logFile);
  if (logsDir != INVALID_HANDLE_VALUE) CloseHandle(logsDir);
  free(root); free(state); free(logsPath); free(line);
  return error;
}

/* Process-scoped installation lease; never starts or adopts a service. */
__declspec(dllexport) DWORD WINAPI HoldOwnership(void) {
  clear_detail();
  WCHAR root[32768], state[32768], path[32768];
  BOOL createRoot = FALSE;
  DWORD error = resolve_magnitude_directories(root, state, &createRoot);
  if (error) { set_detail(L"resolve state directory failed"); return error; }
  LPCWSTR drive = !wcsncmp(state, L"\\\\?\\", 4) ? state + 4 : state;
  if (!((drive[0] >= L'A' && drive[0] <= L'Z') || (drive[0] >= L'a' && drive[0] <= L'z')) ||
      drive[1] != L':' || (drive[2] != L'\\' && drive[2] != L'/') ||
      swprintf(path, 32768, L"%ls\\application.lock", state) < 0) {
    set_detail(L"invalid state directory path");
    return ERROR_BAD_PATHNAME;
  }
  WCHAR volume[] = {drive[0], L':', L'\\', 0};
  UINT type = GetDriveTypeW(volume);
  if (type != DRIVE_FIXED && type != DRIVE_REMOVABLE && type != DRIVE_RAMDISK) {
    set_detail(L"unsupported drive type for state directory");
    return ERROR_NOT_SUPPORTED;
  }
  if (createRoot && !CreateDirectoryW(root, NULL) && GetLastError() != ERROR_ALREADY_EXISTS) {
    error = GetLastError();
    set_detail_path(L"create data root failed", root);
    return error;
  }
  HANDLE file, directory;
  WCHAR detail[512];
  error = magnitude_open_private_lock_detail(path, &file, &directory, detail, 512);
  if (error) {
    if (detail[0]) set_detail(detail);
    else set_detail_path(L"open application lock failed", path);
    return error;
  }
  WCHAR endpoint[128];
  error = magnitude_directory_endpoint(directory, endpoint);
  if (error) { set_detail(L"resolve application endpoint failed"); CloseHandle(file); CloseHandle(directory); return error; }
  OVERLAPPED offset = {0};
  if (!LockFileEx(file, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &offset)) {
    error = GetLastError();
    if (error == ERROR_LOCK_VIOLATION) {
      request_owner_yield(endpoint);
      for (int attempt = 0; attempt < 300 && error == ERROR_LOCK_VIOLATION; ++attempt) {
        Sleep(100);
        error = LockFileEx(file, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &offset) ? ERROR_SUCCESS : GetLastError();
      }
    }
    if (error) {
      set_detail(error == ERROR_LOCK_VIOLATION ? L"application lock held by running Magnitude" : L"lock application.lock failed");
      CloseHandle(file); CloseHandle(directory); return error;
    }
  }
  leaseHeld = TRUE;
  /* Non-inheritable kernel handles deliberately live until installer process exit.
     DLL unload must not release the lease between NSIS instructions. */
  return ERROR_SUCCESS;
}

#ifndef IMAGE_FILE_MACHINE_ARM64
#define IMAGE_FILE_MACHINE_ARM64 0xAA64
#endif
#ifndef PROCESSOR_ARCHITECTURE_ARM64
#define PROCESSOR_ARCHITECTURE_ARM64 12
#endif

static DWORD resolve_native_machine(USHORT *output) {
  typedef BOOL (WINAPI *IsWow64Process2Fn)(HANDLE, USHORT *, USHORT *);
  HMODULE kernel32 = GetModuleHandleW(L"kernel32.dll");
  FARPROC symbol = kernel32 ? GetProcAddress(kernel32, "IsWow64Process2") : NULL;
  IsWow64Process2Fn isWow64Process2 = NULL;
  if (symbol && sizeof(symbol) == sizeof(isWow64Process2)) {
    memcpy(&isWow64Process2, &symbol, sizeof(isWow64Process2));
    USHORT processMachine = 0, nativeMachine = 0;
    if (!isWow64Process2(GetCurrentProcess(), &processMachine, &nativeMachine)) return GetLastError();
    *output = nativeMachine;
    return ERROR_SUCCESS;
  }
  SYSTEM_INFO info;
  ZeroMemory(&info, sizeof(info));
  GetNativeSystemInfo(&info);
  switch (info.wProcessorArchitecture) {
    case PROCESSOR_ARCHITECTURE_ARM64: *output = IMAGE_FILE_MACHINE_ARM64; return ERROR_SUCCESS;
    case PROCESSOR_ARCHITECTURE_AMD64: *output = IMAGE_FILE_MACHINE_AMD64; return ERROR_SUCCESS;
    case PROCESSOR_ARCHITECTURE_INTEL: *output = IMAGE_FILE_MACHINE_I386; return ERROR_SUCCESS;
    default: return ERROR_NOT_SUPPORTED;
  }
}

/* Callable before HoldOwnership so incompatible-architecture installers fail fast
   without touching locks or asking a running service to yield. */
#ifdef _M_IX86
#pragma comment(linker, "/EXPORT:CheckNativeArchitecture=_CheckNativeArchitecture@4")
#else
__declspec(dllexport)
#endif
DWORD WINAPI CheckNativeArchitecture(LPCWSTR targetArchitecture) {
  clear_detail();
  if (!targetArchitecture || !targetArchitecture[0]) return ERROR_INVALID_PARAMETER;
  USHORT expectedMachine = 0;
  if (same_name(targetArchitecture, L"arm64")) expectedMachine = IMAGE_FILE_MACHINE_ARM64;
  else if (same_name(targetArchitecture, L"x64") || same_name(targetArchitecture, L"amd64")) expectedMachine = IMAGE_FILE_MACHINE_AMD64;
  else return ERROR_INVALID_PARAMETER;
  USHORT nativeMachine = 0;
  DWORD error = resolve_native_machine(&nativeMachine);
  if (error) { set_detail(L"resolve native machine failed"); return error; }
  if (nativeMachine != expectedMachine) { set_detail_path(L"architecture mismatch for target", targetArchitecture); return ERROR_NOT_SUPPORTED; }
  return ERROR_SUCCESS;
}
