/* User PATH registration belongs to the installed payload, not its npm predecessor. */
#define CLI_PATH_CAPACITY 32768
static DWORD read_user_path(HKEY key, WCHAR *path, DWORD *type) {
  DWORD bytes = CLI_PATH_CAPACITY * sizeof(WCHAR);
  DWORD error = RegQueryValueExW(key, L"Path", NULL, type, (BYTE *)path, &bytes);
  if (error == ERROR_FILE_NOT_FOUND) { path[0] = 0; *type = REG_EXPAND_SZ; return ERROR_SUCCESS; }
  if (error) return error;
  if ((*type != REG_SZ && *type != REG_EXPAND_SZ) || bytes < sizeof(WCHAR) || bytes % sizeof(WCHAR) ||
      bytes > CLI_PATH_CAPACITY * sizeof(WCHAR) || path[bytes / sizeof(WCHAR) - 1] ||
      (wcslen(path) + 1) * sizeof(WCHAR) != bytes) return ERROR_INVALID_DATA;
  return ERROR_SUCCESS;
}

/* Compare complete entries, never substring-match another application's directory. */
static BOOL cli_path_entry_matches(LPCWSTR start, size_t length, LPCWSTR directory) {
  while (length && (*start == L' ' || *start == L'\t')) { start++; length--; }
  while (length && (start[length - 1] == L' ' || start[length - 1] == L'\t')) length--;
  if (length >= 2 && start[0] == L'"' && start[length - 1] == L'"') { start++; length -= 2; }
  while (length && (start[length - 1] == L'\\' || start[length - 1] == L'/')) length--;
  size_t directory_length = wcslen(directory);
  while (directory_length && (directory[directory_length - 1] == L'\\' || directory[directory_length - 1] == L'/')) directory_length--;
  return length == directory_length && _wcsnicmp(start, directory, length) == 0;
}

static BOOL cli_path_entry_matches_expanded(
  LPCWSTR start,
  size_t length,
  LPCWSTR directory,
  WCHAR *scratch,
  WCHAR *expanded
) {
  if (cli_path_entry_matches(start, length, directory)) return TRUE;
  while (length && (*start == L' ' || *start == L'\t')) { start++; length--; }
  while (length && (start[length - 1] == L' ' || start[length - 1] == L'\t')) length--;
  if (length >= 2 && start[0] == L'"' && start[length - 1] == L'"') { start++; length -= 2; }
  if (!length || length >= CLI_PATH_CAPACITY || !wmemchr(start, L'%', length)) return FALSE;
  wmemcpy(scratch, start, length);
  scratch[length] = 0;
  DWORD needed = ExpandEnvironmentStringsW(scratch, expanded, CLI_PATH_CAPACITY);
  if (!needed || needed > CLI_PATH_CAPACITY) return FALSE;
  return cli_path_entry_matches(expanded, wcslen(expanded), directory);
}

__declspec(dllexport) DWORD WINAPI ConfigureCliPath(LPCWSTR directory, LPCWSTR registration, BOOL remove) {
  if (!leaseHeld || !directory || !*directory || wcschr(directory, L';') || !registration) return ERROR_INVALID_PARAMETER;
  HKEY environment = NULL, installation = NULL;
  DWORD error = RegCreateKeyExW(HKEY_CURRENT_USER, L"Environment", 0, NULL, 0,
    KEY_QUERY_VALUE | KEY_SET_VALUE, NULL, &environment, NULL);
  if (error) return error;
  error = RegOpenKeyExW(HKEY_CURRENT_USER, registration, 0,
    KEY_QUERY_VALUE | KEY_SET_VALUE | KEY_WOW64_32KEY, &installation);
  WCHAR *path = calloc(CLI_PATH_CAPACITY, sizeof(WCHAR));
  WCHAR *next = calloc(CLI_PATH_CAPACITY, sizeof(WCHAR));
  WCHAR *owned = calloc(CLI_PATH_CAPACITY, sizeof(WCHAR));
  WCHAR *scratch = calloc(CLI_PATH_CAPACITY, sizeof(WCHAR));
  WCHAR *expanded = calloc(CLI_PATH_CAPACITY, sizeof(WCHAR));
  DWORD type = 0;
  BOOL has_owned = FALSE;
  if (!error && (!path || !next || !owned || !scratch || !expanded)) error = ERROR_NOT_ENOUGH_MEMORY;
  if (!error) error = read_user_path(environment, path, &type);
  if (remove && error == ERROR_FILE_NOT_FOUND) { error = ERROR_SUCCESS; goto done; }
  if (!error && remove) {
    error = read_registration_string(installation, L"OwnedCliPath", owned, CLI_PATH_CAPACITY);
    if (error == ERROR_SUCCESS) {
      has_owned = TRUE;
      if (_wcsicmp(owned, directory)) { error = ERROR_INVALID_DATA; goto done; }
    } else if (error == ERROR_FILE_NOT_FOUND) {
      /* A pre-existing entry (for instance from a CLI-only install replaced by Desktop)
       * still points at this application's removed CLI launcher directory, so retire it. */
      error = ERROR_SUCCESS;
    } else {
      goto done;
    }
  }
  if (error) goto done;
  BOOL matched = FALSE;
  size_t next_length = 0;
  BOOL wrote_entry = FALSE;
  const WCHAR *entry = path;
  for (;;) {
    const WCHAR *separator = wcschr(entry, L';');
    size_t length = separator ? (size_t)(separator - entry) : wcslen(entry);
    if (cli_path_entry_matches_expanded(entry, length, directory, scratch, expanded)) {
      matched = TRUE;
    } else if (remove) {
      if (wrote_entry) next[next_length++] = L';';
      if (length) { wmemcpy(next + next_length, entry, length); next_length += length; }
      wrote_entry = TRUE;
    }
    if (!separator) break;
    entry = separator + 1;
  }
  next[next_length] = 0;
  if (!remove && matched) {
    /* Claim ownership of an existing entry (such as one left by a CLI-only install)
     * without duplicating it in User PATH, so uninstall cleanly removes it later. */
    error = RegSetValueExW(installation, L"OwnedCliPath", 0, REG_SZ,
      (const BYTE *)directory, (DWORD)((wcslen(directory) + 1) * sizeof(WCHAR)));
    goto done;
  }
  if (remove) {
    if (!matched) {
      if (has_owned) error = RegDeleteValueW(installation, L"OwnedCliPath");
      goto done;
    }
  } else {
    if (wcslen(directory) + wcslen(path) + 2 > CLI_PATH_CAPACITY) { error = ERROR_BUFFER_OVERFLOW; goto done; }
    wcscpy(next, directory);
    if (*path) { wcscat(next, L";"); wcscat(next, path); }
  }
  error = RegSetValueExW(environment, L"Path", 0, type, (const BYTE *)next, (DWORD)((wcslen(next) + 1) * sizeof(WCHAR)));
  if (error) goto done;
  if (remove) {
    if (has_owned) error = RegDeleteValueW(installation, L"OwnedCliPath");
  } else {
    error = RegSetValueExW(installation, L"OwnedCliPath", 0, REG_SZ,
      (const BYTE *)directory, (DWORD)((wcslen(directory) + 1) * sizeof(WCHAR)));
  }
  if (error) {
    /* A failed ownership write must not leave an unowned PATH change. */
    RegSetValueExW(environment, L"Path", 0, type, (const BYTE *)path, (DWORD)((wcslen(path) + 1) * sizeof(WCHAR)));
  } else {
    DWORD_PTR ignored;
    SendMessageTimeoutW(HWND_BROADCAST, WM_SETTINGCHANGE, 0, (LPARAM)L"Environment",
      SMTO_ABORTIFHUNG, 2000, &ignored);
  }
done:
  free(path); free(next); free(owned); free(scratch); free(expanded);
  if (installation) RegCloseKey(installation);
  RegCloseKey(environment);
  return error;
}

/* Resolve aliases of existing directories before comparing PATH targets. */
static BOOL same_cli_directory(LPCWSTR left, LPCWSTR right) {
  if (cli_path_entry_matches(left, wcslen(left), right)) return TRUE;
  const DWORD sharing = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
  HANDLE first = CreateFileW(left, FILE_READ_ATTRIBUTES, sharing, NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
  if (first == INVALID_HANDLE_VALUE) return FALSE;
  HANDLE second = CreateFileW(right, FILE_READ_ATTRIBUTES, sharing, NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
  BY_HANDLE_FILE_INFORMATION a, b;
  BOOL same = second != INVALID_HANDLE_VALUE &&
    GetFileInformationByHandle(first, &a) && GetFileInformationByHandle(second, &b) &&
    a.dwVolumeSerialNumber == b.dwVolumeSerialNumber &&
    a.nFileIndexHigh == b.nFileIndexHigh && a.nFileIndexLow == b.nFileIndexLow;
  if (second != INVALID_HANDLE_VALUE) CloseHandle(second);
  CloseHandle(first);
  return same;
}

static BOOL contains_cli_directory(LPWSTR path, LPCWSTR directory) {
  for (;;) {
    if (same_cli_directory(path, directory)) return TRUE;
    LPWSTR separator = wcsrchr(path, L'\\');
    if (!separator || separator <= path + 2) return FALSE;
    *separator = 0;
  }
}
__declspec(dllexport) DWORD WINAPI ValidateCliDestination(LPCWSTR destination, LPCWSTR directory) {
  if (!leaseHeld || !destination || !directory) return ERROR_INVALID_PARAMETER;
  WCHAR path[CLI_PATH_CAPACITY], cli[CLI_PATH_CAPACITY];
  DWORD length = GetFullPathNameW(destination, CLI_PATH_CAPACITY, path, NULL);
  DWORD cliLength = GetFullPathNameW(directory, CLI_PATH_CAPACITY, cli, NULL);
  if (!length || length >= CLI_PATH_CAPACITY || !cliLength || cliLength >= CLI_PATH_CAPACITY)
    return ERROR_BAD_PATHNAME;
  if (contains_cli_directory(path, cli)) return ERROR_ALREADY_EXISTS;
  /* Path was shortened by the walk. Compare the CLI's ancestors to the original. */
  if (!GetFullPathNameW(destination, CLI_PATH_CAPACITY, path, NULL)) return ERROR_BAD_PATHNAME;
  return contains_cli_directory(cli, path) ? ERROR_ALREADY_EXISTS : ERROR_SUCCESS;
}

/* Retire previous commands after installing the bundled CLI and registering its PATH. */
__declspec(dllexport) DWORD WINAPI RemovePreviousCliCommands(LPCWSTR directory, LPCWSTR installation, LPCWSTR bundled, LPWSTR conflict, DWORD capacity) {
  clear_detail();
  if (!leaseHeld || !directory || !installation || !bundled || !conflict || capacity < 2) return ERROR_INVALID_PARAMETER;
  conflict[0] = 0;
  WCHAR *path = calloc(CLI_PATH_CAPACITY, sizeof(WCHAR));
  WCHAR *entry = calloc(CLI_PATH_CAPACITY, sizeof(WCHAR));
  WCHAR *expanded = calloc(CLI_PATH_CAPACITY, sizeof(WCHAR));
  WCHAR *candidate = calloc(CLI_PATH_CAPACITY, sizeof(WCHAR));
  DWORD error = ERROR_SUCCESS;
  if (!path || !entry || !expanded || !candidate) { error = ERROR_NOT_ENOUGH_MEMORY; goto finish; }
  DWORD length = GetEnvironmentVariableW(L"PATH", path, CLI_PATH_CAPACITY);
  if (!length) { error = GetLastError() == ERROR_ENVVAR_NOT_FOUND ? ERROR_SUCCESS : GetLastError(); goto finish; }
  if (length >= CLI_PATH_CAPACITY) { error = ERROR_BUFFER_OVERFLOW; goto finish; }
  LPCWSTR cursor = path;
  for (;;) {
    LPCWSTR separator = wcschr(cursor, L';');
    size_t count = separator ? (size_t)(separator - cursor) : wcslen(cursor);
    while (count && (*cursor == L' ' || *cursor == L'\t')) { cursor++; count--; }
    while (count && (cursor[count - 1] == L' ' || cursor[count - 1] == L'\t')) count--;
    if (count >= 2 && *cursor == L'"' && cursor[count - 1] == L'"') { cursor++; count -= 2; }
    if (count) {
      wmemcpy(entry, cursor, count); entry[count] = 0;
      DWORD needed = ExpandEnvironmentStringsW(entry, expanded, CLI_PATH_CAPACITY);
      if (!needed || needed > CLI_PATH_CAPACITY) { error = needed ? ERROR_BUFFER_OVERFLOW : GetLastError(); goto finish; }
      if (!same_cli_directory(expanded, directory) && !same_cli_directory(expanded, installation) &&
          !same_cli_directory(expanded, bundled)) {
        static const LPCWSTR extensions[] = {L"", L".exe", L".com", L".cmd", L".bat", L".ps1"};
        for (size_t i = 0; i < sizeof(extensions) / sizeof(extensions[0]); i++) {
          if (swprintf(candidate, CLI_PATH_CAPACITY, L"%ls\\magnitude%ls", expanded, extensions[i]) < 0) { error = ERROR_BUFFER_OVERFLOW; goto finish; }
          DWORD attributes = GetFileAttributesW(candidate);
          if (attributes == INVALID_FILE_ATTRIBUTES) {
            DWORD failure = GetLastError();
            if (failure == ERROR_FILE_NOT_FOUND || failure == ERROR_PATH_NOT_FOUND || failure == ERROR_INVALID_NAME) continue;
            error = failure; goto finish;
          }
          if (attributes & FILE_ATTRIBUTE_DIRECTORY) continue;
          if (wcslen(candidate) >= capacity) { error = ERROR_INSUFFICIENT_BUFFER; goto finish; }
          if (!DeleteFileW(candidate)) { wcscpy(conflict, candidate); set_detail_path(L"delete previous command failed", candidate); error = GetLastError(); goto finish; }
        }
      }
    }
    if (!separator) break;
    cursor = separator + 1;
  }
finish:
  free(path); free(entry); free(expanded); free(candidate);
  return error;
}

/* The command lives outside the replaceable application tree. Retired images can remain
 * mapped by an existing foreground command; each publication uses a distinct name. */
static DWORD retire_cli_images(HANDLE directory) {
  BYTE buffer[16384];
  FILE_INFO_BY_HANDLE_CLASS query = FileIdBothDirectoryRestartInfo;
  for (;;) {
    if (!GetFileInformationByHandleEx(directory, query, buffer, sizeof(buffer)))
      return GetLastError() == ERROR_NO_MORE_FILES ? ERROR_SUCCESS : GetLastError();
    FILE_ID_BOTH_DIR_INFO *entry = (FILE_ID_BOTH_DIR_INFO *)buffer;
    BOOL removed = FALSE;
    for (;;) {
      WCHAR name[128];
      size_t count = entry->FileNameLength / sizeof(WCHAR);
      if (count < 128) {
        wmemcpy(name, entry->FileName, count); name[count] = 0;
        if ((count == 60 && !wcsncmp(name, L"magnitude-retired-", 18) && !wcscmp(name + 56, L".exe")) ||
            (count == 61 && !wcsncmp(name, L"magnitude-incoming-", 19) && !wcscmp(name + 57, L".exe"))) {
          HANDLE file = INVALID_HANDLE_VALUE;
          DWORD error = open_without_reparse(directory, name, DELETE | FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_NON_DIRECTORY_FILE, &file);
          if (!error) {
            FILE_DISPOSITION_INFO disposition = {TRUE};
            removed = SetFileInformationByHandle(file, FileDispositionInfo, &disposition, sizeof(disposition));
            CloseHandle(file);
          }
          if (removed) break;
        }
      }
      if (!entry->NextEntryOffset) break;
      entry = (FILE_ID_BOTH_DIR_INFO *)((BYTE *)entry + entry->NextEntryOffset);
    }
    query = removed ? FileIdBothDirectoryRestartInfo : FileIdBothDirectoryInfo;
  }
}

__declspec(dllexport) DWORD WINAPI InstallCliLauncher(LPCWSTR source, LPCWSTR path) {
  clear_detail();
  if (!leaseHeld || !source || !path) return ERROR_INVALID_PARAMETER;
  HANDLE parentHandle = INVALID_HANDLE_VALUE;
  HANDLE directory = INVALID_HANDLE_VALUE, incoming = INVALID_HANDLE_VALUE, current = INVALID_HANDLE_VALUE;
  HANDLE input = INVALID_HANDLE_VALUE;
  WCHAR *parent = calloc(32768, sizeof(WCHAR));
  WCHAR temporary[32768], retired[128];
  GUID id;
  WCHAR guid[40];
  BOOL moved = FALSE;
  DWORD error = parent ? split_parent_path(path, parent, NULL) : ERROR_NOT_ENOUGH_MEMORY;
  if (!error) error = ensure_parent_directory(parent, &parentHandle);
  free(parent);
  if (!error) error = magnitude_prepare_private_directory(path);
  if (!error) error = open_installation_directory(path, 0, &directory);
  if (parentHandle != INVALID_HANDLE_VALUE) { CloseHandle(parentHandle); parentHandle = INVALID_HANDLE_VALUE; }
  if (!error) error = retire_cli_images(directory);
  if (error) goto done;
  if (FAILED(CoCreateGuid(&id)) || !StringFromGUID2(&id, guid, 40) ||
      swprintf(temporary, 32768, L"%ls\\magnitude-incoming-%ls.exe", path, guid) < 0 ||
      swprintf(retired, 128, L"magnitude-retired-%ls.exe", guid) < 0) { error = ERROR_INVALID_DATA; goto done; }
  for (size_t attempt = 0;; ++attempt) {
    input = CreateFileW(source, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    error = input == INVALID_HANDLE_VALUE ? GetLastError() : ERROR_SUCCESS;
    if (!error || !is_sharing_or_lock_error(error) || attempt >= transient_lock_retry_count) break;
    Sleep(transient_lock_delays_ms[attempt]);
  }
  if (error) { set_detail_path(L"open launcher source failed", source); goto done; }
  BY_HANDLE_FILE_INFORMATION info;
  if (!GetFileInformationByHandle(input, &info)) { error = GetLastError(); goto done; }
  if (info.nNumberOfLinks != 1 || (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))) { error = ERROR_INVALID_DATA; goto done; }
  error = magnitude_create_private_content(temporary);
  if (error) { set_detail_path(L"create incoming launcher failed", temporary); goto done; }
  for (size_t attempt = 0;; ++attempt) {
    incoming = CreateFileW(temporary, GENERIC_WRITE | DELETE, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, NULL);
    error = incoming == INVALID_HANDLE_VALUE ? GetLastError() : ERROR_SUCCESS;
    if (!error || !is_sharing_or_lock_error(error) || attempt >= transient_lock_retry_count) break;
    Sleep(transient_lock_delays_ms[attempt]);
  }
  if (error) { set_detail_path(L"open incoming launcher failed", temporary); DeleteFileW(temporary); goto done; }
  BYTE buffer[16384]; DWORD read = 0, written = 0;
  for (;;) {
    if (!ReadFile(input, buffer, sizeof(buffer), &read, NULL)) { error = GetLastError(); break; }
    if (!read) break;
    if (!WriteFile(incoming, buffer, read, &written, NULL) || written != read) { error = GetLastError(); if (!error) error = ERROR_WRITE_FAULT; break; }
  }
  if (!error && !FlushFileBuffers(incoming)) error = GetLastError();
  if (error) goto done;
  error = open_without_reparse(directory, L"magnitude.exe", DELETE | FILE_READ_ATTRIBUTES,
    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_NON_DIRECTORY_FILE, &current);
  if (error == ERROR_FILE_NOT_FOUND) { current = INVALID_HANDLE_VALUE; error = ERROR_SUCCESS; }
  if (!error && current != INVALID_HANDLE_VALUE) {
    if (!GetFileInformationByHandle(current, &info)) error = GetLastError();
    else if (info.nNumberOfLinks != 1 || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) error = ERROR_INVALID_DATA;
    if (!error) { error = rename_directory(current, directory, retired); moved = !error; }
  }
  if (!error) error = rename_directory(incoming, directory, L"magnitude.exe");
  if (error && moved) {
    DWORD rollback = rename_directory(current, directory, L"magnitude.exe");
    if (rollback) error = rollback;
  }
  if (!error && current != INVALID_HANDLE_VALUE) {
    FILE_DISPOSITION_INFO disposition = {TRUE};
    SetFileInformationByHandle(current, FileDispositionInfo, &disposition, sizeof(disposition));
  }
done:
  if (incoming != INVALID_HANDLE_VALUE) {
    if (error) { FILE_DISPOSITION_INFO disposition = {TRUE}; SetFileInformationByHandle(incoming, FileDispositionInfo, &disposition, sizeof(disposition)); }
    CloseHandle(incoming);
  }
  if (current != INVALID_HANDLE_VALUE) CloseHandle(current);
  if (input != INVALID_HANDLE_VALUE) CloseHandle(input);
  if (directory != INVALID_HANDLE_VALUE) CloseHandle(directory);
  return error;
}

__declspec(dllexport) DWORD WINAPI RemoveCliLauncher(LPCWSTR path) {
  if (!leaseHeld || !path) return ERROR_INVALID_PARAMETER;
  HANDLE directory = INVALID_HANDLE_VALUE, file = INVALID_HANDLE_VALUE;
  DWORD error = open_installation_directory(path, DELETE, &directory);
  if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) return ERROR_SUCCESS;
  if (error) return error;
  error = retire_cli_images(directory);
  BYTE buffer[16384];
  FILE_INFO_BY_HANDLE_CLASS query = FileIdBothDirectoryRestartInfo;
  while (!error) {
    if (!GetFileInformationByHandleEx(directory, query, buffer, sizeof(buffer))) {
      error = GetLastError();
      if (error == ERROR_NO_MORE_FILES) error = ERROR_SUCCESS;
      break;
    }
    FILE_ID_BOTH_DIR_INFO *entry = (FILE_ID_BOTH_DIR_INFO *)buffer;
    for (;;) {
      size_t count = entry->FileNameLength / sizeof(WCHAR);
      BOOL dot = (count == 1 && entry->FileName[0] == L'.') || (count == 2 && !wcsncmp(entry->FileName, L"..", 2));
      if (!dot && (count != 13 || wcsncmp(entry->FileName, L"magnitude.exe", 13))) { error = ERROR_DIR_NOT_EMPTY; break; }
      if (!entry->NextEntryOffset) break;
      entry = (FILE_ID_BOTH_DIR_INFO *)((BYTE *)entry + entry->NextEntryOffset);
    }
    query = FileIdBothDirectoryInfo;
  }
  if (!error) {
    error = open_without_reparse(directory, L"magnitude.exe", DELETE | FILE_READ_ATTRIBUTES,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_NON_DIRECTORY_FILE, &file);
    if (error == ERROR_FILE_NOT_FOUND) { file = INVALID_HANDLE_VALUE; error = ERROR_SUCCESS; }
    if (!error && file != INVALID_HANDLE_VALUE) {
      BY_HANDLE_FILE_INFORMATION info;
      if (!GetFileInformationByHandle(file, &info)) error = GetLastError();
      else if (info.nNumberOfLinks != 1 || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) error = ERROR_INVALID_DATA;
      FILE_DISPOSITION_INFO disposition = {TRUE};
      if (!error && !SetFileInformationByHandle(file, FileDispositionInfo, &disposition, sizeof(disposition))) error = GetLastError();
      CloseHandle(file);
    }
    FILE_DISPOSITION_INFO disposition = {TRUE};
    if (!error && !SetFileInformationByHandle(directory, FileDispositionInfo, &disposition, sizeof(disposition))) error = GetLastError();
  }
  CloseHandle(directory);
  return error;
}
