#include "windows-security.h"
#include <aclapi.h>
#include <sddl.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <wchar.h>

DWORD magnitude_extended_from_full(const WCHAR *full, WCHAR **extended) {
  *extended = NULL;
  BOOL device = !wcsncmp(full, L"\\\\?\\", 4) || !wcsncmp(full, L"\\\\.\\", 4);
  BOOL unc = !device && full[0] == L'\\' && full[1] == L'\\';
  const WCHAR *prefix = device ? L"" : unc ? L"\\\\?\\UNC\\" : L"\\\\?\\";
  const WCHAR *rest = unc ? full + 2 : full;
  size_t size = wcslen(prefix) + wcslen(rest) + 1;
  *extended = calloc(size, sizeof(WCHAR));
  if (!*extended) return ERROR_NOT_ENOUGH_MEMORY;
  wcscpy(*extended, prefix); wcscat(*extended, rest);
  return ERROR_SUCCESS;
}
/* `path` resolved against the current directory and in extended-length form; see the header. Caller frees. */
static DWORD extended_path(const WCHAR *path, WCHAR **extended) {
  *extended = NULL;
  if (!wcsncmp(path, L"\\\\?\\", 4) || !wcsncmp(path, L"\\\\.\\", 4)) return magnitude_extended_from_full(path, extended);
  DWORD needed = GetFullPathNameW(path, 0, NULL, NULL);
  if (!needed) return GetLastError();
  WCHAR *full = calloc(needed, sizeof(WCHAR));
  if (!full) return ERROR_NOT_ENOUGH_MEMORY;
  DWORD length = GetFullPathNameW(path, needed, full, NULL);
  DWORD error = !length ? GetLastError() : length >= needed ? ERROR_INVALID_NAME : magnitude_extended_from_full(full, extended);
  free(full); return error;
}
static DWORD current_user(TOKEN_USER **user) {
  HANDLE token; DWORD bytes = 0;
  *user = NULL;
  if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return GetLastError();
  GetTokenInformation(token, TokenUser, NULL, 0, &bytes);
  DWORD error = GetLastError();
  if (error != ERROR_INSUFFICIENT_BUFFER || !bytes) { CloseHandle(token); return ERROR_INVALID_DATA; }
  *user = malloc(bytes);
  if (!*user) { CloseHandle(token); return ERROR_NOT_ENOUGH_MEMORY; }
  if (!GetTokenInformation(token, TokenUser, *user, bytes, &bytes)) {
    error = GetLastError(); free(*user); *user = NULL;
  } else error = ERROR_SUCCESS;
  CloseHandle(token); return error;
}
static DWORD format_private_descriptor(BOOL directory, BOOL include_trusted_os, PSECURITY_DESCRIPTOR *descriptor) {
  TOKEN_USER *user = NULL; WCHAR *sid = NULL, *sddl = NULL;
  *descriptor = NULL;
  DWORD error = current_user(&user);
  if (error) return error;
  if (!ConvertSidToStringSidW(user->User.Sid, &sid)) { error = GetLastError(); goto cleanup; }
  BOOL add_sy = include_trusted_os && !IsWellKnownSid(user->User.Sid, WinLocalSystemSid);
  BOOL add_ba = include_trusted_os && !IsWellKnownSid(user->User.Sid, WinBuiltinAdministratorsSid);
  const WCHAR *flags = directory ? L"OICI" : L"";
  size_t size = 2 * wcslen(sid) + 96;
  sddl = calloc(size, sizeof(WCHAR));
  if (!sddl) { error = ERROR_NOT_ENOUGH_MEMORY; goto cleanup; }
  int written = swprintf(sddl, size, L"O:%lsD:P(A;%ls;FA;;;%ls)%ls%ls%ls%ls%ls%ls",
    sid, flags, sid,
    add_sy ? L"(A;" : L"", add_sy ? flags : L"", add_sy ? L";FA;;;SY)" : L"",
    add_ba ? L"(A;" : L"", add_ba ? flags : L"", add_ba ? L";FA;;;BA)" : L"");
  if (written < 0 || (size_t)written >= size) {
    error = ERROR_INVALID_DATA; goto cleanup;
  }
  if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, SDDL_REVISION_1, descriptor, NULL)) error = GetLastError();
cleanup:
  free(sddl); if (sid) LocalFree(sid); free(user); return error;
}
DWORD magnitude_private_descriptor(BOOL directory, PSECURITY_DESCRIPTOR *descriptor) {
  return format_private_descriptor(directory, TRUE, descriptor);
}
DWORD magnitude_private_pipe_descriptor(PSECURITY_DESCRIPTOR *descriptor) {
  return format_private_descriptor(FALSE, FALSE, descriptor);
}
static const WCHAR *display_path(const WCHAR *path) {
  if (!path) return L"";
  if (!wcsncmp(path, L"\\\\?\\", 4) && wcsncmp(path, L"\\\\?\\UNC\\", 8) != 0) return path + 4;
  return path;
}
static void set_detail_text(WCHAR *detail, size_t capacity, const WCHAR *text) {
  if (!detail || !capacity) return;
  if (!text) { detail[0] = 0; return; }
  _snwprintf(detail, capacity - 1, L"%ls", text);
  detail[capacity - 1] = 0;
}
static void set_detail_with_path(WCHAR *detail, size_t capacity, const WCHAR *prefix,
    const WCHAR *reason, const WCHAR *path) {
  if (!detail || !capacity) return;
  const WCHAR *shown = display_path(path);
  if (prefix && prefix[0] && reason && reason[0] && shown[0]) {
    _snwprintf(detail, capacity - 1, L"%ls (%ls): %ls", prefix, reason, shown);
  } else if (prefix && prefix[0] && shown[0]) {
    _snwprintf(detail, capacity - 1, L"%ls: %ls", prefix, shown);
  } else if (reason && reason[0] && shown[0]) {
    _snwprintf(detail, capacity - 1, L"%ls: %ls", reason, shown);
  } else if (reason && reason[0]) {
    _snwprintf(detail, capacity - 1, L"%ls", reason);
  } else if (prefix && prefix[0]) {
    _snwprintf(detail, capacity - 1, L"%ls", prefix);
  } else {
    detail[0] = 0;
  }
  detail[capacity - 1] = 0;
}
static BOOL volume_lacks_persistent_acls(HANDLE handle, WCHAR fs_name[64]) {
  if (fs_name) fs_name[0] = 0;
  DWORD flags = 0;
  if (!GetVolumeInformationByHandleW(handle, NULL, 0, NULL, NULL, &flags, fs_name, fs_name ? 64 : 0)) {
    return FALSE;
  }
  return (flags & FILE_PERSISTENT_ACLS) == 0;
}
static void set_detail_fs_unsupported(WCHAR *detail, size_t capacity, const WCHAR *fs_name) {
  if (!detail || !capacity) return;
  if (fs_name && fs_name[0]) {
    _snwprintf(detail, capacity - 1, L"filesystem %ls does not support NTFS permissions", fs_name);
    detail[capacity - 1] = 0;
  } else {
    set_detail_text(detail, capacity, L"filesystem does not support NTFS permissions");
  }
}
static void describe_reparse_point(HANDLE handle, WCHAR *detail, size_t capacity) {
  if (!detail || !capacity) return;
  FILE_ATTRIBUTE_TAG_INFO tag_info;
  if (GetFileInformationByHandleEx(handle, FileAttributeTagInfo, &tag_info, (DWORD)sizeof(tag_info))) {
    DWORD tag = tag_info.ReparseTag;
    if (tag == IO_REPARSE_TAG_SYMLINK) {
      set_detail_text(detail, capacity, L"symbolic link is not allowed");
      return;
    }
    if (tag == IO_REPARSE_TAG_MOUNT_POINT) {
      set_detail_text(detail, capacity, L"directory junction or mount point is not allowed");
      return;
    }
    if ((tag & 0xFFFF0FFFUL) == 0x9000001AUL) {
      set_detail_text(detail, capacity, L"cloud-synced folder or OneDrive placeholder is not allowed");
      return;
    }
    _snwprintf(detail, capacity - 1, L"reparse point (tag 0x%08lX) is not allowed", (unsigned long)tag);
    detail[capacity - 1] = 0;
    return;
  }
  set_detail_text(detail, capacity, L"reparse point (symlink, junction, or cloud folder) is not allowed");
}
static DWORD validate_trusted_acl(HANDLE handle, BOOL protected_dacl, BYTE expected_flags,
    BOOL allow_admin_owner, BOOL *needs_os_upgrade, WCHAR *detail, size_t detail_capacity) {
  if (needs_os_upgrade) *needs_os_upgrade = FALSE;
  if (detail && detail_capacity) detail[0] = 0;
  PSID owner = NULL; PACL acl = NULL; PSECURITY_DESCRIPTOR descriptor = NULL;
  TOKEN_USER *user = NULL;
  WCHAR fs_name[64];
  const WCHAR *reason = NULL;
  SECURITY_DESCRIPTOR_CONTROL control = 0;
  DWORD revision = 0;
  BOOL has_user = FALSE, has_system = FALSE, has_admins = FALSE;
  BOOL trusted_owner = FALSE;
  DWORD error = GetSecurityInfo(handle, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
    &owner, NULL, &acl, NULL, &descriptor);
  if (error) {
    if (volume_lacks_persistent_acls(handle, fs_name)) {
      set_detail_fs_unsupported(detail, detail_capacity, fs_name);
    } else {
      set_detail_text(detail, detail_capacity, L"read security descriptor failed");
    }
    return error;
  }
  error = current_user(&user);
  if (error) {
    set_detail_text(detail, detail_capacity, L"read current user token failed");
    goto cleanup;
  }
  if (!owner || !IsValidSid(owner)) {
    reason = L"missing or invalid owner";
    error = ERROR_ACCESS_DENIED;
    goto reject;
  }
  trusted_owner = EqualSid(owner, user->User.Sid) ||
    (allow_admin_owner && IsWellKnownSid(owner, WinBuiltinAdministratorsSid));
  if (!trusted_owner) {
    if (IsWellKnownSid(owner, WinBuiltinAdministratorsSid)) {
      reason = L"owned by BUILTIN\\Administrators instead of current user";
    } else if (IsWellKnownSid(owner, WinLocalSystemSid)) {
      reason = L"owned by SYSTEM instead of current user";
    } else {
      reason = L"owned by a different user account";
    }
    error = ERROR_ACCESS_DENIED;
    goto reject;
  }
  if (!acl || !IsValidAcl(acl)) {
    reason = L"missing or invalid DACL";
    error = ERROR_ACCESS_DENIED;
    goto reject;
  }
  if (!GetSecurityDescriptorControl(descriptor, &control, &revision)) {
    reason = L"read security descriptor control failed";
    error = ERROR_ACCESS_DENIED;
    goto reject;
  }
  if (((control & SE_DACL_PROTECTED) != 0) != (protected_dacl != FALSE)) {
    reason = protected_dacl
      ? L"permissions are inherited (unprotected DACL)"
      : L"permissions are protected instead of inherited";
    error = ERROR_ACCESS_DENIED;
    goto reject;
  }
  if (!acl->AceCount) {
    reason = L"empty DACL";
    error = ERROR_ACCESS_DENIED;
    goto reject;
  }
  if (acl->AceCount > 3) {
    reason = L"unexpected extra ACEs in DACL";
    error = ERROR_ACCESS_DENIED;
    goto reject;
  }
  for (DWORD index = 0; index < acl->AceCount; ++index) {
    ACCESS_ALLOWED_ACE *ace = NULL;
    if (!GetAce(acl, index, (void **)&ace)) {
      reason = L"read ACE failed";
      error = ERROR_ACCESS_DENIED;
      goto reject;
    }
    if (ace->Header.AceType != ACCESS_ALLOWED_ACE_TYPE) {
      reason = L"unexpected deny or non-allow ACE in DACL";
      error = ERROR_ACCESS_DENIED;
      goto reject;
    }
    if (!IsValidSid(&ace->SidStart)) {
      reason = L"invalid SID in DACL";
      error = ERROR_ACCESS_DENIED;
      goto reject;
    }
    if (EqualSid(&ace->SidStart, user->User.Sid)) {
      if (has_user) { reason = L"duplicate user ACE in DACL"; error = ERROR_ACCESS_DENIED; goto reject; }
      has_user = TRUE;
    } else if (IsWellKnownSid(&ace->SidStart, WinLocalSystemSid)) {
      if (has_system) { reason = L"duplicate SYSTEM ACE in DACL"; error = ERROR_ACCESS_DENIED; goto reject; }
      has_system = TRUE;
    } else if (IsWellKnownSid(&ace->SidStart, WinBuiltinAdministratorsSid)) {
      if (has_admins) { reason = L"duplicate BUILTIN\\Administrators ACE in DACL"; error = ERROR_ACCESS_DENIED; goto reject; }
      has_admins = TRUE;
    } else {
      if (IsWellKnownSid(&ace->SidStart, WinBuiltinUsersSid)) reason = L"unexpected BUILTIN\\Users ACE in DACL";
      else if (IsWellKnownSid(&ace->SidStart, WinWorldSid)) reason = L"unexpected Everyone ACE in DACL";
      else if (IsWellKnownSid(&ace->SidStart, WinAuthenticatedUserSid)) reason = L"unexpected Authenticated Users ACE in DACL";
      else reason = L"unexpected principal ACE in DACL";
      error = ERROR_ACCESS_DENIED;
      goto reject;
    }
    if (ace->Header.AceFlags != expected_flags) {
      reason = (protected_dacl && (ace->Header.AceFlags & INHERITED_ACE))
        ? L"unexpected inherited ACE in DACL"
        : L"unexpected ACE inheritance flags in DACL";
      error = ERROR_ACCESS_DENIED;
      goto reject;
    }
    if (ace->Mask != FILE_ALL_ACCESS) {
      reason = L"unexpected ACE access mask in DACL";
      error = ERROR_ACCESS_DENIED;
      goto reject;
    }
  }
  if (!has_user) {
    reason = L"DACL does not grant access to current user";
    error = ERROR_ACCESS_DENIED;
    goto reject;
  }
  if (needs_os_upgrade) {
    BOOL need_sy = !has_system && !IsWellKnownSid(user->User.Sid, WinLocalSystemSid);
    BOOL need_ba = !has_admins && !IsWellKnownSid(user->User.Sid, WinBuiltinAdministratorsSid);
    *needs_os_upgrade = need_sy || need_ba;
  }
  goto cleanup;
reject:
  if (volume_lacks_persistent_acls(handle, fs_name)) {
    set_detail_fs_unsupported(detail, detail_capacity, fs_name);
  } else {
    set_detail_text(detail, detail_capacity, reason);
  }
cleanup:
  free(user); LocalFree(descriptor); return error;
}
static DWORD private_handle(HANDLE handle, BOOL directory, BOOL *needs_os_upgrade, WCHAR *detail, size_t detail_capacity) {
  BYTE flags = (BYTE)(directory ? OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE : 0);
  return validate_trusted_acl(handle, TRUE, flags, FALSE, needs_os_upgrade, detail, detail_capacity);
}
static DWORD upgrade_private_handle(HANDLE handle, BOOL directory, WCHAR *detail, size_t detail_capacity) {
  PSECURITY_DESCRIPTOR descriptor = NULL;
  DWORD error = magnitude_private_descriptor(directory, &descriptor);
  if (error) {
    set_detail_text(detail, detail_capacity, L"build private security descriptor failed");
    return error;
  }
  PACL dacl = NULL; BOOL present = FALSE, defaulted = FALSE;
  if (!GetSecurityDescriptorDacl(descriptor, &present, &dacl, &defaulted) || !present || !dacl) {
    LocalFree(descriptor);
    set_detail_text(detail, detail_capacity, L"extract private DACL failed");
    return ERROR_INVALID_SECURITY_DESCR;
  }
  error = SetSecurityInfo(handle, SE_FILE_OBJECT,
    DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
    NULL, NULL, dacl, NULL);
  LocalFree(descriptor);
  if (error) {
    set_detail_text(detail, detail_capacity, L"SetSecurityInfo failed");
    return error;
  }
  return private_handle(handle, directory, NULL, detail, detail_capacity);
}
/* Reopens an already-validated object by its 128-bit file ID with WRITE_DAC only when an
 * in-place legacy DACL upgrade is required, avoiding unconditional WRITE_DAC on normal opens
 * and avoiding ReOpenFile (which Windows rejects with ERROR_ACCESS_DENIED on directory handles).
 * Because the caller keeps `handle` open, the file ID stays pinned with zero TOCTOU window. */
static DWORD upgrade_private_handle_reopen(HANDLE handle, BOOL directory, WCHAR *detail, size_t detail_capacity) {
  FILE_ID_INFO identity;
  if (!GetFileInformationByHandleEx(handle, FileIdInfo, &identity, (DWORD)sizeof(identity))) {
    DWORD error = GetLastError();
    set_detail_text(detail, detail_capacity,
      directory ? L"query directory file ID for DACL upgrade failed" : L"query lock file ID for DACL upgrade failed");
    return error;
  }
  FILE_ID_DESCRIPTOR desc;
  ZeroMemory(&desc, sizeof(desc));
  desc.dwSize = (DWORD)sizeof(desc);
  desc.Type = ExtendedFileIdType;
  desc.ExtendedFileId = identity.FileId;
  DWORD access = READ_CONTROL | WRITE_DAC | (directory ? FILE_READ_ATTRIBUTES | FILE_LIST_DIRECTORY : 0);
  DWORD flags = (directory ? FILE_FLAG_BACKUP_SEMANTICS : 0) | FILE_FLAG_OPEN_REPARSE_POINT;
  HANDLE writable = OpenFileById(handle, &desc, access,
    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL, flags);
  if (writable == INVALID_HANDLE_VALUE) {
    DWORD error = GetLastError();
    set_detail_text(detail, detail_capacity,
      directory ? L"reopen directory for DACL upgrade failed" : L"reopen lock file for DACL upgrade failed");
    return error;
  }
  DWORD error = upgrade_private_handle(writable, directory, detail, detail_capacity);
  CloseHandle(writable);
  return error;
}
static DWORD validate_private_directory_object(HANDLE directory, BOOL *needs_os_upgrade, WCHAR *detail, size_t detail_capacity) {
  if (detail && detail_capacity) detail[0] = 0;
  BY_HANDLE_FILE_INFORMATION info;
  if (GetFileType(directory) != FILE_TYPE_DISK) {
    set_detail_text(detail, detail_capacity, L"not on a local disk");
    return ERROR_ACCESS_DENIED;
  }
  if (!GetFileInformationByHandle(directory, &info)) {
    DWORD error = GetLastError();
    set_detail_text(detail, detail_capacity, L"stat directory failed");
    return error ? error : ERROR_ACCESS_DENIED;
  }
  if (!(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
    set_detail_text(detail, detail_capacity, L"path is not a directory");
    return ERROR_ACCESS_DENIED;
  }
  if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
    describe_reparse_point(directory, detail, detail_capacity);
    return ERROR_ACCESS_DENIED;
  }
  return private_handle(directory, TRUE, needs_os_upgrade, detail, detail_capacity);
}
DWORD magnitude_validate_private_directory_detail(HANDLE directory, WCHAR *detail, size_t detail_capacity) {
  return validate_private_directory_object(directory, NULL, detail, detail_capacity);
}
DWORD magnitude_validate_private_directory(HANDLE directory) {
  return magnitude_validate_private_directory_detail(directory, NULL, 0);
}
DWORD magnitude_upgrade_private_directory_detail(HANDLE directory, WCHAR *detail, size_t detail_capacity) {
  BOOL needs_upgrade = FALSE;
  DWORD error = validate_private_directory_object(directory, &needs_upgrade, detail, detail_capacity);
  if (!error && needs_upgrade) error = upgrade_private_handle(directory, TRUE, detail, detail_capacity);
  return error;
}
DWORD magnitude_upgrade_private_directory(HANDLE directory) {
  return magnitude_upgrade_private_directory_detail(directory, NULL, 0);
}
static DWORD prepare_private_directory(const WCHAR *path) {
  PSECURITY_DESCRIPTOR descriptor = NULL;
  DWORD error = magnitude_private_descriptor(TRUE, &descriptor);
  if (error) return error;
  SECURITY_ATTRIBUTES attributes = { (DWORD)sizeof(attributes), descriptor, FALSE };
  if (!CreateDirectoryW(path, &attributes) && GetLastError() != ERROR_ALREADY_EXISTS) error = GetLastError();
  LocalFree(descriptor);
  if (error) return error;
  HANDLE directory = CreateFileW(path, READ_CONTROL | FILE_READ_ATTRIBUTES | FILE_LIST_DIRECTORY,
    FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING,
    FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
  if (directory == INVALID_HANDLE_VALUE) return GetLastError();
  BOOL needs_upgrade = FALSE;
  error = validate_private_directory_object(directory, &needs_upgrade, NULL, 0);
  if (!error && needs_upgrade) error = upgrade_private_handle_reopen(directory, TRUE, NULL, 0);
  CloseHandle(directory);
  return error;
}
/* Only the known inherited cache ACL can be retired. Generic private-directory
 * validation remains strict; unknown contents and permissions are preserved. */
static DWORD inherited_update_directory(HANDLE directory) {
  return validate_trusted_acl(directory, FALSE, INHERITED_ACE | OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE, TRUE, NULL, NULL, 0);
}
static BOOL update_cache_entry(const WCHAR *name, DWORD attributes) {
  if (!wcscmp(name, L".") || !wcscmp(name, L"..")) return TRUE;
  if (attributes & FILE_ATTRIBUTE_REPARSE_POINT) return FALSE;
  if (attributes & FILE_ATTRIBUTE_DIRECTORY) {
    const WCHAR *prefix = L"desktop-update-";
    size_t length = wcslen(prefix);
    if (wcsncmp(name, prefix, length) || !name[length]) return FALSE;
    for (const WCHAR *p = name + length; *p; ++p)
      if (!((*p >= L'a' && *p <= L'z') || (*p >= L'A' && *p <= L'Z') || (*p >= L'0' && *p <= L'9'))) return FALSE;
    return TRUE;
  }
  if (!wcscmp(name, L"update.json") || !wcscmp(name, L"outcome.json") ||
      !wcscmp(name, L"unattended-hold.json") || !wcscmp(name, L"magnitude-setup.exe")) return TRUE;
  const WCHAR *id = !wcsncmp(name, L"update-", 7) ? name + 7 : !wcsncmp(name, L"installer-", 10) ? name + 10 : NULL;
  if (!id || wcslen(id) != 40 || wcscmp(id + 36, L".tmp")) return FALSE;
  for (size_t i = 0; i < 36; ++i) {
    BOOL hyphen = i == 8 || i == 13 || i == 18 || i == 23;
    if (hyphen ? id[i] != L'-' : !((id[i] >= L'0' && id[i] <= L'9') || (id[i] >= L'a' && id[i] <= L'f'))) return FALSE;
  }
  return TRUE;
}
static DWORD recover_update_directory(const WCHAR *path, BOOL *retired) {
  *retired = FALSE;
  DWORD error = prepare_private_directory(path);
  if (!error) return ERROR_SUCCESS;
  HANDLE directory = CreateFileW(path, READ_CONTROL | FILE_READ_ATTRIBUTES | FILE_LIST_DIRECTORY | DELETE,
    FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING,
    FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
  if (directory == INVALID_HANDLE_VALUE) return GetLastError();
  BY_HANDLE_FILE_INFORMATION info;
  if (GetFileType(directory) != FILE_TYPE_DISK || !GetFileInformationByHandle(directory, &info) ||
      !(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
    error = ERROR_ACCESS_DENIED; goto cleanup;
  }
  error = inherited_update_directory(directory);
  if (error) goto cleanup;
  BYTE buffer[65536]; DWORD count = 0;
  for (;;) {
    if (!GetFileInformationByHandleEx(directory, FileIdBothDirectoryInfo, buffer, sizeof(buffer))) {
      error = GetLastError() == ERROR_NO_MORE_FILES ? ERROR_SUCCESS : GetLastError(); break;
    }
    FILE_ID_BOTH_DIR_INFO *entry = (FILE_ID_BOTH_DIR_INFO *)buffer;
    for (;;) {
      WCHAR name[256];
      if (++count > 1024 || entry->FileNameLength >= sizeof(name) || entry->FileNameLength % sizeof(WCHAR)) {
        error = ERROR_INVALID_DATA; goto cleanup;
      }
      memcpy(name, entry->FileName, entry->FileNameLength); name[entry->FileNameLength / sizeof(WCHAR)] = 0;
      if (!update_cache_entry(name, entry->FileAttributes)) { error = ERROR_ACCESS_DENIED; goto cleanup; }
      if (!entry->NextEntryOffset) break;
      entry = (FILE_ID_BOTH_DIR_INFO *)((BYTE *)entry + entry->NextEntryOffset);
    }
  }
  if (error) goto cleanup;
  FILE_ID_INFO identity;
  if (!GetFileInformationByHandleEx(directory, FileIdInfo, &identity, sizeof(identity))) { error = GetLastError(); goto cleanup; }
  size_t length = wcslen(path);
  WCHAR *destination = calloc(length + 42, sizeof(WCHAR));
  if (!destination) { error = ERROR_NOT_ENOUGH_MEMORY; goto cleanup; }
  memcpy(destination, path, length * sizeof(WCHAR));
  memcpy(destination + length, L"-retired-", 9 * sizeof(WCHAR));
  static const WCHAR hex[] = L"0123456789abcdef";
  for (size_t i = 0; i < 16; ++i) {
    destination[length + 9 + i * 2] = hex[identity.FileId.Identifier[i] >> 4];
    destination[length + 10 + i * 2] = hex[identity.FileId.Identifier[i] & 15];
  }
  DWORD bytes = (DWORD)(wcslen(destination) * sizeof(WCHAR));
  DWORD size = (DWORD)sizeof(FILE_RENAME_INFO) + bytes;
  FILE_RENAME_INFO *rename = calloc(1, size);
  if (!rename) { free(destination); error = ERROR_NOT_ENOUGH_MEMORY; goto cleanup; }
  rename->FileNameLength = bytes;
  memcpy(rename->FileName, destination, bytes);
  if (!SetFileInformationByHandle(directory, FileRenameInfo, rename, size)) error = GetLastError();
  else *retired = TRUE;
  free(rename); free(destination);
cleanup:
  CloseHandle(directory);
  if (!error) error = prepare_private_directory(path);
  return error;
}
static DWORD create_private_content(const WCHAR *path) {
  PSECURITY_DESCRIPTOR descriptor = NULL;
  DWORD error = magnitude_private_descriptor(FALSE, &descriptor);
  if (error) return error;
  SECURITY_ATTRIBUTES attributes = { (DWORD)sizeof(attributes), descriptor, FALSE };
  HANDLE file = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0, &attributes,
    CREATE_NEW, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
  error = file == INVALID_HANDLE_VALUE ? GetLastError() : ERROR_SUCCESS;
  if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
  LocalFree(descriptor); return error;
}
static DWORD validate_private_content(const WCHAR *path) {
  HANDLE file = CreateFileW(path, GENERIC_READ | READ_CONTROL, FILE_SHARE_READ, NULL,
    OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, NULL);
  if (file == INVALID_HANDLE_VALUE) return GetLastError();
  BY_HANDLE_FILE_INFORMATION info;
  DWORD error = GetFileType(file) != FILE_TYPE_DISK || !GetFileInformationByHandle(file, &info) ||
    info.nNumberOfLinks != 1 || (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))
    ? ERROR_ACCESS_DENIED : private_handle(file, FALSE, NULL, NULL, 0);
  CloseHandle(file); return error;
}
DWORD magnitude_directory_endpoint(HANDLE directory, WCHAR endpoint[128]) {
  endpoint[0] = 0;
  DWORD error = magnitude_validate_private_directory(directory);
  if (error) return error;
  FILE_ID_INFO identity;
  if (!GetFileInformationByHandleEx(directory, FileIdInfo, &identity, (DWORD)sizeof(identity))) return GetLastError();
  BOOL identified = FALSE;
  for (size_t index = 0; index < 16; ++index) if (identity.FileId.Identifier[index]) identified = TRUE;
  if (!identified) return ERROR_INVALID_DATA;
  WCHAR *path = calloc(32768, sizeof(WCHAR));
  if (!path) return ERROR_NOT_ENOUGH_MEMORY;
  DWORD length = GetFinalPathNameByHandleW(directory, path, 32768, VOLUME_NAME_GUID | FILE_NAME_NORMALIZED);
  if (!length) { error = GetLastError(); free(path); return error; }
  if (length >= 32768 || length < 49 || wcsncmp(path, L"\\\\?\\Volume{", 11) || path[47] != L'}' || path[48] != L'\\') {
    free(path); return ERROR_NOT_SUPPORTED;
  }
  WCHAR volume[37], file[33];
  static const WCHAR hex[] = L"0123456789abcdef";
  for (size_t index = 0; index < 36; ++index) {
    WCHAR value = path[11 + index];
    if (value >= L'A' && value <= L'F') value = (WCHAR)(value + (L'a' - L'A'));
    BOOL hyphen = index == 8 || index == 13 || index == 18 || index == 23;
    if (hyphen ? value != L'-' : !((value >= L'0' && value <= L'9') || (value >= L'a' && value <= L'f'))) {
      free(path); return ERROR_INVALID_DATA;
    }
    volume[index] = value;
  }
  volume[36] = 0; free(path);
  for (size_t index = 0; index < 16; ++index) {
    file[2 * index] = hex[identity.FileId.Identifier[index] >> 4];
    file[2 * index + 1] = hex[identity.FileId.Identifier[index] & 15];
  }
  file[32] = 0;
  return swprintf(endpoint, 128, L"\\\\.\\pipe\\magnitude-app-%ls-%ls", volume, file) > 0 ? ERROR_SUCCESS : ERROR_INVALID_DATA;
}
static DWORD inspect_application_endpoint(const WCHAR *path, WCHAR endpoint[128], BOOL *missing) {
  *missing = FALSE; endpoint[0] = 0;
  HANDLE directory = CreateFileW(path, READ_CONTROL | FILE_READ_ATTRIBUTES | FILE_LIST_DIRECTORY, FILE_SHARE_READ | FILE_SHARE_WRITE,
    NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
  if (directory == INVALID_HANDLE_VALUE) {
    DWORD error = GetLastError();
    if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) { *missing = TRUE; return ERROR_SUCCESS; }
    return error;
  }
  DWORD error = magnitude_directory_endpoint(directory, endpoint);
  CloseHandle(directory); return error;
}
static DWORD open_private_lock(const WCHAR *path, HANDLE *file, HANDLE *directory, WCHAR *detail, size_t detail_capacity) {
  *file = INVALID_HANDLE_VALUE; *directory = INVALID_HANDLE_VALUE;
  if (detail && detail_capacity) detail[0] = 0;
  size_t length = wcslen(path);
  WCHAR *parent = calloc(length + 1, sizeof(WCHAR));
  if (!parent) return ERROR_NOT_ENOUGH_MEMORY;
  memcpy(parent, path, (length + 1) * sizeof(WCHAR));
  for (size_t index = 0; index < length; ++index) if (parent[index] == L'/') parent[index] = L'\\';
  WCHAR *separator = wcsrchr(parent, L'\\');
  if (!separator || !separator[1] || separator == parent + 2 ||
      (separator == parent + 6 && !wcsncmp(parent, L"\\\\?\\", 4))) {
    set_detail_with_path(detail, detail_capacity, L"invalid lock path", NULL, path);
    free(parent);
    return ERROR_INVALID_NAME;
  }
  *separator = 0;
  PSECURITY_DESCRIPTOR descriptor = NULL;
  WCHAR reason[256];
  reason[0] = 0;
  BOOL dir_needs_upgrade = FALSE;
  BOOL file_needs_upgrade = FALSE;
  BY_HANDLE_FILE_INFORMATION info;
  DWORD error = magnitude_private_descriptor(TRUE, &descriptor);
  if (error) {
    set_detail_text(detail, detail_capacity, L"build private directory security descriptor failed");
    free(parent);
    return error;
  }
  SECURITY_ATTRIBUTES attributes = { (DWORD)sizeof(attributes), descriptor, FALSE };
  if (!CreateDirectoryW(parent, &attributes) && GetLastError() != ERROR_ALREADY_EXISTS) {
    error = GetLastError();
    set_detail_with_path(detail, detail_capacity, L"create state directory failed", NULL, parent);
    goto cleanup;
  }
  // Metadata-only opens do not participate in Windows sharing checks. Directory
  // read access makes the omitted FILE_SHARE_DELETE prevent renaming this identity.
  // Avoid requesting WRITE_DAC upfront; reopen by file ID only if legacy upgrade is needed.
  *directory = CreateFileW(parent, READ_CONTROL | FILE_READ_ATTRIBUTES | FILE_LIST_DIRECTORY, FILE_SHARE_READ | FILE_SHARE_WRITE,
    NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
  if (*directory == INVALID_HANDLE_VALUE) {
    error = GetLastError();
    set_detail_with_path(detail, detail_capacity, L"open state directory failed", NULL, parent);
    goto cleanup;
  }
  error = validate_private_directory_object(*directory, &dir_needs_upgrade, reason, 256);
  if (error) {
    set_detail_with_path(detail, detail_capacity, L"state directory", reason, parent);
    goto cleanup;
  }
  if (dir_needs_upgrade) {
    error = upgrade_private_handle_reopen(*directory, TRUE, reason, 256);
    if (error) {
      set_detail_with_path(detail, detail_capacity, L"upgrade state directory permissions failed", reason, parent);
      goto cleanup;
    }
  }
  LocalFree(descriptor); descriptor = NULL;
  error = magnitude_private_descriptor(FALSE, &descriptor);
  if (error) {
    set_detail_text(detail, detail_capacity, L"build private lock file security descriptor failed");
    goto cleanup;
  }
  attributes.lpSecurityDescriptor = descriptor;
  *file = CreateFileW(path, GENERIC_READ | GENERIC_WRITE | READ_CONTROL, FILE_SHARE_READ | FILE_SHARE_WRITE,
    &attributes, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
  if (*file == INVALID_HANDLE_VALUE) {
    error = GetLastError();
    set_detail_with_path(detail, detail_capacity, L"open lock file failed", NULL, path);
    goto cleanup;
  }
  if (GetFileType(*file) != FILE_TYPE_DISK) {
    error = ERROR_ACCESS_DENIED;
    set_detail_with_path(detail, detail_capacity, L"lock file", L"not on a local disk", path);
    goto cleanup;
  }
  if (!GetFileInformationByHandle(*file, &info)) {
    error = GetLastError();
    set_detail_with_path(detail, detail_capacity, L"stat lock file failed", NULL, path);
    goto cleanup;
  }
  if (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
    error = ERROR_ACCESS_DENIED;
    set_detail_with_path(detail, detail_capacity, L"lock file", L"path is a directory", path);
    goto cleanup;
  }
  if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) {
    error = ERROR_ACCESS_DENIED;
    describe_reparse_point(*file, reason, 256);
    set_detail_with_path(detail, detail_capacity, L"lock file", reason, path);
    goto cleanup;
  }
  if (info.nNumberOfLinks != 1) {
    error = ERROR_ACCESS_DENIED;
    set_detail_with_path(detail, detail_capacity, L"lock file", L"multiple hard links are not allowed", path);
    goto cleanup;
  }
  reason[0] = 0;
  error = private_handle(*file, FALSE, &file_needs_upgrade, reason, 256);
  if (error) {
    set_detail_with_path(detail, detail_capacity, L"lock file", reason, path);
    goto cleanup;
  }
  if (file_needs_upgrade) {
    error = upgrade_private_handle_reopen(*file, FALSE, reason, 256);
    if (error) {
      set_detail_with_path(detail, detail_capacity, L"upgrade lock file permissions failed", reason, path);
      goto cleanup;
    }
  }
cleanup:
  if (error) {
    if (*file != INVALID_HANDLE_VALUE) CloseHandle(*file);
    if (*directory != INVALID_HANDLE_VALUE) CloseHandle(*directory);
    *file = INVALID_HANDLE_VALUE; *directory = INVALID_HANDLE_VALUE;
  }
  if (descriptor) LocalFree(descriptor); free(parent); return error;
}
#define WITH_EXTENDED_PATH(call) \
  WCHAR *extended = NULL; \
  DWORD error = extended_path(path, &extended); \
  if (error) return error; \
  error = call; \
  free(extended); return error;
DWORD magnitude_prepare_private_directory(const WCHAR *path) { WITH_EXTENDED_PATH(prepare_private_directory(extended)) }
DWORD magnitude_recover_update_directory(const WCHAR *path, BOOL *retired) { *retired = FALSE; WITH_EXTENDED_PATH(recover_update_directory(extended, retired)) }
DWORD magnitude_create_private_content(const WCHAR *path) { WITH_EXTENDED_PATH(create_private_content(extended)) }
DWORD magnitude_validate_private_content(const WCHAR *path) { WITH_EXTENDED_PATH(validate_private_content(extended)) }
DWORD magnitude_inspect_application_endpoint(const WCHAR *path, WCHAR endpoint[128], BOOL *missing) {
  *missing = FALSE; endpoint[0] = 0; WITH_EXTENDED_PATH(inspect_application_endpoint(extended, endpoint, missing))
}
DWORD magnitude_open_private_lock_detail(const WCHAR *path, HANDLE *file, HANDLE *directory,
    WCHAR *detail, size_t detail_capacity) {
  *file = INVALID_HANDLE_VALUE; *directory = INVALID_HANDLE_VALUE;
  if (detail && detail_capacity) detail[0] = 0;
  WCHAR *extended = NULL;
  DWORD error = extended_path(path, &extended);
  if (error) {
    set_detail_with_path(detail, detail_capacity, L"resolve lock path failed", NULL, path);
    return error;
  }
  error = open_private_lock(extended, file, directory, detail, detail_capacity);
  free(extended);
  return error;
}
DWORD magnitude_open_private_lock(const WCHAR *path, HANDLE *file, HANDLE *directory) {
  return magnitude_open_private_lock_detail(path, file, directory, NULL, 0);
}
#undef WITH_EXTENDED_PATH
