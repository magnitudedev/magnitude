#ifndef MAGNITUDE_WINDOWS_SECURITY_H
#define MAGNITUDE_WINDOWS_SECURITY_H
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <windows.h>
/* An absolute path in extended-length form: \\?\C:\... for a drive, \\?\UNC\server\share\... for a share, and a path
 * already in \\?\ or \\.\ form kept as it is. Every function below opens its path in this form, so a profile deeper
 * than MAX_PATH works without LongPathsEnabled. Caller frees `extended`. */
DWORD magnitude_extended_from_full(const WCHAR *full, WCHAR **extended);
/* Caller releases descriptors with LocalFree.
 * Filesystem private descriptors grant full control to the current user plus trusted Windows OS principals
 * (SYSTEM and BUILTIN\Administrators) with a protected DACL so AV filter drivers and OS services can inspect
 * renames while non-privileged local users remain excluded. */
DWORD magnitude_private_descriptor(BOOL directory, PSECURITY_DESCRIPTOR *descriptor);
/* Named pipe IPC descriptor: protected current-user-only DACL. */
DWORD magnitude_private_pipe_descriptor(PSECURITY_DESCRIPTOR *descriptor);
/* Returns retained non-inheritable handles; the directory cannot be deleted while owned. */
DWORD magnitude_open_private_lock(const WCHAR *path, HANDLE *file, HANDLE *directory);
/* Same as magnitude_open_private_lock, writing a diagnostic reason and path on failure if detail is non-NULL. */
DWORD magnitude_open_private_lock_detail(const WCHAR *path, HANDLE *file, HANDLE *directory,
  WCHAR *detail, size_t detail_capacity);
/* Validates an already retained directory without creating or repairing permissions. */
DWORD magnitude_validate_private_directory(HANDLE directory);
/* Same as magnitude_validate_private_directory, writing a diagnostic reason on failure if detail is non-NULL. */
DWORD magnitude_validate_private_directory_detail(HANDLE directory, WCHAR *detail, size_t detail_capacity);
/* Validates an already retained directory and upgrades a legacy current-user-only protected DACL
 * on the handle to include SYSTEM and BUILTIN\Administrators. Broad or inherited ACLs are rejected untouched. */
DWORD magnitude_upgrade_private_directory(HANDLE directory);
/* Same as magnitude_upgrade_private_directory, writing a diagnostic reason on failure if detail is non-NULL. */
DWORD magnitude_upgrade_private_directory_detail(HANDLE directory, WCHAR *detail, size_t detail_capacity);
/* Update material is created with explicit current-user ownership and a protected private ACL. */
DWORD magnitude_prepare_private_directory(const WCHAR *path);
/* Under exclusive application/update admission, preserve and retire only a known inherited cache. */
DWORD magnitude_recover_update_directory(const WCHAR *path, BOOL *retired);
DWORD magnitude_create_private_content(const WCHAR *path);
DWORD magnitude_validate_private_content(const WCHAR *path);
DWORD magnitude_directory_endpoint(HANDLE directory, WCHAR endpoint[128]);
/* Missing is only reported by the initial directory open; unsupported identity is an error. */
DWORD magnitude_inspect_application_endpoint(const WCHAR *path, WCHAR endpoint[128], BOOL *missing);
#endif
