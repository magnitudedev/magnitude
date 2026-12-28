#include "windows-security.h"
#include <aclapi.h>
#include <sddl.h>
#include <stdio.h>
#include <stdlib.h>
#include <wchar.h>

static void require(BOOL condition, const char *message) {
  if (!condition) { fprintf(stderr, "%s (Windows error %lu)\n", message, GetLastError()); ExitProcess(1); }
}
static void acl(WCHAR *path, PSECURITY_DESCRIPTOR descriptor, BOOL protected) {
  PACL dacl; BOOL present, defaulted;
  require(GetSecurityDescriptorDacl(descriptor, &present, &dacl, &defaulted) && present, "extract fixture ACL");
  DWORD error = SetNamedSecurityInfoW(path, SE_FILE_OBJECT,
    DACL_SECURITY_INFORMATION | (protected ? PROTECTED_DACL_SECURITY_INFORMATION : UNPROTECTED_DACL_SECURITY_INFORMATION),
    NULL, NULL, dacl, NULL);
  SetLastError(error); require(error == ERROR_SUCCESS, "install fixture ACL");
}
static void require_acl_principals(const WCHAR *path, BOOL directory, BOOL expect_protected,
    BOOL expect_system, BOOL expect_admins, const char *message) {
  HANDLE handle = CreateFileW(path, READ_CONTROL, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
    NULL, OPEN_EXISTING, (directory ? FILE_FLAG_BACKUP_SEMANTICS : 0) | FILE_FLAG_OPEN_REPARSE_POINT, NULL);
  require(handle != INVALID_HANDLE_VALUE, message);
  PSID owner = NULL; PACL dacl = NULL; PSECURITY_DESCRIPTOR descriptor = NULL;
  require(GetSecurityInfo(handle, SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
    &owner, NULL, &dacl, NULL, &descriptor) == ERROR_SUCCESS, message);
  CloseHandle(handle);
  HANDLE token = NULL; DWORD bytes = 0;
  require(OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token), "open current token");
  GetTokenInformation(token, TokenUser, NULL, 0, &bytes);
  TOKEN_USER *user = malloc(bytes); require(user != NULL, "allocate token user");
  require(GetTokenInformation(token, TokenUser, user, bytes, &bytes), "read token user");
  CloseHandle(token);
  SECURITY_DESCRIPTOR_CONTROL control = 0; DWORD revision = 0;
  require(GetSecurityDescriptorControl(descriptor, &control, &revision), message);
  require((((control & SE_DACL_PROTECTED) != 0) == (expect_protected != FALSE)), message);
  require(owner && EqualSid(owner, user->User.Sid) && dacl && IsValidAcl(dacl), message);
  BOOL has_user = FALSE, has_system = FALSE, has_admins = FALSE;
  BYTE expected_flags = (BYTE)((expect_protected ? 0 : INHERITED_ACE) | (directory ? OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE : 0));
  for (DWORD index = 0; index < dacl->AceCount; ++index) {
    ACCESS_ALLOWED_ACE *ace = NULL;
    require(GetAce(dacl, index, (void **)&ace) && ace->Header.AceType == ACCESS_ALLOWED_ACE_TYPE &&
      ace->Header.AceFlags == expected_flags && ace->Mask == FILE_ALL_ACCESS, message);
    if (EqualSid(&ace->SidStart, user->User.Sid)) has_user = TRUE;
    else if (IsWellKnownSid(&ace->SidStart, WinLocalSystemSid)) has_system = TRUE;
    else if (IsWellKnownSid(&ace->SidStart, WinBuiltinAdministratorsSid)) has_admins = TRUE;
    else require(FALSE, message);
  }
  BOOL want_sy = expect_system && !IsWellKnownSid(user->User.Sid, WinLocalSystemSid);
  BOOL want_ba = expect_admins && !IsWellKnownSid(user->User.Sid, WinBuiltinAdministratorsSid);
  require(has_user && (has_system == (want_sy != FALSE)) && (has_admins == (want_ba != FALSE)), message);
  free(user); LocalFree(descriptor);
}
static void rejects_with_detail(const WCHAR *path, const WCHAR *expected_detail, const char *message) {
  HANDLE file, directory;
  WCHAR detail[512];
  DWORD error = magnitude_open_private_lock_detail(path, &file, &directory, detail, 512);
  require(error != ERROR_SUCCESS && file == INVALID_HANDLE_VALUE && directory == INVALID_HANDLE_VALUE, message);
  if (expected_detail) {
    require(detail[0] != 0 && wcsstr(detail, expected_detail) != NULL, message);
  }
}
static void extends(const WCHAR *full, const WCHAR *expected, const char *message) {
  WCHAR *extended = NULL;
  require(magnitude_extended_from_full(full, &extended) == ERROR_SUCCESS && !wcscmp(extended, expected), message);
  free(extended);
}
/* A profile deeper than MAX_PATH (the tester's 302 and 339 characters) owns its lock and private files without
 * LongPathsEnabled, which is off by default. */
static void long_profile(const WCHAR *cwd) {
  WCHAR deep[4096], lock[4096], updates[4096], key[4096];
  require(swprintf(deep, 4096, L"%ls\\long-profile", cwd) > 0, "long profile root");
  while (wcslen(deep) < 340) require(wcscat_s(deep, 4096, L"\\a-directory-name-to-pass-max-path") == 0, "deepen profile path");
  require(swprintf(lock, 4096, L"%ls\\application.lock", deep) > 0, "long lock path");
  require(swprintf(updates, 4096, L"%ls\\updates", deep) > 0, "long updates path");
  require(swprintf(key, 4096, L"%ls\\key.pem", updates) > 0, "long key path");
  WCHAR *extended = NULL; WCHAR full[4096];
  require(swprintf(full, 4096, L"\\\\?\\%ls", cwd) > 0 && magnitude_extended_from_full(full, &extended) == ERROR_SUCCESS, "extended cwd");
  WCHAR walk[4096]; wcscpy_s(walk, 4096, extended); free(extended);
  for (const WCHAR *rest = deep + wcslen(cwd); *rest; ) {
    const WCHAR *next = wcschr(rest + 1, L'\\');
    size_t segment = next ? (size_t)(next - rest) : wcslen(rest);
    wcsncat_s(walk, 4096, rest, segment);
    if (next) require(CreateDirectoryW(walk, NULL) || GetLastError() == ERROR_ALREADY_EXISTS, "create long profile parents");
    rest += segment;
  }
  HANDLE file, directory; WCHAR endpoint[128]; BOOL missing;
  require(magnitude_open_private_lock(lock, &file, &directory) == ERROR_SUCCESS, "own a lock past MAX_PATH");
  require(magnitude_inspect_application_endpoint(deep, endpoint, &missing) == ERROR_SUCCESS && !missing, "find the endpoint past MAX_PATH");
  CloseHandle(file); CloseHandle(directory);
  require(magnitude_prepare_private_directory(updates) == ERROR_SUCCESS, "private updates directory past MAX_PATH");
  require(magnitude_create_private_content(key) == ERROR_SUCCESS && magnitude_validate_private_content(key) == ERROR_SUCCESS, "private file past MAX_PATH");
}
int wmain(void) {
  WCHAR cwd[32768], directory_path[32768], lock_path[32768], moved[32768];
  DWORD length = GetCurrentDirectoryW(32768, cwd);
  require(length > 0 && length < 32000, "bounded fixture directory");
  extends(L"C:\\Users\\me\\AppData\\Local\\Magnitude", L"\\\\?\\C:\\Users\\me\\AppData\\Local\\Magnitude", "drive path gets the extended prefix");
  extends(L"\\\\server\\share\\Magnitude", L"\\\\?\\UNC\\server\\share\\Magnitude", "share path gets the extended UNC prefix");
  extends(L"\\\\?\\C:\\Magnitude", L"\\\\?\\C:\\Magnitude", "an extended path is kept");
  extends(L"\\\\.\\pipe\\magnitude", L"\\\\.\\pipe\\magnitude", "a device path is kept");
  long_profile(cwd);
  require(swprintf(directory_path, 32768, L"%ls\\private-state", cwd) > 0, "directory path");
  require(swprintf(lock_path, 32768, L"%ls\\application.lock", directory_path) > 0, "lock path");
  require(swprintf(moved, 32768, L"%ls\\renamed-state", cwd) > 0, "rename path");
  WCHAR endpoint[128], inspected[128], alias[32768]; BOOL missing;
  require(magnitude_inspect_application_endpoint(directory_path, inspected, &missing) == ERROR_SUCCESS && missing, "absent directory lookup");
  require(GetFileAttributesW(directory_path) == INVALID_FILE_ATTRIBUTES, "lookup does not create state");
  HANDLE file, directory;
  require(magnitude_open_private_lock(lock_path, &file, &directory) == ERROR_SUCCESS, "create protected directory and file");
  require(magnitude_directory_endpoint(directory, endpoint) == ERROR_SUCCESS, "retained directory endpoint");
  require(magnitude_inspect_application_endpoint(directory_path, inspected, &missing) == ERROR_SUCCESS && !missing && !wcscmp(endpoint, inspected), "owner and observer agree");
  require(swprintf(alias, 32768, L"\\\\?\\%ls", directory_path) > 0, "extended directory alias");
  require(magnitude_inspect_application_endpoint(alias, inspected, &missing) == ERROR_SUCCESS && !missing && !wcscmp(endpoint, inspected), "extended path has the same endpoint");
  CloseHandle(file);
  require(!MoveFileW(directory_path, moved), "retained directory prevents replacement");
  require(GetLastError() == ERROR_SHARING_VIOLATION, "retained directory rejects rename through sharing enforcement");
  CloseHandle(directory);
  require(MoveFileW(directory_path, moved), "released directory can be renamed");
  require(MoveFileW(moved, directory_path), "restore released fixture directory");

  PSECURITY_DESCRIPTOR private_file = NULL, private_directory = NULL, everyone = NULL;
  require(magnitude_private_descriptor(FALSE, &private_file) == ERROR_SUCCESS, "private file descriptor");
  require(magnitude_private_descriptor(TRUE, &private_directory) == ERROR_SUCCESS, "private directory descriptor");
  require(ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:P(A;;FA;;;WD)", SDDL_REVISION_1, &everyone, NULL), "broad fixture descriptor");

  WCHAR update_directory[32768], update_file[32768], update_link[32768];
  require(swprintf(update_directory, 32768, L"%ls\\updates", cwd) > 0, "update directory path");
  require(swprintf(update_file, 32768, L"%ls\\key.pem", update_directory) > 0, "update key path");
  require(swprintf(update_link, 32768, L"%ls\\key-link.pem", update_directory) > 0, "update link path");
  require(magnitude_prepare_private_directory(update_directory) == ERROR_SUCCESS, "create private updates directory");
  require_acl_principals(update_directory, TRUE, TRUE, TRUE, TRUE, "private directory grants user, SYSTEM, and Administrators");
  require(magnitude_prepare_private_directory(update_directory) == ERROR_SUCCESS, "reuse private updates directory");
  require(magnitude_create_private_content(update_file) == ERROR_SUCCESS, "create private key before writing content");
  require_acl_principals(update_file, FALSE, TRUE, TRUE, TRUE, "private file grants user, SYSTEM, and Administrators");
  require(magnitude_create_private_content(update_file) != ERROR_SUCCESS, "refuse to overwrite existing key");
  require(magnitude_validate_private_content(update_file) == ERROR_SUCCESS, "accept explicit private key with trusted OS principals");
  require(CreateHardLinkW(update_link, update_file, NULL), "create hard link fixture");
  require(magnitude_validate_private_content(update_file) != ERROR_SUCCESS, "reject linked key");
  require(DeleteFileW(update_link), "remove hard link fixture");
  acl(update_file, everyone, TRUE);
  require(magnitude_validate_private_content(update_file) != ERROR_SUCCESS, "reject broad key permissions");
  acl(update_file, private_file, TRUE);
  require(magnitude_validate_private_content(update_file) == ERROR_SUCCESS, "accept explicit private key");
  require(magnitude_validate_private_content(update_directory) != ERROR_SUCCESS, "reject directory as key");
  acl(update_directory, everyone, TRUE);
  require(magnitude_prepare_private_directory(update_directory) != ERROR_SUCCESS, "refuse to repair broad updates directory");
  acl(update_directory, private_directory, TRUE);
  require(DeleteFileW(update_file) && RemoveDirectoryW(update_directory), "clean update permissions fixture");

  BOOL retired = TRUE;
  require(magnitude_recover_update_directory(update_directory, &retired) == ERROR_SUCCESS && !retired, "fresh update directory needs no recovery");
  require(magnitude_recover_update_directory(update_directory, &retired) == ERROR_SUCCESS && !retired, "private update directory needs no recovery");
  acl(update_directory, everyone, TRUE);
  require(magnitude_recover_update_directory(update_directory, &retired) != ERROR_SUCCESS && !retired, "recovery refuses broad ACLs");
  acl(update_directory, private_directory, TRUE);
  require(RemoveDirectoryW(update_directory), "remove private fixture");
  /* Model the user-owned cache independently of the runner's temporary ACL and
   * elevated-token default owner. The child still inherits its actual ACL. */
  WCHAR cache_parent[32768];
  require(swprintf(cache_parent, 32768, L"%ls\\cache-parent", cwd) > 0, "cache parent path");
  require(magnitude_prepare_private_directory(cache_parent) == ERROR_SUCCESS, "create cache fixture parent");
  require(swprintf(update_directory, 32768, L"%ls\\updates", cache_parent) > 0, "inherited cache path");
  require(swprintf(update_file, 32768, L"%ls\\key.pem", update_directory) > 0, "unknown cache path");
  PSID cache_owner = NULL; BOOL owner_defaulted;
  SECURITY_DESCRIPTOR inherited_descriptor;
  require(GetSecurityDescriptorOwner(private_directory, &cache_owner, &owner_defaulted), "read fixture owner");
  WCHAR *cache_sid = NULL, cache_sddl[512]; PSECURITY_DESCRIPTOR cache_acl = NULL;
  require(ConvertSidToStringSidW(cache_owner, &cache_sid), "format cache owner");
  require(swprintf(cache_sddl, 512, L"D:P(A;OICI;FA;;;%ls)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)", cache_sid) > 0,
    "format known cache permissions");
  LocalFree(cache_sid);
  require(ConvertStringSecurityDescriptorToSecurityDescriptorW(cache_sddl, SDDL_REVISION_1, &cache_acl, NULL),
    "create known cache ACL");
  acl(cache_parent, cache_acl, TRUE);
  LocalFree(cache_acl);
  require(InitializeSecurityDescriptor(&inherited_descriptor, SECURITY_DESCRIPTOR_REVISION) &&
    SetSecurityDescriptorOwner(&inherited_descriptor, cache_owner, FALSE), "set inherited cache owner");
  SECURITY_ATTRIBUTES inherited_attributes = { sizeof(inherited_attributes), &inherited_descriptor, FALSE };
  require(CreateDirectoryW(update_directory, &inherited_attributes), "create inherited old cache");
  HANDLE unknown = CreateFileW(update_file, GENERIC_WRITE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
  require(unknown != INVALID_HANDLE_VALUE, "create unknown cache entry"); CloseHandle(unknown);
  require(magnitude_recover_update_directory(update_directory, &retired) != ERROR_SUCCESS && !retired, "unknown cache contents are preserved");
  require(GetFileAttributesW(update_file) != INVALID_FILE_ATTRIBUTES, "unknown file survives refusal");
  require(DeleteFileW(update_file), "remove unknown fixture");
  require(swprintf(update_file, 32768, L"%ls\\update.json", update_directory) > 0, "old record path");
  HANDLE record = CreateFileW(update_file, GENERIC_WRITE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
  require(record != INVALID_HANDLE_VALUE, "create old cache record"); CloseHandle(record);
  WCHAR outcome_file[4096], hold_file[4096];
  require(swprintf(outcome_file, 4096, L"%ls\\outcome.json", update_directory) > 0, "old outcome path");
  HANDLE outcome = CreateFileW(outcome_file, GENERIC_WRITE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
  require(outcome != INVALID_HANDLE_VALUE, "create old cache outcome"); CloseHandle(outcome);
  require(swprintf(hold_file, 4096, L"%ls\\unattended-hold.json", update_directory) > 0, "old hold path");
  HANDLE hold = CreateFileW(hold_file, GENERIC_WRITE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
  require(hold != INVALID_HANDLE_VALUE, "create old cache hold"); CloseHandle(hold);
  DWORD recovery_error = magnitude_recover_update_directory(update_directory, &retired);
  SetLastError(recovery_error);
  require(recovery_error == ERROR_SUCCESS && retired, "retire inherited cache");
  require(magnitude_prepare_private_directory(update_directory) == ERROR_SUCCESS, "replacement has private ACL");
  require(GetFileAttributesW(update_file) == INVALID_FILE_ATTRIBUTES, "old cache record cannot authorize installation");
  require(GetFileAttributesW(outcome_file) == INVALID_FILE_ATTRIBUTES, "old cache outcome retired with cache");
  require(GetFileAttributesW(hold_file) == INVALID_FILE_ATTRIBUTES, "old cache hold retired with cache");
  require(magnitude_recover_update_directory(update_directory, &retired) == ERROR_SUCCESS && !retired, "recovery is repeatable");
  require(RemoveDirectoryW(update_directory), "remove fresh cache");
  require(swprintf(update_link, 32768, L"%ls\\updates-retired-*", cache_parent) > 0, "retired directory pattern");
  WIN32_FIND_DATAW found;
  HANDLE search = FindFirstFileW(update_link, &found);
  require(search != INVALID_HANDLE_VALUE, "old cache retained separately");
  require(swprintf(update_directory, 32768, L"%ls\\%ls", cache_parent, found.cFileName) > 0, "retired path");
  FindClose(search);
  require(swprintf(update_file, 32768, L"%ls\\update.json", update_directory) > 0, "retired record path");
  require(swprintf(outcome_file, 4096, L"%ls\\outcome.json", update_directory) > 0, "retired outcome path");
  require(swprintf(hold_file, 4096, L"%ls\\unattended-hold.json", update_directory) > 0, "retired hold path");
  require(DeleteFileW(update_file) && DeleteFileW(outcome_file) && DeleteFileW(hold_file) && RemoveDirectoryW(update_directory),
    "old cache contents preserved for explicit cleanup");

  /* When running elevated, legacy updates/ directories created before explicit user-owner SDDLs carry
   * Owner=BUILTIN\Administrators with an inherited {user, SYSTEM, Administrators} DACL. Recovery must
   * retire them cleanly while strict prepare_private_directory still rejects non-user-owned protected dirs. */
  SID_IDENTIFIER_AUTHORITY nt_authority = SECURITY_NT_AUTHORITY;
  PSID admins_sid = NULL;
  BOOL is_elevated_admin = FALSE;
  if (AllocateAndInitializeSid(&nt_authority, 2, SECURITY_BUILTIN_DOMAIN_RID, DOMAIN_ALIAS_RID_ADMINS,
      0, 0, 0, 0, 0, 0, &admins_sid)) {
    if (CheckTokenMembership(NULL, admins_sid, &is_elevated_admin) && is_elevated_admin) {
      require(swprintf(update_directory, 32768, L"%ls\\updates", cache_parent) > 0, "admin inherited cache path");
      SECURITY_DESCRIPTOR admin_owner_sd;
      require(InitializeSecurityDescriptor(&admin_owner_sd, SECURITY_DESCRIPTOR_REVISION) &&
        SetSecurityDescriptorOwner(&admin_owner_sd, admins_sid, FALSE), "set admin inherited cache owner");
      SECURITY_ATTRIBUTES admin_owner_attr = { sizeof(admin_owner_attr), &admin_owner_sd, FALSE };
      require(CreateDirectoryW(update_directory, &admin_owner_attr), "create admin-owned inherited cache");
      require(swprintf(outcome_file, 4096, L"%ls\\outcome.json", update_directory) > 0, "admin cache outcome path");
      HANDLE admin_rec = CreateFileW(outcome_file, GENERIC_WRITE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
      require(admin_rec != INVALID_HANDLE_VALUE, "create admin cache outcome"); CloseHandle(admin_rec);
      retired = FALSE;
      recovery_error = magnitude_recover_update_directory(update_directory, &retired);
      SetLastError(recovery_error);
      require(recovery_error == ERROR_SUCCESS && retired, "retire admin-owned inherited cache with outcome.json");
      require_acl_principals(update_directory, TRUE, TRUE, TRUE, TRUE, "replacement admin-recovered cache is user-owned and protected");
      require(RemoveDirectoryW(update_directory), "remove replacement admin-recovered cache");
      HANDLE admin_search = FindFirstFileW(update_link, &found);
      require(admin_search != INVALID_HANDLE_VALUE, "retired admin cache retained separately");
      require(swprintf(update_directory, 32768, L"%ls\\%ls", cache_parent, found.cFileName) > 0, "retired admin cache path");
      FindClose(admin_search);
      require(swprintf(outcome_file, 4096, L"%ls\\outcome.json", update_directory) > 0, "retired admin outcome path");
      require(DeleteFileW(outcome_file) && RemoveDirectoryW(update_directory), "clean retired admin cache");

      require(swprintf(update_directory, 32768, L"%ls\\admin-protected", cache_parent) > 0, "admin protected dir path");
      require(CreateDirectoryW(update_directory, &admin_owner_attr), "create admin protected dir");
      acl(update_directory, private_directory, TRUE);
      require(magnitude_prepare_private_directory(update_directory) != ERROR_SUCCESS,
        "strict private directory validation still rejects BUILTIN\\Administrators owner");
      WCHAR admin_lock_path[4096];
      require(swprintf(admin_lock_path, 4096, L"%ls\\application.lock", update_directory) > 0, "admin lock path");
      rejects_with_detail(admin_lock_path, L"owned by BUILTIN\\Administrators instead of current user",
        "lock rejection reports BUILTIN\\Administrators owner");
      require(RemoveDirectoryW(update_directory), "clean admin protected dir");
    }
    FreeSid(admins_sid);
  }
  require(RemoveDirectoryW(cache_parent), "remove cache fixture parent");

  acl(lock_path, everyone, TRUE);
  rejects_with_detail(lock_path, L"unexpected Everyone ACE in DACL", "reject broad file permissions");
  acl(lock_path, private_file, TRUE);
  acl(lock_path, private_file, FALSE);
  rejects_with_detail(lock_path, L"permissions are inherited (unprotected DACL)", "reject inherited file permissions");
  acl(lock_path, private_file, TRUE);
  require(SetNamedSecurityInfoW(lock_path, SE_FILE_OBJECT, DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
    NULL, NULL, NULL, NULL) == ERROR_SUCCESS, "install null file DACL");
  rejects_with_detail(lock_path, L"missing or invalid DACL", "reject null file DACL");
  acl(lock_path, private_file, TRUE);

  acl(directory_path, everyone, TRUE);
  rejects_with_detail(lock_path, L"unexpected Everyone ACE in DACL", "reject broad directory permissions even with a private file");
  require(magnitude_inspect_application_endpoint(directory_path, inspected, &missing) != ERROR_SUCCESS && !missing, "unsafe lookup is not absence");
  acl(directory_path, private_directory, TRUE);
  acl(directory_path, private_directory, FALSE);
  rejects_with_detail(lock_path, L"permissions are inherited (unprotected DACL)", "reject inherited directory permissions");
  acl(directory_path, private_directory, TRUE);
  require(magnitude_open_private_lock(lock_path, &file, &directory) == ERROR_SUCCESS, "accept restored exact private permissions");
  require(magnitude_directory_endpoint(directory, inspected) == ERROR_SUCCESS && !wcscmp(endpoint, inspected), "endpoint survives lock reacquisition");
  CloseHandle(file); CloseHandle(directory);

  /* Legacy current-user-only protected ACLs remain valid for read-only inspection and upgrade
   * in-place (propagating SYSTEM + Administrators to inherited children) when prepared or locked. */
  PSID user_sid = NULL; BOOL user_defaulted = FALSE; WCHAR *user_sid_text = NULL;
  require(GetSecurityDescriptorOwner(private_directory, &user_sid, &user_defaulted) && user_sid, "read current user SID");
  require(ConvertSidToStringSidW(user_sid, &user_sid_text), "format current user SID");
  WCHAR sddl_buf[512];
  PSECURITY_DESCRIPTOR legacy_dir = NULL, legacy_file = NULL, users_dir = NULL, no_user_dir = NULL, deny_dir = NULL, readonly_dir = NULL;
  require(swprintf(sddl_buf, 512, L"D:P(A;OICI;FA;;;%ls)", user_sid_text) > 0 &&
    ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl_buf, SDDL_REVISION_1, &legacy_dir, NULL), "legacy directory descriptor");
  require(swprintf(sddl_buf, 512, L"D:P(A;;FA;;;%ls)", user_sid_text) > 0 &&
    ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl_buf, SDDL_REVISION_1, &legacy_file, NULL), "legacy file descriptor");
  require(swprintf(sddl_buf, 512, L"D:P(A;OICI;FA;;;%ls)(A;OICI;FA;;;SY)(A;OICI;FA;;;BU)", user_sid_text) > 0 &&
    ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl_buf, SDDL_REVISION_1, &users_dir, NULL), "builtin-users descriptor");
  require(ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)", SDDL_REVISION_1, &no_user_dir, NULL),
    "missing-user descriptor");
  // Deny only FILE_ADD_FILE (0x2). FW also denies SYNCHRONIZE, so the directory would not open and its ACEs would not be checked.
  require(swprintf(sddl_buf, 512, L"D:P(D;OICI;0x2;;;WD)(A;OICI;FA;;;%ls)", user_sid_text) > 0 &&
    ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl_buf, SDDL_REVISION_1, &deny_dir, NULL), "deny-ace descriptor");
  require(swprintf(sddl_buf, 512, L"D:P(A;OICI;FR;;;%ls)(A;OICI;FA;;;SY)", user_sid_text) > 0 &&
    ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl_buf, SDDL_REVISION_1, &readonly_dir, NULL), "readonly-user descriptor");
  LocalFree(user_sid_text);

  WCHAR state_child[32768];
  require(swprintf(state_child, 32768, L"%ls\\models.json", directory_path) > 0, "state child path");
  acl(directory_path, legacy_dir, TRUE);
  acl(lock_path, legacy_file, TRUE);
  SECURITY_DESCRIPTOR child_owner_descriptor;
  require(InitializeSecurityDescriptor(&child_owner_descriptor, SECURITY_DESCRIPTOR_REVISION) &&
    SetSecurityDescriptorOwner(&child_owner_descriptor, user_sid, FALSE), "set state child owner");
  SECURITY_ATTRIBUTES child_owner_attributes = { sizeof(child_owner_attributes), &child_owner_descriptor, FALSE };
  HANDLE child_handle = CreateFileW(state_child, GENERIC_WRITE, 0, &child_owner_attributes, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
  require(child_handle != INVALID_HANDLE_VALUE, "create inherited state child");
  CloseHandle(child_handle);
  require_acl_principals(directory_path, TRUE, TRUE, FALSE, FALSE, "legacy directory starts current-user-only");
  require_acl_principals(state_child, FALSE, FALSE, FALSE, FALSE, "inherited child starts current-user-only");
  require(magnitude_validate_private_content(lock_path) == ERROR_SUCCESS, "read-only content validation accepts legacy user-only file");
  require(magnitude_inspect_application_endpoint(directory_path, inspected, &missing) == ERROR_SUCCESS && !missing && !wcscmp(endpoint, inspected),
    "read-only inspection accepts legacy user-only directory without mutating it");
  require_acl_principals(directory_path, TRUE, TRUE, FALSE, FALSE, "read-only inspection leaves legacy directory untouched");
  require(magnitude_open_private_lock(lock_path, &file, &directory) == ERROR_SUCCESS, "open lock upgrades legacy directory and lock");
  CloseHandle(file); CloseHandle(directory);
  require_acl_principals(directory_path, TRUE, TRUE, TRUE, TRUE, "upgraded directory grants user, SYSTEM, and Administrators");
  require_acl_principals(lock_path, FALSE, TRUE, TRUE, TRUE, "upgraded lock file grants user, SYSTEM, and Administrators");
  require_acl_principals(state_child, FALSE, FALSE, TRUE, TRUE, "upgraded directory propagates SYSTEM and Administrators to inherited children");
  require(DeleteFileW(state_child), "clean state child");

  acl(directory_path, legacy_dir, TRUE);
  require(magnitude_prepare_private_directory(directory_path) == ERROR_SUCCESS, "preparePrivateDirectory upgrades legacy directory");
  require_acl_principals(directory_path, TRUE, TRUE, TRUE, TRUE, "preparePrivateDirectory adds SYSTEM and Administrators");

  acl(directory_path, users_dir, TRUE);
  rejects_with_detail(lock_path, L"unexpected BUILTIN\\Users ACE in DACL", "reject protected directory granting BUILTIN\\Users");
  require(magnitude_prepare_private_directory(directory_path) != ERROR_SUCCESS, "refuse to repair directory granting BUILTIN\\Users");
  acl(directory_path, no_user_dir, TRUE);
  rejects_with_detail(lock_path, L"DACL does not grant access to current user", "reject directory missing current user");
  acl(directory_path, deny_dir, TRUE);
  rejects_with_detail(lock_path, L"unexpected deny or non-allow ACE in DACL", "reject directory with deny ACE");
  acl(directory_path, readonly_dir, TRUE);
  rejects_with_detail(lock_path, L"unexpected ACE access mask in DACL", "reject directory with partial user access");
  acl(directory_path, private_directory, TRUE);
  LocalFree(legacy_dir); LocalFree(legacy_file); LocalFree(users_dir); LocalFree(no_user_dir); LocalFree(deny_dir); LocalFree(readonly_dir);

  require(DeleteFileW(lock_path) && RemoveDirectoryW(directory_path), "clean fixture state");
  LocalFree(private_file); LocalFree(private_directory); LocalFree(everyone);
  puts("PASS private creation, retained directory, legacy upgrade, and broad/inherited/null ACL rejection");
  return 0;
}
