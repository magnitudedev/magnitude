#include <node_api.h>
#include <windows.h>
#include <winhttp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

typedef enum {
  PROXY_KIND_NONE = 0,
  PROXY_KIND_STATIC = 1,
  PROXY_KIND_PAC = 2,
  PROXY_KIND_WINHTTP_DEFAULT = 3
} proxy_kind;

typedef struct {
  napi_async_work work;
  napi_deferred deferred;
  WCHAR *probe_http_url;
  WCHAR *probe_https_url;
  proxy_kind kind;
  WCHAR *proxy;
  WCHAR *http_proxy;
  WCHAR *https_proxy;
  WCHAR *proxy_bypass;
} windows_proxy_work;

static WCHAR *dup_wide(const WCHAR *source) {
  if (!source || !source[0]) return NULL;
  size_t length = wcslen(source);
  WCHAR *copy = calloc(length + 1, sizeof(WCHAR));
  if (!copy) return NULL;
  memcpy(copy, source, (length + 1) * sizeof(WCHAR));
  return copy;
}

static WCHAR *read_wide_arg(napi_env env, napi_value value, size_t maximum) {
  size_t length = 0;
  if (napi_get_value_string_utf16(env, value, NULL, 0, &length) != napi_ok || !length || length > maximum) {
    return NULL;
  }
  WCHAR *text = calloc(length + 1, sizeof(WCHAR));
  if (!text) return NULL;
  if (napi_get_value_string_utf16(env, value, (char16_t *)text, length + 1, &length) != napi_ok) {
    free(text);
    return NULL;
  }
  for (size_t index = 0; index < length; ++index) {
    if (!text[index]) {
      free(text);
      return NULL;
    }
  }
  return text;
}

static void free_proxy_info(WINHTTP_PROXY_INFO *info) {
  if (info->lpszProxy) {
    GlobalFree(info->lpszProxy);
    info->lpszProxy = NULL;
  }
  if (info->lpszProxyBypass) {
    GlobalFree(info->lpszProxyBypass);
    info->lpszProxyBypass = NULL;
  }
}

static BOOL query_pac_for_url(
  HINTERNET session,
  const WCHAR *target_url,
  const WCHAR *auto_config_url,
  BOOL auto_detect,
  WCHAR **out_proxy,
  WCHAR **out_bypass
) {
  WINHTTP_PROXY_INFO info;
  BOOL resolved = FALSE;

  if (auto_config_url && auto_config_url[0]) {
    WINHTTP_AUTOPROXY_OPTIONS options;
    memset(&options, 0, sizeof(options));
    memset(&info, 0, sizeof(info));
    options.dwFlags = WINHTTP_AUTOPROXY_CONFIG_URL;
    options.lpszAutoConfigUrl = auto_config_url;
    options.fAutoLogonIfChallenged = TRUE;
    if (WinHttpGetProxyForUrl(session, target_url, &options, &info)) {
      resolved = TRUE;
      if (info.dwAccessType == WINHTTP_ACCESS_TYPE_NAMED_PROXY && info.lpszProxy && info.lpszProxy[0]) {
        *out_proxy = dup_wide(info.lpszProxy);
        if (out_bypass && !*out_bypass && info.lpszProxyBypass && info.lpszProxyBypass[0]) {
          *out_bypass = dup_wide(info.lpszProxyBypass);
        }
      }
      free_proxy_info(&info);
      return TRUE;
    }
    free_proxy_info(&info);
  }

  if (auto_detect) {
    WINHTTP_AUTOPROXY_OPTIONS options;
    memset(&options, 0, sizeof(options));
    memset(&info, 0, sizeof(info));
    options.dwFlags = WINHTTP_AUTOPROXY_AUTO_DETECT;
    options.dwAutoDetectFlags = WINHTTP_AUTO_DETECT_TYPE_DHCP | WINHTTP_AUTO_DETECT_TYPE_DNS_A;
    options.fAutoLogonIfChallenged = TRUE;
    if (WinHttpGetProxyForUrl(session, target_url, &options, &info)) {
      resolved = TRUE;
      if (info.dwAccessType == WINHTTP_ACCESS_TYPE_NAMED_PROXY && info.lpszProxy && info.lpszProxy[0]) {
        *out_proxy = dup_wide(info.lpszProxy);
        if (out_bypass && !*out_bypass && info.lpszProxyBypass && info.lpszProxyBypass[0]) {
          *out_bypass = dup_wide(info.lpszProxyBypass);
        }
      }
      free_proxy_info(&info);
    } else {
      free_proxy_info(&info);
    }
  }

  return resolved;
}

static void execute_proxy_resolution(napi_env env, void *data) {
  (void)env;
  windows_proxy_work *state = (windows_proxy_work *)data;
  WINHTTP_CURRENT_USER_IE_PROXY_CONFIG ie;
  memset(&ie, 0, sizeof(ie));
  BOOL ie_ok = WinHttpGetIEProxyConfigForCurrentUser(&ie);
  BOOL ie_evaluated_pac = FALSE;

  if (ie_ok) {
    if (ie.lpszProxy && ie.lpszProxy[0]) {
      state->proxy = dup_wide(ie.lpszProxy);
      if (state->proxy) {
        state->kind = PROXY_KIND_STATIC;
        state->proxy_bypass = dup_wide(ie.lpszProxyBypass);
      }
    } else if ((ie.lpszAutoConfigUrl && ie.lpszAutoConfigUrl[0]) || ie.fAutoDetect) {
      HINTERNET session = WinHttpOpen(
        L"Magnitude",
        WINHTTP_ACCESS_TYPE_NO_PROXY,
        WINHTTP_NO_PROXY_NAME,
        WINHTTP_NO_PROXY_BYPASS,
        0
      );
      if (session) {
        WinHttpSetTimeouts(session, 2000, 2000, 2000, 2000);
        WCHAR *pac_bypass = NULL;
        BOOL https_ok = query_pac_for_url(
          session,
          state->probe_https_url,
          ie.lpszAutoConfigUrl,
          ie.fAutoDetect,
          &state->https_proxy,
          &pac_bypass
        );
        /* Only probe the HTTP URL if PAC/WPAD succeeded on HTTPS; avoids doubling timeout when WPAD is absent. */
        BOOL http_ok = https_ok
          ? query_pac_for_url(
              session,
              state->probe_http_url,
              ie.lpszAutoConfigUrl,
              ie.fAutoDetect,
              &state->http_proxy,
              &pac_bypass
            )
          : FALSE;
        ie_evaluated_pac = https_ok || http_ok;
        if (state->https_proxy || state->http_proxy) {
          state->kind = PROXY_KIND_PAC;
          state->proxy_bypass = pac_bypass ? pac_bypass : dup_wide(ie.lpszProxyBypass);
        } else {
          free(pac_bypass);
        }
        WinHttpCloseHandle(session);
      }
    }
    if (ie.lpszAutoConfigUrl) GlobalFree(ie.lpszAutoConfigUrl);
    if (ie.lpszProxy) GlobalFree(ie.lpszProxy);
    if (ie.lpszProxyBypass) GlobalFree(ie.lpszProxyBypass);
  }

  /* Fallback for Session 0 services or machine-wide `netsh winhttp set proxy` configuration. */
  if (state->kind == PROXY_KIND_NONE && !ie_evaluated_pac) {
    WINHTTP_PROXY_INFO def_info;
    memset(&def_info, 0, sizeof(def_info));
    if (WinHttpGetDefaultProxyConfiguration(&def_info)) {
      if (def_info.dwAccessType == WINHTTP_ACCESS_TYPE_NAMED_PROXY && def_info.lpszProxy && def_info.lpszProxy[0]) {
        state->proxy = dup_wide(def_info.lpszProxy);
        if (state->proxy) {
          state->kind = PROXY_KIND_WINHTTP_DEFAULT;
          state->proxy_bypass = dup_wide(def_info.lpszProxyBypass);
        }
      }
      free_proxy_info(&def_info);
    }
  }
}

static void set_optional_wide_property(napi_env env, napi_value object, const char *name, const WCHAR *wide) {
  if (!wide || !wide[0]) return;
  napi_value value;
  if (napi_create_string_utf16(env, (const char16_t *)wide, NAPI_AUTO_LENGTH, &value) == napi_ok) {
    napi_set_named_property(env, object, name, value);
  }
}

static void complete_proxy_resolution(napi_env env, napi_status status, void *data) {
  windows_proxy_work *state = (windows_proxy_work *)data;
  napi_value result = NULL;

  if (status == napi_ok && state->kind != PROXY_KIND_NONE) {
    if (napi_create_object(env, &result) == napi_ok) {
      const char *kind_str = state->kind == PROXY_KIND_STATIC
        ? "static"
        : state->kind == PROXY_KIND_PAC
          ? "pac"
          : "winhttp-default";
      napi_value kind_value;
      if (napi_create_string_utf8(env, kind_str, NAPI_AUTO_LENGTH, &kind_value) == napi_ok) {
        napi_set_named_property(env, result, "kind", kind_value);
      }
      set_optional_wide_property(env, result, "proxy", state->proxy);
      set_optional_wide_property(env, result, "httpProxy", state->http_proxy);
      set_optional_wide_property(env, result, "httpsProxy", state->https_proxy);
      set_optional_wide_property(env, result, "proxyBypass", state->proxy_bypass);
    } else {
      result = NULL;
    }
  }

  if (!result) {
    napi_get_null(env, &result);
  }
  napi_resolve_deferred(env, state->deferred, result);
  napi_delete_async_work(env, state->work);
  free(state->probe_http_url);
  free(state->probe_https_url);
  free(state->proxy);
  free(state->http_proxy);
  free(state->https_proxy);
  free(state->proxy_bypass);
  free(state);
}

static napi_value resolve_windows_system_proxy(napi_env env, napi_callback_info info) {
  napi_value args[2], result, name;
  size_t argc = 2;
  if (napi_get_cb_info(env, info, &argc, args, NULL, NULL) != napi_ok || argc != 2) {
    napi_throw_error(env, NULL, "Expected HTTP and HTTPS probe URLs");
    return NULL;
  }
  windows_proxy_work *state = calloc(1, sizeof(*state));
  if (!state) {
    napi_throw_error(env, NULL, "Cannot allocate Windows proxy lookup");
    return NULL;
  }
  state->probe_http_url = read_wide_arg(env, args[0], 2048);
  state->probe_https_url = read_wide_arg(env, args[1], 2048);
  if (!state->probe_http_url || !state->probe_https_url) goto failure;
  if (napi_create_promise(env, &state->deferred, &result) != napi_ok ||
      napi_create_string_utf8(env, "Windows system proxy resolution", NAPI_AUTO_LENGTH, &name) != napi_ok ||
      napi_create_async_work(env, NULL, name, execute_proxy_resolution, complete_proxy_resolution, state, &state->work) != napi_ok) {
    goto failure;
  }
  if (napi_queue_async_work(env, state->work) != napi_ok) {
    napi_delete_async_work(env, state->work);
    goto failure;
  }
  return result;
failure:
  free(state->probe_http_url);
  free(state->probe_https_url);
  free(state);
  napi_throw_error(env, NULL, "Cannot start Windows system proxy lookup");
  return NULL;
}

void magnitude_register_windows_proxy(napi_env env, napi_value exports) {
  napi_property_descriptor method = {
    "resolveWindowsSystemProxy",
    NULL,
    resolve_windows_system_proxy,
    NULL,
    NULL,
    NULL,
    napi_default,
    NULL
  };
  napi_define_properties(env, exports, 1, &method);
}
