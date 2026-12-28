/// The Hugging Face token ACN configured and the Hub client that presents it.
#[derive(Clone)]
pub(crate) struct HubCredential {
    pub(crate) client: hf_hub::HFClient,
    pub(crate) token: String,
}

pub(crate) fn revision_metadata_url(
    endpoint: &str,
    repository: &str,
    revision: &str,
) -> Result<reqwest::Url, String> {
    let mut url = reqwest::Url::parse(endpoint).map_err(|error| error.to_string())?;
    {
        let mut segments = url
            .path_segments_mut()
            .map_err(|()| "invalid Hugging Face endpoint".to_owned())?;
        segments.pop_if_empty().push("api").push("models");
        for segment in repository.split('/') {
            segments.push(segment);
        }
        segments.push("revision").push(revision);
    }
    Ok(url)
}

pub(crate) fn require_requested_revision(
    requested: &str,
    resolved: Option<&str>,
) -> Result<(), String> {
    match resolved {
        Some(resolved) if resolved == requested => Ok(()),
        Some(resolved) => Err(format!(
            "Hugging Face resolved requested revision {requested} as {resolved}",
        )),
        None => Err("Hugging Face metadata did not include a resolved revision".to_owned()),
    }
}

pub(crate) const PROXY_AUTH_REQUIRED_MESSAGE: &str =
    "proxy authentication required (HTTP 407): check your system proxy credentials or HTTP_PROXY / HTTPS_PROXY settings";

pub(crate) const HUB_ERROR_CODE_HEADER: &str = "x-error-code";
pub(crate) const HUB_ERROR_MESSAGE_HEADER: &str = "x-error-message";
const GATED_REPO_ERROR_CODE: &str = "GatedRepo";

/// Classification of an HTTP 401 or 403 refusal from Hugging Face.
///
/// Hugging Face marks gated repositories with `X-Error-Code: GatedRepo` (HTTP 401 anonymously,
/// HTTP 403 when a signed-in account has not accepted the repository's terms or been approved),
/// and refuses private repositories' files with HTTP 401 anonymously. Any other HTTP 403 (such as
/// a regional restriction carrying `x-error-message: This model is not available in your region.`)
/// is a non-gated refusal whose reason should be surfaced instead of prompting to sign in or
/// accept terms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum HubAccessRefusal {
    /// No valid Hugging Face account was presented (HTTP 401, or a `GatedRepo` HTTP 403 without a
    /// token).
    SignInRequired,
    /// A signed-in Hugging Face account was presented to a gated repository
    /// (`X-Error-Code: GatedRepo`) whose terms it has not accepted or whose access has not been
    /// granted.
    TermsRequired,
    /// A non-gated HTTP 403 refusal, carrying the Hub's trimmed `x-error-message` (or JSON
    /// `"error"` message) when present.
    Forbidden { reason: Option<String> },
}

pub(crate) fn classify_hub_access_refusal(
    status: reqwest::StatusCode,
    error_code: Option<&str>,
    error_message: Option<&str>,
    credentialed: bool,
) -> Option<HubAccessRefusal> {
    match status {
        reqwest::StatusCode::UNAUTHORIZED => Some(HubAccessRefusal::SignInRequired),
        reqwest::StatusCode::FORBIDDEN => {
            let gated = error_code
                .is_some_and(|code| code.trim().eq_ignore_ascii_case(GATED_REPO_ERROR_CODE));
            if gated {
                Some(if credentialed {
                    HubAccessRefusal::TermsRequired
                } else {
                    HubAccessRefusal::SignInRequired
                })
            } else {
                let reason = error_message
                    .map(str::trim)
                    .filter(|message| !message.is_empty())
                    .map(ToOwned::to_owned);
                Some(HubAccessRefusal::Forbidden { reason })
            }
        }
        _ => None,
    }
}

pub(crate) fn classify_hub_response_refusal(
    response: &reqwest::Response,
    credentialed: bool,
) -> Option<HubAccessRefusal> {
    let headers = response.headers();
    let error_code = headers
        .get(HUB_ERROR_CODE_HEADER)
        .and_then(|value| value.to_str().ok());
    let error_message = headers
        .get(HUB_ERROR_MESSAGE_HEADER)
        .and_then(|value| value.to_str().ok());
    classify_hub_access_refusal(response.status(), error_code, error_message, credentialed)
}

pub(crate) fn hub_forbidden_message(reason: Option<&str>) -> String {
    reason
        .map(str::trim)
        .filter(|message| !message.is_empty())
        .map_or_else(
            || "Hugging Face refused access to this model (HTTP 403).".to_owned(),
            ToOwned::to_owned,
        )
}

/// An error with every cause beneath it, so a log names what failed under a transport's summary.
pub(crate) fn error_chain(error: &(dyn std::error::Error + 'static)) -> String {
    let mut message = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        message.push_str(": ");
        message.push_str(&cause.to_string());
        source = cause.source();
    }
    message
}

/// True when any error in `error`'s cause chain reports HTTP 407 Proxy Authentication Required
/// (including `hyper_util`'s `tunnel error: proxy authorization required`).
pub(crate) fn is_proxy_auth_error(error: &(dyn std::error::Error + 'static)) -> bool {
    let mut current: Option<&dyn std::error::Error> = Some(error);
    while let Some(cause) = current {
        let text = cause.to_string().to_ascii_lowercase();
        if text.contains("proxy authorization required")
            || text.contains("proxy authentication required")
            || text.contains("407 proxy")
        {
            return true;
        }
        current = cause.source();
    }
    false
}

/// True when a `reqwest::Error` represents HTTP 407 Proxy Authentication Required (either directly
/// on an HTTP proxy response or on an HTTPS CONNECT tunnel).
pub(crate) fn is_proxy_auth_reqwest_error(error: &reqwest::Error) -> bool {
    error.status() == Some(reqwest::StatusCode::PROXY_AUTHENTICATION_REQUIRED)
        || is_proxy_auth_error(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct TestError {
        message: &'static str,
        source: Option<Box<TestError>>,
    }

    impl std::fmt::Display for TestError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(self.message)
        }
    }

    impl std::error::Error for TestError {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            self.source.as_deref().map(|err| err as &(dyn std::error::Error + 'static))
        }
    }

    #[test]
    fn metadata_url_addresses_the_immutable_revision() {
        let revision = "a".repeat(40);
        let url = revision_metadata_url("https://huggingface.co/", "owner/repository", &revision)
            .unwrap();
        assert_eq!(
            url.as_str(),
            format!("https://huggingface.co/api/models/owner/repository/revision/{revision}"),
        );
    }

    #[test]
    fn resolved_revision_must_equal_the_requested_revision() {
        let requested = "a".repeat(40);
        assert!(require_requested_revision(&requested, Some(&requested)).is_ok());
        assert!(require_requested_revision(&requested, Some(&"b".repeat(40))).is_err());
        assert!(require_requested_revision(&requested, None).is_err());
    }

    #[test]
    fn detects_proxy_auth_required_across_nested_error_chains() {
        let tunnel_407 = TestError {
            message: "error sending request for url (https://huggingface.co/api/models)",
            source: Some(Box::new(TestError {
                message: "client error (Connect)",
                source: Some(Box::new(TestError {
                    message: "tunnel error: proxy authorization required",
                    source: None,
                })),
            })),
        };
        assert!(is_proxy_auth_error(&tunnel_407));
        assert!(error_chain(&tunnel_407).contains("tunnel error: proxy authorization required"));

        let generic_connect = TestError {
            message: "client error (Connect)",
            source: Some(Box::new(TestError {
                message: "connection refused",
                source: None,
            })),
        };
        assert!(!is_proxy_auth_error(&generic_connect));
    }

    #[test]
    fn classifies_hub_access_refusals_by_status_and_gated_error_code() {
        // 401 always requires sign-in (anonymous gated repo or private repo).
        assert_eq!(
            classify_hub_access_refusal(
                reqwest::StatusCode::UNAUTHORIZED,
                Some("GatedRepo"),
                None,
                false,
            ),
            Some(HubAccessRefusal::SignInRequired)
        );
        assert_eq!(
            classify_hub_access_refusal(reqwest::StatusCode::UNAUTHORIZED, None, None, false),
            Some(HubAccessRefusal::SignInRequired)
        );

        // 403 + X-Error-Code: GatedRepo asks for terms with a token, sign-in without one.
        assert_eq!(
            classify_hub_access_refusal(
                reqwest::StatusCode::FORBIDDEN,
                Some("GatedRepo"),
                Some("Access to model is restricted."),
                true,
            ),
            Some(HubAccessRefusal::TermsRequired)
        );
        assert_eq!(
            classify_hub_access_refusal(
                reqwest::StatusCode::FORBIDDEN,
                Some(" gatedrepo "),
                None,
                false,
            ),
            Some(HubAccessRefusal::SignInRequired)
        );

        // 403 without GatedRepo (e.g. regional block) surfaces the Hub refusal message,
        // never sign-in or terms, whether or not a token was presented.
        for credentialed in [false, true] {
            assert_eq!(
                classify_hub_access_refusal(
                    reqwest::StatusCode::FORBIDDEN,
                    None,
                    Some("This model is not available in your region."),
                    credentialed,
                ),
                Some(HubAccessRefusal::Forbidden {
                    reason: Some("This model is not available in your region.".to_owned()),
                })
            );
            assert_eq!(
                classify_hub_access_refusal(
                    reqwest::StatusCode::FORBIDDEN,
                    Some("RegionBlocked"),
                    Some("  This model is not available in your region.  "),
                    credentialed,
                ),
                Some(HubAccessRefusal::Forbidden {
                    reason: Some("This model is not available in your region.".to_owned()),
                })
            );
            assert_eq!(
                classify_hub_access_refusal(
                    reqwest::StatusCode::FORBIDDEN,
                    None,
                    None,
                    credentialed,
                ),
                Some(HubAccessRefusal::Forbidden { reason: None })
            );
            assert_eq!(
                classify_hub_access_refusal(
                    reqwest::StatusCode::FORBIDDEN,
                    None,
                    Some("   "),
                    credentialed,
                ),
                Some(HubAccessRefusal::Forbidden { reason: None })
            );
        }

        // Non-401/403 statuses are not access refusals.
        assert_eq!(
            classify_hub_access_refusal(reqwest::StatusCode::NOT_FOUND, None, None, false),
            None
        );
        assert_eq!(
            classify_hub_access_refusal(reqwest::StatusCode::OK, None, None, false),
            None
        );

        assert_eq!(
            hub_forbidden_message(Some("This model is not available in your region.")),
            "This model is not available in your region."
        );
        assert_eq!(
            hub_forbidden_message(None),
            "Hugging Face refused access to this model (HTTP 403)."
        );
        assert_eq!(
            hub_forbidden_message(Some("  ")),
            "Hugging Face refused access to this model (HTTP 403)."
        );
    }
}
