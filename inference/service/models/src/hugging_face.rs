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

pub(crate) fn hub_error_header<'a>(
    headers: &'a reqwest::header::HeaderMap,
    name: &str,
) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

pub(crate) fn is_gated_repo(error_code: Option<&str>) -> bool {
    error_code == Some("GatedRepo")
}

pub(crate) const PROXY_AUTH_REQUIRED_MESSAGE: &str =
    "proxy authentication required (HTTP 407): check your system proxy credentials or HTTP_PROXY / HTTPS_PROXY settings";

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
}
