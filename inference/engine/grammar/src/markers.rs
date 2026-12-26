use crate::{
    constraint::RollbackGuard,
    lark,
    vocabulary::{allowed, binding, check, TokenTable},
    GrammarError, TokenId,
};
use llguidance::Matcher;
use std::collections::{BTreeMap, BTreeSet};

struct Spelling {
    token: TokenId,
    lead: Option<TokenId>,
}

#[derive(Default)]
pub(crate) struct Markers {
    texts: BTreeSet<Vec<u8>>,
    openings: BTreeMap<Vec<u8>, Vec<Spelling>>,
    bytes: Vec<Option<TokenId>>,
}

impl Markers {
    pub(crate) fn new(
        lark: &str,
        table: &dyn TokenTable,
        matcher: &Matcher,
        usable: &[u32],
    ) -> Result<Self, GrammarError> {
        let special = |token: TokenId| {
            table.is_special(token) && !table.stop_tokens().contains(&token) && allowed(usable, token)
        };
        let mut texts = BTreeSet::new();
        for literal in lark::literals(lark) {
            let tokens = table.encode(&literal).map_err(GrammarError::Binding)?;
            texts.extend(
                tokens
                    .into_iter()
                    .filter(|&token| special(token))
                    .filter_map(|token| table.bytes(token))
                    .filter(|text| text.len() > 1)
                    .map(<[u8]>::to_vec),
            );
        }
        let mut openings = texts
            .iter()
            .flat_map(|text| (1..text.len()).map(|end| (text[..end].to_vec(), Vec::new())))
            .collect::<BTreeMap<_, Vec<Spelling>>>();
        let Some(longest) = openings.keys().map(Vec::len).max() else {
            return Ok(Self::default());
        };
        let environment = matcher.tok_env().map_err(binding)?;
        let trie = environment.tok_trie();
        let last = openings
            .keys()
            .filter_map(|opening| opening.last().copied())
            .collect::<BTreeSet<_>>();
        for id in 0..table.len() {
            let token = TokenId(id as u32);
            let Some(text) = table.bytes(token) else {
                continue;
            };
            if !text.last().is_some_and(|byte| last.contains(byte))
                || table.is_special(token)
                || table.stop_tokens().contains(&token)
            {
                continue;
            }
            let Some(start) = (text.len().saturating_sub(longest)..text.len())
                .find(|&start| openings.contains_key(&text[start..]))
            else {
                continue;
            };
            let (before, opening) = text.split_at(start);
            let lead = match before {
                [] => None,
                _ => match trie.token_id(before) {
                    Some(lead) => Some(TokenId(lead)),
                    None => continue,
                },
            };
            if let Some(spellings) = openings.get_mut(opening) {
                spellings.push(Spelling { token, lead });
            }
        }
        openings.retain(|_, spellings| !spellings.is_empty());
        for spellings in openings.values_mut() {
            spellings.sort_by_key(|spelling| table.bytes(spelling.token).map(<[u8]>::len));
        }
        Ok(Self {
            texts,
            openings,
            bytes: (0..=u8::MAX)
                .map(|byte| trie.token_id(&[byte]).map(TokenId))
                .collect(),
        })
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        self.openings
            .values()
            .map(|spellings| spellings.len() * size_of::<Spelling>())
            .sum::<usize>()
            + self.bytes.len() * size_of::<Option<TokenId>>()
    }

    pub(crate) fn spelled(
        &self,
        matcher: &mut Matcher,
        admitted: impl Fn(TokenId) -> bool,
    ) -> Result<Vec<TokenId>, GrammarError> {
        let mut spelled = Vec::new();
        for (opening, spellings) in &self.openings {
            for spelling in spellings {
                if !admitted(spelling.token) || !spelling.lead.is_none_or(&admitted) {
                    continue;
                }
                if !self.completes(matcher, &[spelling.token.0], opening)? {
                    break;
                }
                spelled.push(spelling.token);
            }
        }
        Ok(spelled)
    }

    fn complete(&self, text: &[u8]) -> bool {
        self.texts.iter().any(|marker| text.starts_with(marker))
    }

    fn completes(
        &self,
        matcher: &mut Matcher,
        tokens: &[u32],
        opening: &[u8],
    ) -> Result<bool, GrammarError> {
        if self.complete(opening) {
            return Ok(true);
        }
        let mut guard = RollbackGuard::new(matcher);
        if !guard.consume(tokens)? || guard.matcher.is_accepting().map_err(binding)? {
            return Ok(false);
        }
        let forced = guard.matcher.compute_ff_bytes();
        check(guard.matcher)?;
        let opening = [opening, &forced].concat();
        if self.complete(&opening) {
            return Ok(true);
        }
        let following = self
            .texts
            .iter()
            .filter(|marker| marker.starts_with(&opening))
            .map(|marker| marker[opening.len()])
            .collect::<BTreeSet<_>>();
        let byte_token = |byte: u8| self.bytes[usize::from(byte)].map(|token| token.0);
        let Some(forced) = forced
            .iter()
            .map(|&byte| byte_token(byte))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(false);
        };
        let mut branches = Vec::new();
        for byte in (b' '..=u8::MAX).chain(0..b' ') {
            let Some(token) = byte_token(byte) else {
                if matches!(byte, 0xc0 | 0xc1 | 0xf5..) {
                    continue;
                }
                return Ok(false);
            };
            let path = [forced.as_slice(), &[token]].concat();
            if guard.matcher.validate_tokens(&path).map_err(binding)? < path.len() {
                continue;
            }
            if !following.contains(&byte) {
                return Ok(false);
            }
            branches.push((path, [opening.as_slice(), &[byte]].concat()));
        }
        for (path, opening) in &branches {
            if !self.completes(guard.matcher, path, opening)? {
                return Ok(false);
            }
        }
        Ok(!branches.is_empty())
    }
}
