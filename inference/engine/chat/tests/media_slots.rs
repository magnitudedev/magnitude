//! Out-of-band media slot tests for `ChatInput::render`, `ByteBpeTokenizer::encode_sequence_with_media`,
//! and `PreparedChat::prepare`: sentinel collision avoidance, placeholder restoration, `implicit_bos`,
//! and multi-turn boundary preservation.

use magnitude_chat::request::{
    AssistantTurn, ChatInput, Conversation, Entry, ImageInput, OutputFormat, Tools, UserPart,
};
use magnitude_chat::{
    BpeConfig, ByteBpeTokenizer, Normalization, PieceEncoding, PieceKind, PreparedChat,
    TemplateBundle, TemplateSelection, TemplateVariant, TokenId,
};
use serde_json::Map;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const PLACEHOLDER: &str = "<|vision_start|><|image_pad|><|vision_end|>";

fn synthetic_tokenizer(implicit_bos: bool) -> ByteBpeTokenizer {
    let mut alphabet: Vec<u8> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut codes: Vec<u32> = alphabet.iter().map(|&b| u32::from(b)).collect();
    let mut next = 256;
    for b in 0..=255 {
        if !alphabet.contains(&b) {
            alphabet.push(b);
            codes.push(next);
            next += 1;
        }
    }
    let mut pieces = vec![String::new(); 256];
    for (b, code) in alphabet.into_iter().zip(codes) {
        pieces[b as usize] = char::from_u32(code).unwrap().to_string();
    }
    let mut kinds = vec![PieceKind::Normal; 256];
    for special in [
        "<|bos|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
    ] {
        pieces.push(special.into());
        kinds.push(PieceKind::Control);
    }
    ByteBpeTokenizer::new(BpeConfig {
        artifact_identity: "test-artifact".into(),
        pieces,
        kinds,
        merges: Vec::new(),
        normalization: Normalization::None,
        splits: Vec::new(),
        encoding: PieceEncoding::ByteLevel,
        ignore_merges: false,
        implicit_bos: implicit_bos.then_some(TokenId(256)),
        stop_tokens: BTreeSet::from([TokenId(258)]),
        suppressed_tokens: BTreeSet::new(),
    })
    .unwrap()
}

fn chatml_bundle() -> TemplateBundle {
    TemplateBundle::new(
        vec![TemplateVariant {
            name: "default".into(),
            source: "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}".into(),
            provenance: "test".into(),
        }],
        "default".into(),
        BTreeMap::new(),
    )
    .unwrap()
}

fn dummy_image() -> ImageInput {
    ImageInput {
        media_type: "image/png".into(),
        bytes: Arc::from(&b"\x89PNG"[..]),
    }
}

fn chat_input(entries: Vec<Entry>) -> ChatInput {
    ChatInput {
        conversation: Conversation::new(None, entries).unwrap(),
        tools: Tools::none(),
        reasoning: Default::default(),
        output: OutputFormat::Text,
        template_arguments: Map::new(),
    }
}

#[test]
fn text_only_literal_vision_markers_emit_no_media_marker_or_slots() {
    let tokenizer = synthetic_tokenizer(false);
    let bundle = chatml_bundle();
    let input = chat_input(vec![Entry::User(vec![UserPart::Text(format!(
        "Explain this literal text briefly: {PLACEHOLDER}."
    ))])]);

    let rendered = input.render(0, Some(PLACEHOLDER)).unwrap();
    assert!(rendered.images.is_empty());
    assert!(rendered.request.media_marker.is_none());

    let prepared = PreparedChat::prepare(
        &bundle,
        &tokenizer,
        &rendered.request,
        &TemplateSelection::default(),
    )
    .unwrap();
    assert!(prepared.input().media_slots.is_empty());
    assert!(prepared.prompt().contains(PLACEHOLDER));
}

#[test]
fn mixed_images_with_literal_markers_and_sentinel_collision_avoidance() {
    for implicit_bos in [false, true] {
        let tokenizer = synthetic_tokenizer(implicit_bos);
        let bundle = chatml_bundle();
        let (vision_start, image_pad, vision_end) = (TokenId(259), TokenId(260), TokenId(261));

        // User text intentionally mentions BOTH literal vision markers AND the default sentinel!
        let input = chat_input(vec![Entry::User(vec![
            UserPart::Text(format!(
                "Before {PLACEHOLDER} and MAGNITUDE_MEDIA_MARKER_0 "
            )),
            UserPart::Image(dummy_image()),
            UserPart::Text(format!(" middle {PLACEHOLDER} ")),
            UserPart::Image(dummy_image()),
            UserPart::Text(format!(" after <|image_pad|> {PLACEHOLDER}")),
        ])]);

        let rendered = input.render(0, Some(PLACEHOLDER)).unwrap();
        assert_eq!(rendered.images.len(), 2);
        let marker = rendered
            .request
            .media_marker
            .as_ref()
            .expect("media_marker must be set when images are attached");
        assert_ne!(
            marker.sentinel, "MAGNITUDE_MEDIA_MARKER_0",
            "sentinel must avoid colliding with user text"
        );
        assert_eq!(marker.sentinel, "MAGNITUDE_MEDIA_MARKER_1");
        assert_eq!(marker.placeholder, PLACEHOLDER);

        let prepared = PreparedChat::prepare(
            &bundle,
            &tokenizer,
            &rendered.request,
            &TemplateSelection::default(),
        )
        .unwrap();

        // Restored prompt must never leak internal sentinel, and contains 5 total placeholders
        // (3 literal + 2 real images).
        assert!(
            !prepared.prompt().contains(&marker.sentinel),
            "internal sentinel leaked into PreparedChat::prompt(): {}",
            prepared.prompt()
        );
        assert_eq!(prepared.prompt().matches(PLACEHOLDER).count(), 5);

        // Exactly 2 media_slots (for the 2 real images), each holding [VISION_START, IMAGE_PAD, VISION_END].
        let slots = &prepared.input().media_slots;
        assert_eq!(slots.len(), 2);
        for slot in slots {
            assert_eq!(
                &prepared.input().tokens[slot.clone()],
                &[vision_start, image_pad, vision_end]
            );
        }

        // Token stream matches encoding the restored prompt directly, including implicit_bos!
        let direct = tokenizer.encode_sequence(prepared.prompt()).unwrap();
        assert_eq!(prepared.input().tokens, direct.tokens);
        if implicit_bos {
            assert_eq!(prepared.input().tokens[0], TokenId(256));
        }
    }
}

#[test]
fn multi_turn_boundaries_remain_exact_with_earlier_images() {
    for implicit_bos in [false, true] {
        let tokenizer = synthetic_tokenizer(implicit_bos);
        let bundle = chatml_bundle();

        let input = chat_input(vec![
            Entry::User(vec![
                UserPart::Text(format!("Turn 1 {PLACEHOLDER} ")),
                UserPart::Image(dummy_image()),
                UserPart::Text(" done".into()),
            ]),
            Entry::Assistant(AssistantTurn {
                reasoning: None,
                text: Some("Saw it.".into()),
                tool_calls: Vec::new(),
            }),
            Entry::User(vec![UserPart::Text("Turn 2 text".into())]),
        ]);

        let rendered = input.render(0, Some(PLACEHOLDER)).unwrap();
        let prepared = PreparedChat::prepare(
            &bundle,
            &tokenizer,
            &rendered.request,
            &TemplateSelection::default(),
        )
        .unwrap();

        let last_msg = prepared
            .last_message_boundary(&bundle, &rendered.request, &TemplateSelection::default())
            .expect("last_message_boundary must be found");
        let last_user = prepared
            .last_user_turn_boundary(&bundle, &rendered.request, &TemplateSelection::default())
            .expect("last_user_turn_boundary must be found");
        let next_turn = prepared
            .next_turn_boundary(&bundle, &rendered.request, &TemplateSelection::default())
            .expect("next_turn_boundary must be found");

        assert_eq!(last_msg, last_user);
        // Compare against a text-only request with the exact same restored prompt:
        // boundaries must land at the exact same token positions!
        let restored_input = chat_input(vec![
            Entry::User(vec![UserPart::Text(format!(
                "Turn 1 {PLACEHOLDER} {PLACEHOLDER} done"
            ))]),
            Entry::Assistant(AssistantTurn {
                reasoning: None,
                text: Some("Saw it.".into()),
                tool_calls: Vec::new(),
            }),
            Entry::User(vec![UserPart::Text("Turn 2 text".into())]),
        ]);
        let restored_rendered = restored_input.render(0, Some(PLACEHOLDER)).unwrap();
        let restored_prepared = PreparedChat::prepare(
            &bundle,
            &tokenizer,
            &restored_rendered.request,
            &TemplateSelection::default(),
        )
        .unwrap();

        assert_eq!(prepared.prompt(), restored_prepared.prompt());
        assert_eq!(prepared.input().tokens, restored_prepared.input().tokens);
        assert_eq!(
            last_msg,
            restored_prepared
                .last_message_boundary(
                    &bundle,
                    &restored_rendered.request,
                    &TemplateSelection::default()
                )
                .unwrap()
        );
        assert_eq!(
            next_turn,
            restored_prepared
                .next_turn_boundary(
                    &bundle,
                    &restored_rendered.request,
                    &TemplateSelection::default()
                )
                .unwrap()
        );
    }
}
