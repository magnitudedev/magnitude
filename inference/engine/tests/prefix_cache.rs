//! Real-device qualification of the prefix cache: conversation turns resume
//! at the previous reply, rewritten replies at the previous prompt, arbitrary
//! request sequences at their deepest cached prefix, and requests with images
//! keep their image conditioning across eviction and cached resumption.
//!
//! `MAGNITUDE_TEST_GGUF=M.gguf MAGNITUDE_TEST_MMPROJ=P.gguf
//! [VISION_IMAGE=I.jpeg] cargo test --release -p magnitude-engine
//! --test prefix_cache -- --ignored --nocapture`. The model must accept
//! images through its projector; the image defaults to llama.cpp's
//! `test-1.jpeg`.

use magnitude_chat::{request::ImageInput, ByteBpeTokenizer, SpecialTokens};
use magnitude_engine::{
    build_native_domain,
    composition::{EngineConfiguration, ResolvedEngineConfiguration},
    host::HostArtifacts,
    options::{ModelMethod, ModelPolicy, PackageOptions, ProjectorSelection},
};
use magnitude_executor::{
    platform::{DeviceRequest, ReleaseRate},
    Demand, ExecutionPath, ExecutorDomain, Operation, Outcome, PhysicalDecision, RequestId,
    ReservedResources, StateBindings, TokenId, WorkKind,
};
use magnitude_family_contracts::{PreparedModelInput, TokenPlan};
use magnitude_generation::{
    EndOfGeneration, Generation, InputLayout, MethodChoice, Options, Sampling, Shaping,
};
use magnitude_scheduler::{
    owner::Owner,
    prefix_cache::{PrefixCacheCapacity, PrefixRetention, MIN_PREFIX_HIT},
    ServiceLimits,
};
use magnitude_state::KvCodec;
use owner_host::Host;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::Duration;

mod owner_host;

const CONTEXT: usize = 4096;

fn resolved(projector: bool) -> ResolvedEngineConfiguration {
    let variable = |name: &str| {
        PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("set {name}")))
    };
    EngineConfiguration {
        package: PackageOptions::single(
            variable("MAGNITUDE_TEST_GGUF"),
            if projector {
                ProjectorSelection::Explicit(variable("MAGNITUDE_TEST_MMPROJ"))
            } else {
                ProjectorSelection::Disabled
            },
            None,
        ),
        model: ModelPolicy {
            draft_policy: None,
            method: ModelMethod::Plain,
            mtp_proposals: None,
            kv_codec: Some(KvCodec::AffineK8V4),
            lookahead: false,
            exported_logits_rows: 512,
            numerical_profile: None,
            weight_bound: None,
            record_routes: false,
        },
        context_tokens: Some(CONTEXT),
        service: limits(),
        path: ExecutionPath::Native,
        device: DeviceRequest::Automatic,
        kernel_cache: std::env::var_os("MAGNITUDE_TEST_KERNEL_CACHE").map(PathBuf::from),
        release: ReleaseRate::of_machine(None),
    }
    .resolve()
    .unwrap()
}

fn limits() -> ServiceLimits {
    ServiceLimits {
        prefill: magnitude_scheduler::PrefillAllowance::Explicit(512),
        decode_tokens: 32,
        decode_share: 0.5,
        locality_seconds: 1.0,
        conversations: std::num::NonZeroUsize::MIN,
    }
}

/// A plain owner caching up to 64 prefixes (none are evicted by count in
/// these tests), with its vocabulary and tokenizer.
fn owner() -> (Host, usize, std::sync::Arc<ByteBpeTokenizer>) {
    let resolved = resolved(false);
    let vocabulary = resolved.manifest.definition.decoder.vocabulary as usize;
    let tokenizer = resolved.host.shared_tokenizer();
    let (domain, bindings, _) =
        build_native_domain(&resolved.manifest, std::sync::Arc::new(magnitude_artifacts::Package::open_manifest(&resolved.manifest.package).unwrap())).unwrap();
    let host = Host::new(|wakes| {
        Owner::with_prefix_cache_capacity(
            domain,
            bindings,
            limits(),
            PrefixCacheCapacity {
                max_entries: 64,
                workload_state_bytes: u64::MAX,
            },
            wakes,
        )
    });
    (host, vocabulary, tokenizer)
}

/// Deterministic English text of about `len` tokens; distinct seeds give
/// distinct texts.
fn text(tokenizer: &ByteBpeTokenizer, seed: u32, len: usize) -> Vec<TokenId> {
    let text = (1..=64)
        .map(|line| {
            format!(
                "Note {seed}.{line}: the {} crossed the {} at {} past {}.",
                ["heron", "barge", "courier", "glacier", "comet"][(seed as usize + line) % 5],
                ["river", "square", "ridge", "harbour"][line % 4],
                line * 3 + seed as usize,
                ["noon", "dawn", "dusk"][line % 3],
            )
        })
        .collect::<Vec<_>>()
        .join(" ");
    let mut tokens = tokenizer.encode(&text, SpecialTokens::Literal).unwrap();
    assert!(tokens.len() >= len);
    tokens.truncate(len);
    tokens
}

fn greedy(prompt: &[TokenId], vocabulary: usize, max_tokens: usize) -> Generation {
    Generation::new(
        prompt.to_vec(),
        InputLayout::new(prompt.len(), vec![]).unwrap(),
        Options {
            max_tokens,
            output_capacity: max_tokens,
            context_limit: CONTEXT,
            vocabulary,
            stop_tokens: BTreeSet::new(),
            suppressed_tokens: BTreeSet::new(),
            sampling: Sampling::Greedy,
            shaping: Shaping {
                temperature: 0.0,
                ..Shaping::default()
            },
            seed: 0,
            forced_quantum: 0,
            method: MethodChoice::Plain,
            end_of_generation: EndOfGeneration::Suppress,
            reasoning_budget: None,
        },
        None,
    )
    .unwrap()
}

/// The text input the model's family prepares for `prompt`: each row at its
/// own position.
fn text_input(prompt: &[TokenId]) -> PreparedModelInput {
    PreparedModelInput::from_text_coordinates(
        TokenPlan::new(
            prompt.to_vec(),
            InputLayout::new(prompt.len(), vec![]).unwrap(),
        )
        .unwrap(),
        (0..prompt.len()).map(|row| [row as i32; 3]).collect(),
    )
    .unwrap()
}

/// One admitted request of a sequence and what it produced.
struct Turn {
    prompt: Vec<TokenId>,
    output: Vec<TokenId>,
    cached: usize,
}

/// Admit `prompts` together with the prefix cache and run them all to their
/// end. A request completes on its stream only once its terminal prefix is
/// retained (after any reconciliation round the prefix cache needs), and the
/// owner retires it then. Admitting several at once lets later ones wait for
/// an earlier one's shared prefix.
fn run(host: &mut Host, vocabulary: usize, prompts: &[Vec<TokenId>], max_tokens: usize) -> Vec<Turn> {
    let requests = prompts
        .iter()
        .map(|prompt| (prompt.clone(), Vec::new()))
        .collect::<Vec<_>>();
    run_with_cache_points(host, vocabulary, &requests, max_tokens)
}

/// [`run`] with each prompt's declared cache points.
fn run_with_cache_points(
    host: &mut Host,
    vocabulary: usize,
    requests: &[(Vec<TokenId>, Vec<usize>)],
    max_tokens: usize,
) -> Vec<Turn> {
    let requests = requests
        .iter()
        .map(|(prompt, cache_points)| {
            let retention = PrefixRetention::Retain {
                cache_points: cache_points.clone(),
                user_branch: None,
                partition: None,
            };
            (prompt.clone(), retention)
        })
        .collect::<Vec<_>>();
    run_retained(host, vocabulary, &requests, max_tokens)
}

/// [`run`] with each prompt's own prefix retention.
fn run_retained(
    host: &mut Host,
    vocabulary: usize,
    requests: &[(Vec<TokenId>, PrefixRetention)],
    max_tokens: usize,
) -> Vec<Turn> {
    let prompts = requests
        .iter()
        .map(|(prompt, _)| prompt.clone())
        .collect::<Vec<_>>();
    let mut streams = requests
        .iter()
        .map(|(prompt, retention)| {
            host.admit(
                greedy(prompt, vocabulary, max_tokens),
                text_input(prompt),
                retention.clone(),
                max_tokens,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    host.drive(
        &mut streams.iter_mut().collect::<Vec<_>>(),
        Duration::from_secs(120),
    );
    streams
        .into_iter()
        .zip(prompts)
        .map(|(stream, prompt)| {
            assert_eq!(stream.output.len(), max_tokens);
            assert!(
                host.snapshot(stream.id).is_none(),
                "a completed request is retired"
            );
            Turn {
                prompt,
                cached: stream.usage().cached_tokens,
                output: stream.output,
            }
        })
        .collect()
}

fn path(turn: &Turn) -> Vec<TokenId> {
    turn.prompt.iter().chain(&turn.output).copied().collect()
}

/// A request the host abandons keeps what it computed: the same prompt sent
/// again resumes at least where the abandoned one stopped (a prompt group's
/// chain under way runs on, so it keeps that group whole), and a stopped
/// reply resumes where it stopped.
#[test]
#[ignore = "requires a device and MAGNITUDE_TEST_GGUF"]
fn an_abandoned_request_resumes_where_it_stopped() {
    let (mut host, vocabulary, tokenizer) = owner();
    let prompt = (7..10).flat_map(|seed| text(&tokenizer, seed * 10, 600)).collect::<Vec<_>>();
    let mut stream = host
        .admit(greedy(&prompt, vocabulary, 12), text_input(&prompt), PrefixRetention::Retain { cache_points: Vec::new(), user_branch: None, partition: None }, 12)
        .unwrap();
    let id = stream.id;
    host.step_until(&mut [&mut stream], Duration::from_secs(300), |host, _| {
        host.snapshot(id).is_some_and(|snapshot| snapshot.resident_position >= 512)
    });
    let stopped = host.snapshot(id).unwrap().resident_position;
    assert!(stopped < prompt.len() - 1, "stopped mid-prompt");
    host.owner_mut().cancel(id);
    host.release(stream, Duration::from_secs(300));
    let [resumed] = run(&mut host, vocabulary, &[prompt.clone()], 12).try_into().ok().unwrap();
    eprintln!("stopped at {stopped} of {}; resumed with {} cached", prompt.len(), resumed.cached);
    assert!(
        (stopped..prompt.len()).contains(&resumed.cached),
        "the prompt resumes where the abandoned request stopped or beyond"
    );

    let longer = text(&tokenizer, 8, 400);
    let mut stream = host
        .admit(greedy(&longer, vocabulary, 200), text_input(&longer), PrefixRetention::Retain { cache_points: Vec::new(), user_branch: None, partition: None }, 200)
        .unwrap();
    let id = stream.id;
    host.step_until(&mut [&mut stream], Duration::from_secs(300), |_, streams| streams[0].output.len() >= 40);
    let reached = host.snapshot(id).unwrap().resident_position;
    host.owner_mut().cancel(id);
    let mut seen = stream.output.clone();
    host.release(stream, Duration::from_secs(300));
    assert!(longer.len() + seen.len() >= reached, "the reply up to its state was seen");
    seen.truncate(reached - longer.len());
    let mut again = longer.clone();
    again.extend(&seen);
    again.extend(text(&tokenizer, 9, 20));
    let [continued] = run(&mut host, vocabulary, &[again], 4).try_into().ok().unwrap();
    eprintln!("stopped mid-reply at {reached}; the next request resumed with {} cached", continued.cached);
    assert_eq!(continued.cached, reached, "the reply seen so far stays cached");
}

/// Every turn of a conversation extends the previous prompt and reply, as a
/// chat template that re-renders prior replies exactly produces. Each turn
/// resumes at the end of the previous reply.
#[test]
#[ignore = "requires a device and MAGNITUDE_TEST_GGUF"]
fn conversation_turns_resume_at_the_previous_reply() {
    let (mut host, vocabulary, tokenizer) = owner();
    let mut prompt = text(&tokenizer, 1, 200);
    let mut previous: Option<usize> = None;
    for turn in 0..4 {
        let [done] = run(&mut host, vocabulary, &[prompt.clone()], 12)
            .try_into()
            .ok()
            .unwrap();
        eprintln!("turn {turn}: prompt={} cached={}", done.prompt.len(), done.cached);
        match previous {
            None => assert_eq!(done.cached, 0),
            Some(end) => assert_eq!(done.cached, end, "turn {turn} resumes at the last reply"),
        }
        let reply_end = done.prompt.len() + done.output.len();
        previous = Some(reply_end);
        prompt = path(&done);
        prompt.extend(text(&tokenizer, 100 + turn, 40));
    }
}

/// The prefixes a growing conversation leaves cached never take the state
/// stores past the workload state the plan charges (one conversation at the
/// fit depth with its three checkpoints), while every turn still resumes at
/// the previous reply. A recurrent model pins one bank per cached prefix, so
/// without the bound each turn would hold two more.
#[test]
#[ignore = "requires a device and MAGNITUDE_TEST_GGUF"]
fn a_growing_conversation_stays_within_the_charged_workload_state() {
    let resolved = resolved(false);
    let vocabulary = resolved.manifest.definition.decoder.vocabulary as usize;
    let tokenizer = resolved.host.shared_tokenizer();
    let (domain, bindings, plan) =
        build_native_domain(&resolved.manifest, std::sync::Arc::new(magnitude_artifacts::Package::open_manifest(&resolved.manifest.package).unwrap())).unwrap();
    let workload = plan.capacity().workload_state_bytes;
    let mut host = Host::new(|wakes| Owner::with_resource_plan(domain, bindings, limits(), &plan, wakes));
    let mut prompt = text(&tokenizer, 1, 300);
    let mut previous: Option<usize> = None;
    for turn in 0..12 {
        let [done] = run(&mut host, vocabulary, &[prompt.clone()], 12)
            .try_into()
            .ok()
            .unwrap();
        if let Some(end) = previous {
            assert_eq!(done.cached, end, "turn {turn} resumes at the last reply");
        }
        let occupied = host.owner().state_bytes().occupied();
        eprintln!(
            "turn {turn}: prompt={} cached={} prefixes={} occupied={occupied} workload={workload}",
            done.prompt.len(),
            done.cached,
            host.owner().cached_prefixes(),
        );
        assert!(occupied <= workload, "turn {turn} occupies {occupied} of {workload}");
        previous = Some(done.prompt.len() + done.output.len());
        prompt = path(&done);
        prompt.extend(text(&tokenizer, 100 + turn, 300));
    }
}

/// Distinct conversations, each retaining its own checkpoints (a recurrent
/// model pins a bank per cached prefix), never make the state stores commit
/// more than the workload state the plan charges: once retained prefixes
/// fill it, a new conversation takes the backing of the least recently used
/// ones instead of growing beside them. Holding only what holders occupy
/// within it is not enough: the slabs a new conversation grew while the
/// retained prefixes stood stay committed after its own caching releases
/// them.
#[test]
#[ignore = "requires a device and MAGNITUDE_TEST_GGUF"]
fn distinct_conversations_commit_no_state_beyond_the_charged_workload() {
    let resolved = resolved(false);
    let vocabulary = resolved.manifest.definition.decoder.vocabulary as usize;
    let tokenizer = resolved.host.shared_tokenizer();
    let (domain, bindings, plan) =
        build_native_domain(&resolved.manifest, std::sync::Arc::new(magnitude_artifacts::Package::open_manifest(&resolved.manifest.package).unwrap())).unwrap();
    let workload = plan.capacity().workload_state_bytes;
    let mut host = Host::new(|wakes| Owner::with_resource_plan(domain, bindings, limits(), &plan, wakes));
    let mut released = false;
    for conversation in 0..24 {
        let prompt = text(&tokenizer, 200 + conversation, 600);
        run(&mut host, vocabulary, &[prompt], 12);
        let committed = host.owner().state_bytes().committed();
        let prefixes = host.owner().cached_prefixes();
        released |= prefixes < 2 * (conversation as usize + 1);
        eprintln!("conversation {conversation}: prefixes={prefixes} committed={committed} workload={workload}");
        assert!(
            committed <= workload,
            "conversation {conversation} commits {committed} of {workload}"
        );
    }
    assert!(released, "the conversations filled the workload state");
}

/// A template that rewrites the previous reply (dropping reasoning, say)
/// diverges inside it; the next turn resumes one row before the previous
/// prompt's end.
#[test]
#[ignore = "requires a device and MAGNITUDE_TEST_GGUF"]
fn a_rewritten_reply_resumes_at_the_previous_prompt() {
    let (mut host, vocabulary, tokenizer) = owner();
    let first = text(&tokenizer, 2, 200);
    let [done] = run(&mut host, vocabulary, &[first.clone()], 12)
        .try_into()
        .ok()
        .unwrap();
    let mut rewritten = first.clone();
    rewritten.extend(text(&tokenizer, 3, 60));
    assert_ne!(rewritten[first.len()], done.output[0]);
    let [next] = run(&mut host, vocabulary, &[rewritten], 12)
        .try_into()
        .ok()
        .unwrap();
    assert_eq!(next.cached, first.len() - 1);
}

/// Short turns of a conversation whose template renders the previous reply
/// unlike the generation prompt it followed (an empty reasoning block the
/// history omits): each prompt declares where its last message opens and
/// where its next turn leaves it, as chat preparation does. Every turn is far
/// shorter than the minimum branch gain, yet each resumes where the previous
/// turn left its prompt, rather than all at the first turn's last message.
#[test]
#[ignore = "requires a device and MAGNITUDE_TEST_GGUF"]
fn short_rewritten_turns_resume_where_the_previous_turn_left_its_prompt() {
    let (mut host, vocabulary, tokenizer) = owner();
    let suffix = tokenizer
        .encode(" Reply in one word.", SpecialTokens::Literal)
        .unwrap();
    let mut history = text(&tokenizer, 41, 400);
    let mut previous: Option<usize> = None;
    for turn in 0..6 {
        let opened = history.len();
        history.extend(text(&tokenizer, 50 + turn, 20));
        let left = history.len();
        let mut prompt = history.clone();
        prompt.extend(&suffix);
        let [done] =
            run_with_cache_points(&mut host, vocabulary, &[(prompt, vec![opened, left])], 4)
                .try_into()
                .ok()
                .unwrap();
        eprintln!(
            "turn {turn}: prompt={} cached={}",
            done.prompt.len(),
            done.cached
        );
        match previous {
            None => assert_eq!(done.cached, 0),
            Some(left) => assert_eq!(
                done.cached, left,
                "turn {turn} resumes where the last turn left"
            ),
        }
        previous = Some(left);
        let reply = text(&tokenizer, 60 + turn, 3);
        assert_ne!(reply[0], suffix[0]);
        history.extend(reply);
    }
}

/// A long system prompt, then a last message that changes on every request,
/// with its start declared as a cache point (as chat preparation declares
/// the boundary opening the last message). Every request after the first
/// resumes at that start, however its message begins: the second message
/// shares a leading phrase with the first, the third starts differently.
#[test]
#[ignore = "requires a device and MAGNITUDE_TEST_GGUF"]
fn a_changed_last_message_resumes_at_its_declared_start() {
    let (mut host, vocabulary, tokenizer) = owner();
    let system = text(&tokenizer, 20, 1000);
    let lead = text(&tokenizer, 21, 24);
    let message = |parts: &[Vec<TokenId>]| {
        let mut prompt = system.clone();
        for part in parts {
            prompt.extend(part);
        }
        (prompt, vec![system.len()])
    };
    let messages = [
        message(&[lead.clone(), text(&tokenizer, 22, 40)]),
        message(&[lead.clone(), text(&tokenizer, 23, 40)]),
        message(&[tokenizer
            .encode(
                "Summarize the harbour log in one line, then list every courier by name.",
                SpecialTokens::Literal,
            )
            .unwrap()]),
    ];
    assert_ne!(messages[2].0[system.len()], lead[0]);
    let mut cached = Vec::new();
    for request in &messages {
        let [done] = run_with_cache_points(&mut host, vocabulary, &[request.clone()], 8)
            .try_into()
            .ok()
            .unwrap();
        eprintln!("prompt={} cached={}", done.prompt.len(), done.cached);
        cached.push(done.cached);
    }
    assert_eq!(cached, [0, system.len(), system.len()]);
}

/// Without a declared cache point, a changed last message diverges below
/// every retained state: the request recomputes its prompt and retains a
/// state at the divergence, where the next request diverging there resumes.
#[test]
#[ignore = "requires a device and MAGNITUDE_TEST_GGUF"]
fn an_undeclared_divergence_is_retained_by_the_request_that_finds_it() {
    let (mut host, vocabulary, tokenizer) = owner();
    let system = text(&tokenizer, 30, 1000);
    let message = |seed| {
        let mut prompt = system.clone();
        prompt.extend(text(&tokenizer, seed, 40));
        prompt
    };
    let turns = [31, 32, 33].map(|seed| {
        let [done] = run(&mut host, vocabulary, &[message(seed)], 8)
            .try_into()
            .ok()
            .unwrap();
        eprintln!("prompt={} cached={}", done.prompt.len(), done.cached);
        done.cached
    });
    assert_eq!(turns[..2], [0, 0]);
    assert!(turns[2] >= system.len());
}

/// Different partitions (`cache_salt`) never resume from each other's cached
/// prompts, in turn or at once; within a partition, both still resume, and
/// unpartitioned requests still share. That a request never waits on another
/// partition's prefill is the owner's `AwaitingPrefix` test's to show.
#[test]
#[ignore = "requires a device and MAGNITUDE_TEST_GGUF"]
fn partitions_never_resume_from_each_other() {
    let (mut host, vocabulary, tokenizer) = owner();
    let in_partition = |partition: Option<&str>| PrefixRetention::Retain {
        cache_points: Vec::new(),
        user_branch: None,
        partition: partition.map(str::to_owned),
    };
    let cached = |host: &mut Host, requests: &[(&Vec<TokenId>, Option<&str>)]| {
        let requests = requests
            .iter()
            .map(|(prompt, partition)| ((*prompt).clone(), in_partition(*partition)))
            .collect::<Vec<_>>();
        run_retained(host, vocabulary, &requests, 8)
            .into_iter()
            .map(|turn| turn.cached)
            .collect::<Vec<_>>()
    };
    let (a, b) = (Some("salt-a"), Some("salt-b"));

    // Cached: the same prompt in turn.
    let prompt = text(&tokenizer, 50, 1000);
    assert_eq!(cached(&mut host, &[(&prompt, a)]), [0]);
    assert_eq!(
        cached(&mut host, &[(&prompt, b)]),
        [0],
        "b resumes from none of a's"
    );
    assert_eq!(
        cached(&mut host, &[(&prompt, None)]),
        [0],
        "nor does an unpartitioned request"
    );
    let again = cached(&mut host, &[(&prompt, a)]);
    assert!(
        again[0] >= MIN_PREFIX_HIT,
        "a resumes from its own: {again:?}"
    );
    let again = cached(&mut host, &[(&prompt, None)]);
    assert!(
        again[0] >= MIN_PREFIX_HIT,
        "unpartitioned requests share: {again:?}"
    );

    // Concurrent: a branch point must be strictly inside both prompts.
    let branch_at = 1000;
    let branching_prompts = |seed| {
        let prefix = text(&tokenizer, seed, branch_at);
        [TokenId(1), TokenId(2)].map(|tail| {
            let mut prompt = prefix.clone();
            prompt.push(tail);
            prompt
        })
    };
    let [left, right] = branching_prompts(70);
    let isolated = cached(&mut host, &[(&left, a), (&right, b)]);
    eprintln!("concurrent across partitions: {isolated:?}");
    assert_eq!(isolated, [0, 0]);
    let [left, right] = branching_prompts(80);
    let shared = cached(&mut host, &[(&left, a), (&right, a)]);
    eprintln!("concurrent within a partition: {shared:?}");
    assert_eq!(shared, [0, branch_at], "the second waits on the first");
}

/// A tiny deterministic generator, so a failing sequence reproduces.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, bound: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) % bound as u64) as usize
    }
}

/// Random sequences of conversations, branches from earlier paths, and
/// concurrent groups sharing prefixes. Every request resumes at least as
/// deeply as the deepest prefix it is guaranteed to find: the whole path of
/// an earlier finished request, or one row before an earlier prompt's end,
/// whichever ends deepest within its prompt.
#[test]
#[ignore = "requires a device and MAGNITUDE_TEST_GGUF"]
fn arbitrary_request_sequences_resume_from_their_deepest_cached_prefix() {
    let (mut host, vocabulary, tokenizer) = owner();
    let seed = std::env::var("PREFIX_CACHE_SEED")
        .ok()
        .and_then(|seed| seed.parse().ok())
        .unwrap_or(7);
    let mut random = Lcg(seed);
    let roots = [text(&tokenizer, 10, 160), text(&tokenizer, 11, 220)];
    let mut finished: Vec<Turn> = Vec::new();
    let mut fresh = 1000;
    for round in 0..12 {
        let group = 1 + random.below(3);
        let prompts = (0..group)
            .map(|_| {
                fresh += 1;
                let tail = text(&tokenizer, fresh, 30 + random.below(80));
                let mut prompt = match (finished.len(), random.below(3)) {
                    // A fresh conversation on a shared system prompt.
                    (0, _) | (_, 0) => roots[random.below(roots.len())].clone(),
                    // The next turn of an earlier conversation.
                    (count, 1) => path(&finished[random.below(count)]),
                    // A branch from inside an earlier path.
                    (count, _) => {
                        let source = path(&finished[random.below(count)]);
                        source[..MIN_PREFIX_HIT + random.below(source.len() - MIN_PREFIX_HIT)]
                            .to_vec()
                    }
                };
                prompt.extend(tail);
                prompt
            })
            .collect::<Vec<_>>();
        let turns = run(&mut host, vocabulary, &prompts, 8);
        for turn in &turns {
            let guaranteed = finished
                .iter()
                .flat_map(|earlier| [path(earlier), earlier.prompt[..earlier.prompt.len() - 1].to_vec()])
                .filter(|prefix| {
                    prefix.len() >= MIN_PREFIX_HIT
                        && prefix.len() < turn.prompt.len()
                        && turn.prompt.starts_with(prefix)
                })
                .map(|prefix| prefix.len())
                .max()
                .unwrap_or(0);
            eprintln!(
                "round {round}: prompt={} cached={} guaranteed={guaranteed}",
                turn.prompt.len(),
                turn.cached
            );
            assert!(turn.cached >= guaranteed, "round {round} resumed too shallow");
            assert!(turn.cached < turn.prompt.len());
        }
        finished.extend(turns);
    }
}

/// Run the encodes a residency returned and install their features. Each
/// flight carries the bindings and returns them.
fn encode(
    domain: &mut ExecutorDomain,
    mut bindings: StateBindings,
    operations: Vec<Operation>,
) -> StateBindings {
    for operation in operations {
        let ReservedResources::Vision(workspace, output) = domain
            .reserve(&mut bindings, std::slice::from_ref(&operation))
            .unwrap()
            .into_resources()
        else {
            panic!("an encode runs on the vision lane")
        };
        let flight = domain
            .submit_vision(bindings, &operation, workspace, output)
            .unwrap_or_else(|failure| panic!("{}", failure.error()));
        let (pending, next) = domain.finish_vision(flight).unwrap();
        bindings = next;
        domain
            .reconcile(pending, PhysicalDecision::rows(0))
            .unwrap();
    }
    bindings
}

/// Forward the input rows `range` and return the last row's logits.
fn forward(
    domain: &mut ExecutorDomain,
    mut bindings: StateBindings,
    request: RequestId,
    input: &PreparedModelInput,
    range: std::ops::Range<usize>,
) -> (Vec<f32>, StateBindings) {
    let rows = range.len();
    let operation = Operation::Forward {
        request,
        kind: WorkKind::Prefill,
        tokens: input.tokens()[range.clone()].to_vec(),
        position: range.start,
        conditioning: None,
        demand: Demand::LOGITS,
        select: Vec::new(),
        committed: rows,
        prime: None,
        front: Vec::new(),
        chain: None,
    };
    let operations = [operation];
    let ReservedResources::Target(reservation) = domain
        .reserve(&mut bindings, &operations)
        .unwrap()
        .into_resources()
    else {
        panic!("a forward runs on the target lane")
    };
    let flight = domain
        .submit_target(bindings, &operations, reservation)
        .unwrap_or_else(|failure| panic!("{}", failure.error()));
    let (pending, bindings) = domain.finish_target(flight).unwrap();
    let mut logits = Vec::new();
    for pending in pending {
        let Outcome::Forward { rows: results, .. } = pending.outcome().clone() else {
            panic!("a forward returns forward rows")
        };
        for row in results.iter().filter_map(|row| row.logits.as_ref()) {
            logits = row.read_to_host().unwrap();
        }
        domain
            .reconcile(pending, PhysicalDecision::rows(rows))
            .unwrap();
    }
    assert!(!logits.is_empty());
    (logits, bindings)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// A prompt with one image (`VISION_IMAGE`, or llama.cpp's `test-1.jpeg`)
/// between two sentences.
fn image_prompt(host: &HostArtifacts) -> PreparedModelInput {
    let placeholder = host.media_placeholder().expect("a model with a projector");
    let image = ImageInput {
        media_type: "image/jpeg".into(),
        bytes: std::fs::read(
            std::env::var_os("VISION_IMAGE")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    PathBuf::from(std::env::var("HOME").unwrap())
                        .join("repos/llama.cpp/tools/mtmd/test-1.jpeg")
                }),
        )
        .unwrap()
        .into(),
    };
    let prompt = format!("Look at this picture:{placeholder}Now describe what you see in it, carefully.");
    let (encoded, media_slots) = host
        .tokenizer()
        .encode_sequence_with_media(&prompt, placeholder, placeholder)
        .unwrap();
    host.prepare_input(encoded.tokens, media_slots, &[image])
        .unwrap()
}

/// Vision holds no activation or output until an image arrives: an image
/// claims them, idle shrink releases them, and every image claims and
/// releases the same bytes.
#[test]
#[ignore = "requires a Metal or CUDA device, MAGNITUDE_TEST_GGUF and MAGNITUDE_TEST_MMPROJ"]
fn vision_claims_its_slots_on_an_image_and_releases_them_at_idle() {
    let resolved = resolved(true);
    let input = image_prompt(&resolved.host);
    let (mut domain, mut bindings, _) =
        build_native_domain(&resolved.manifest, std::sync::Arc::new(magnitude_artifacts::Package::open_manifest(&resolved.manifest.package).unwrap())).unwrap();
    let charged = |domain: &ExecutorDomain| {
        let device = domain.resources().device();
        device.allocated()
    };
    let mut cycles = Vec::new();
    for request in [RequestId(1), RequestId(2)] {
        domain.install_input(request, input.clone()).unwrap();
        let encodes = domain.open_served(&mut bindings, request, None).unwrap();
        assert_eq!(encodes.len(), 1);
        let opened = charged(&domain);
        bindings = encode(&mut domain, bindings, encodes);
        let encoded = charged(&domain);
        assert!(encoded > opened, "the image claimed no vision storage");
        domain.close(request).unwrap();
        // Vision's free slots release on the load's release thread: the
        // charge falls by what it released once the boundary that finds it
        // ended records it.
        let released = magnitude_executor::fixtures::shrink_settled(&mut domain, &mut bindings);
        let idle = charged(&domain);
        assert_eq!(encoded - idle, released);
        assert!(released > 0, "idle released no vision storage");
        eprintln!(
            "vision cycle: opened={opened} encoded={encoded} idle={idle} released={released}"
        );
        cycles.push((encoded - opened, released, idle));
    }
    // The first image also loads the vision weights, which stay resident
    // until optional components are released; the second claims only the
    // slots, and idle releases exactly them both times.
    let [(_, first_released, first_idle), (second_claimed, second_released, second_idle)] =
        cycles[..]
    else {
        unreachable!("two cycles")
    };
    assert_eq!(second_claimed, second_released, "idle kept vision storage");
    assert_eq!(first_released, second_released);
    assert_eq!(first_idle, second_idle);
}

/// A request with an image keeps its input across eviction: replay
/// re-encodes the image and reaches the same logits as an uninterrupted run.
/// A request resuming from a cached prefix past the image needs no encode
/// and reaches them too.
#[test]
#[ignore = "requires a Metal or CUDA device, MAGNITUDE_TEST_GGUF and MAGNITUDE_TEST_MMPROJ"]
fn image_conditioning_survives_eviction_and_cached_resumption() {
    let resolved = resolved(true);
    let host = &resolved.host;
    let input = image_prompt(host);
    let [span] = input.layout().spans() else {
        panic!("one image span")
    };
    // Split after the image, so the first chunk carries the whole image.
    let split = span.end + 2;
    let end = input.tokens().len();
    assert!(split < end && split <= 512, "image span {}..{} of {end}", span.start, span.end);
    let (mut domain, mut bindings, _) = build_native_domain(
        &resolved.manifest,
        std::sync::Arc::new(
            magnitude_artifacts::Package::open_manifest(&resolved.manifest.package).unwrap(),
        ),
    )
    .unwrap();

    // Uninterrupted: encode, the image chunk, then the rest.
    let reference = RequestId(1);
    domain.install_input(reference, input.clone()).unwrap();
    let encodes = domain.open_served(&mut bindings, reference, None).unwrap();
    assert_eq!(encodes.len(), 1);
    bindings = encode(&mut domain, bindings, encodes);
    bindings = forward(&mut domain, bindings, reference, &input, 0..split).1;
    let after_image = domain.resume_state(reference).unwrap();
    let (expected, next) = forward(&mut domain, bindings, reference, &input, split..end);
    bindings = next;
    domain.close(reference).unwrap();

    // Evicted after the image: its state and features go, its input stays.
    // Becoming resident again re-encodes the image for the replay.
    let evicted = RequestId(2);
    domain.install_input(evicted, input.clone()).unwrap();
    let encodes = domain.open_served(&mut bindings, evicted, None).unwrap();
    bindings = encode(&mut domain, bindings, encodes);
    bindings = forward(&mut domain, bindings, evicted, &input, 0..split).1;
    domain.release_state(&[evicted]).unwrap();
    let encodes = domain.open_served(&mut bindings, evicted, None).unwrap();
    assert_eq!(encodes.len(), 1, "replay re-encodes the released image");
    bindings = encode(&mut domain, bindings, encodes);
    bindings = forward(&mut domain, bindings, evicted, &input, 0..split).1;
    let (replayed, next) = forward(&mut domain, bindings, evicted, &input, split..end);
    bindings = next;
    assert_eq!(bits(&replayed), bits(&expected), "replay keeps the image conditioning");
    domain.close(evicted).unwrap();

    // Resumed from the cached state past the image: nothing to encode.
    let resumed = RequestId(3);
    domain.install_input(resumed, input.clone()).unwrap();
    let encodes = domain
        .open_served(&mut bindings, resumed, Some(&after_image))
        .unwrap();
    assert!(encodes.is_empty(), "an image before the resume position is not re-encoded");
    let (continued, _) = forward(&mut domain, bindings, resumed, &input, split..end);
    assert_eq!(bits(&continued), bits(&expected));
    domain.close(resumed).unwrap();

    drop(after_image);
}

mod mesh_checkpoint_prefix_cache {
    use magnitude_family_contracts::{InputLayout, PromptCoordinates, TokenId};
    use magnitude_generation::{MethodCheckpoint, MethodChoice};
    use magnitude_scheduler::prefix_cache::{
        CachePoint, PrefixCache, PrefixCacheCapacity, PrefixPath, PrefixState,
    };
    use magnitude_state::{
        BankCapacity, CodecSpec, ComponentDescriptor, ComponentSpec, HistoryDomainLayout,
        HistoryDomainPlan, LayerRef, MeshAdvanceResolution, MeshCheckpoint, MeshSequenceState,
        MeshStateStore, StateStore,
    };

    const fn capacity(max_entries: usize) -> PrefixCacheCapacity {
        PrefixCacheCapacity {
            max_entries,
            workload_state_bytes: u64::MAX,
        }
    }

    struct Owned {
        prompt: Vec<TokenId>,
        generated: Vec<TokenId>,
        layout: InputLayout,
        coordinates: PromptCoordinates,
    }

    impl Owned {
        fn path(&self) -> PrefixPath<'_> {
            PrefixPath::new(
                None,
                &self.prompt,
                &self.generated,
                &self.layout,
                &self.coordinates,
                MethodChoice::Plain,
            )
        }
    }

    fn chat(system: u32, question: u32, length: u32) -> Owned {
        let tokens: Vec<TokenId> = (0..system)
            .chain((system..length).map(|token| token + 1000 * question))
            .map(TokenId)
            .collect();
        let count = tokens.len();
        Owned {
            prompt: tokens,
            generated: Vec::new(),
            layout: InputLayout::new(count, vec![]).unwrap(),
            coordinates: PromptCoordinates::linear(count).unwrap(),
        }
    }

    fn make_two_rank_mesh_store(
        context_capacity: usize,
        with_recurrent: bool,
    ) -> (MeshStateStore, Vec<std::rc::Rc<seismic::Device>>) {
        use seismic::DType;
        let catalog = seismic::Devices::discover(&[]).expect("discover devices");
        let granule = 1u64 << 20;
        let mut devices = Vec::with_capacity(2);
        let mut bindings = Vec::with_capacity(2);
        for _ in 0..2 {
            let (device, tally) = seismic::testing::open_backend_tallied(
                &catalog,
                seismic::BackendName::Cpu,
                Default::default(),
            )
            .expect("open CPU backend");
            let entry: std::sync::Arc<dyn seismic::memory::Entry> = std::sync::Arc::new(tally);
            let charges =
                seismic::PoolCharges::one(&device.charges_in(seismic::Contract::DeviceOnly, entry));
            let pool =
                seismic::Pool::open(&charges, seismic::Contract::DeviceOnly, granule, granule)
                    .expect("open pool");
            let domains = vec![HistoryDomainPlan {
                layout: HistoryDomainLayout::Token {
                    components: vec![ComponentDescriptor::new(
                        LayerRef::Target(0),
                        CodecSpec::dense(DType::F16, 64, 64),
                        2,
                    )
                    .unwrap()],
                },
                logical_rows: context_capacity,
            }];
            let components = if with_recurrent {
                vec![ComponentSpec {
                    shape: vec![2, 16],
                    dtype: DType::F32,
                }]
            } else {
                Vec::new()
            };
            let banks = BankCapacity {
                active: 4,
                in_flight: 4,
                retained: 8,
            };
            let (_store, rank_bindings) = StateStore::new(
                &seismic::Charges::tally(&device),
                pool,
                context_capacity,
                context_capacity,
                domains,
                components,
                banks,
            )
            .expect("create rank store");
            devices.push(std::rc::Rc::new(device));
            bindings.push(rank_bindings);
        }
        (MeshStateStore::new(bindings).expect("create 2-rank mesh store"), devices)
    }

    fn advance_mesh_seq(
        mesh: &mut MeshStateStore,
        seq: MeshSequenceState,
        rows: usize,
    ) -> MeshSequenceState {
        let required_banks = usize::from(mesh.has_recurrent_components());
        mesh.provision(&seq.demands(rows), required_banks).unwrap();
        let adv = mesh.prepare_advance(seq, rows).ok().unwrap();
        let MeshAdvanceResolution::Committed(next) = mesh.commit_all(adv).ok().unwrap() else {
            panic!("commit_all must commit");
        };
        next
    }

    #[test]
    fn mesh_checkpoint_prefix_cache_endpoint_interior_fork_eviction_and_drop_safety() {
        let (mut mesh, _devices) = make_two_rank_mesh_store(512, false);
        let mut cache: PrefixCache<MeshCheckpoint> = PrefixCache::new(capacity(4));

        // 1. Endpoint fork: retain a 128-token prefix across 2 ranks, then look up
        //    a longer prompt sharing all 128 tokens.
        let seq = mesh.create().unwrap();
        let seq = advance_mesh_seq(&mut mesh, seq, 128);
        let ckpt = seq.checkpoint();
        assert_eq!(ckpt.rank_count(), 2);
        assert_eq!(ckpt.position(), 128);
        assert_eq!(ckpt.forkable_at(128), Some(128));
        assert_eq!(ckpt.forkable_at(200), Some(128));
        assert_eq!(ckpt.forkable_at(0), None);
        assert_eq!(ckpt.forkable_at(80), Some(80));

        let turn1 = chat(128, 1, 128);
        assert!(cache
            .retain(
                turn1.path(),
                128,
                CachePoint::Terminal,
                ckpt,
                MethodCheckpoint::Plain,
            )
            .unwrap()
            .inserted());
        mesh.close(seq);

        let turn2 = chat(128, 2, 160);
        let hit = cache
            .lookup(turn2.path(), turn2.prompt.len())
            .unwrap()
            .expect("endpoint hit");
        assert_eq!(hit.position(), 128);
        let forked = cache.entry(hit).unwrap().state().fork();
        assert_eq!(forked.position(), 128);
        assert_eq!(forked.rank_count(), 2);
        mesh.close(forked);

        // 2. Interior fork: a request diverging at token 96 (< 128) forks the
        //    128-token pure-attention MeshCheckpoint at interior position 96.
        let diverging = chat(96, 3, 140);
        let interior_hit = cache
            .lookup(diverging.path(), diverging.prompt.len())
            .unwrap()
            .expect("interior hit");
        assert_eq!(interior_hit.position(), 96);
        let entry = cache.entry(interior_hit).unwrap();
        let interior_forked = entry.state().fork_at(interior_hit.position()).unwrap();
        assert_eq!(interior_forked.position(), 96);
        assert_eq!(interior_forked.rank_count(), 2);
        mesh.close(interior_forked);

        // 3. Eviction & drop safety: evicting all entries releases all referenced
        //    mesh rows cleanly before `mesh` drops.
        assert!(mesh.referenced_bytes() > 0);
        cache.evict_all();
        assert_eq!(cache.len(), 0);
        assert_eq!(mesh.referenced_bytes(), 0);
        drop(cache);
        drop(mesh);
    }

    #[test]
    fn mesh_checkpoint_with_recurrent_state_is_endpoint_only() {
        let (mut mesh, _devices) = make_two_rank_mesh_store(512, true);
        let mut cache: PrefixCache<MeshCheckpoint> = PrefixCache::new(capacity(4));

        let seq = mesh.create().unwrap();
        let seq = advance_mesh_seq(&mut mesh, seq, 128);
        let ckpt = seq.checkpoint();
        assert_eq!(ckpt.forkable_at(128), Some(128));
        assert_eq!(
            ckpt.forkable_at(96),
            None,
            "recurrent mesh checkpoint must not interior-fork"
        );

        let turn1 = chat(128, 1, 128);
        cache
            .retain(
                turn1.path(),
                128,
                CachePoint::Terminal,
                ckpt,
                MethodCheckpoint::Plain,
            )
            .unwrap();
        mesh.close(seq);

        // Diverging at 96 cannot interior-fork a recurrent MeshCheckpoint.
        let diverging = chat(96, 2, 140);
        assert!(cache
            .lookup(diverging.path(), diverging.prompt.len())
            .unwrap()
            .is_none());

        // Exact endpoint match at 128 still hits.
        let extending = chat(128, 2, 160);
        let hit = cache
            .lookup(extending.path(), extending.prompt.len())
            .unwrap()
            .expect("endpoint hit");
        assert_eq!(hit.position(), 128);

        cache.evict_all();
        assert_eq!(mesh.referenced_bytes(), 0);
    }
}
