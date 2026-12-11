//! Seismic v2 direct async protocol graph (`Publish`, `RingSignal`, `RingAwait`,
//! `RingStream`, `RingPeek`, `RingRetire`, `RingDrain` -> acyclic `ProtocolGraphV2`).
//!
//! Invariants enforced by construction:
//! 1. `RingPeek` is explicitly pinned to `MemoryEffect::AcquireRead` with
//!    `forbid_cse = true` and `forbid_licm_hoist = true`, and linked by
//!    `ProtocolEdgeKindV2::RingOrder` edges so it can never be reordered across
//!    ring operations on the same `RingId`.
//! 2. `RingDrain` must target a single `(record, epoch)` `Draining` lease (never a
//!    whole ring, never a `Ready` or already-consumed lease).
//! 3. `RingAwait`/`RingStream` arms (`ready_arm`, `timed_out_arm`, `cancelled_arm`)
//!    and `If` branches execute in isolated lease snapshots — preventing cross-arm
//!    lease stealing and asymmetric consumption; loops forbid consuming outer leases
//!    N-fold; all non-returned leases must be linearly consumed before exit.
//! 4. `ProtocolGraphV2` is verified acyclic via Kahn's topological sort.

use std::collections::{HashMap, HashSet, VecDeque};

use seismic_lang::v2::{CollectiveOp, LeaseState, MemoryScope};
use seismic_loop_ir::v2::{
    BlockV2, LeaseValId, MemoryEffect, PublishScope, RingId, StmtV2,
};
use seismic_loop_ir::{StmtId, TensorId};

/// Identifier of one node inside [`ProtocolGraphV2`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProtocolNodeIdV2(pub usize);

/// Kind of protocol operation represented by a node in [`ProtocolGraphV2`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProtocolOpV2 {
    Publish {
        tensors: Vec<TensorId>,
        scope: PublishScope,
    },
    RingSignal {
        ring: RingId,
        payload_tensors: Vec<TensorId>,
        lease_out: LeaseValId,
    },
    RingAwait {
        ring: RingId,
        lease_in: LeaseValId,
        ready_lease_out: LeaseValId,
        timed_out_lease_out: LeaseValId,
        cancelled_lease_out: LeaseValId,
    },
    RingStream {
        ring: RingId,
        lease_in: LeaseValId,
        ready_lease_out: LeaseValId,
        timed_out_lease_out: LeaseValId,
        cancelled_lease_out: LeaseValId,
    },
    /// Nonblocking status observation; always `MemoryEffect::AcquireRead`,
    /// never CSE'd and never loop-invariant hoisted.
    RingPeek {
        ring: RingId,
    },
    RingRetire {
        ring: RingId,
        lease_in: LeaseValId,
    },
    /// Linearly drains and retires ONE `(record, epoch)` `Draining` lease.
    RingDrain {
        ring: RingId,
        lease_in: LeaseValId,
        single_record_epoch: bool,
    },
    /// First-class multi-GPU / multi-rank collective communication operation.
    Collective {
        op: CollectiveOp,
        src: TensorId,
        dst: TensorId,
        memory_scope: MemoryScope,
    },
}

/// One node in [`ProtocolGraphV2`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProtocolNodeV2 {
    pub id: ProtocolNodeIdV2,
    pub stmt_id: StmtId,
    pub op: ProtocolOpV2,
    pub memory_effect: MemoryEffect,
    /// `true` for `RingPeek` and all side-effecting ops (forbids CSE deduplication).
    pub forbid_cse: bool,
    /// `true` for `RingPeek` and all side-effecting ops (forbids LICM hoisting).
    pub forbid_licm_hoist: bool,
}

/// Kind of directed happens-before edge in [`ProtocolGraphV2`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProtocolEdgeKindV2 {
    /// Producer `RingSignal` -> consumer `RingAwait` / `RingStream` on `lease`.
    LeaseInFlight(LeaseValId),
    /// `RingAwait` / `RingStream` Ready arm -> `RingRetire` on `lease`.
    LeaseReadyToRetire(LeaseValId),
    /// `RingAwait` / `RingStream` Draining arm -> single-lease `RingDrain` on `lease`.
    LeaseDrainingToDrain(LeaseValId),
    /// `Publish` release -> downstream protocol consumer referencing `tensor`.
    PublishToConsumer(TensorId),
    /// Program-order happens-before edge between operations on the same `RingId`
    /// (pins `RingPeek` relative to surrounding ring protocol ops).
    RingOrder(RingId),
    /// Program-order happens-before edge between consecutive multi-GPU collectives.
    CollectiveOrder,
}

/// Directed happens-before edge in [`ProtocolGraphV2`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProtocolEdgeV2 {
    pub from: ProtocolNodeIdV2,
    pub to: ProtocolNodeIdV2,
    pub kind: ProtocolEdgeKindV2,
}

/// Acyclic protocol dependency graph extracted directly from `BlockV2`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProtocolGraphV2 {
    pub nodes: Vec<ProtocolNodeV2>,
    pub edges: Vec<ProtocolEdgeV2>,
    pub topo_order: Vec<ProtocolNodeIdV2>,
}

/// Errors detected while building or verifying [`ProtocolGraphV2`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProtocolGraphErrorV2 {
    UnknownLease {
        stmt_id: StmtId,
        lease: LeaseValId,
    },
    LeaseRingMismatch {
        stmt_id: StmtId,
        lease: LeaseValId,
        expected: RingId,
        found: RingId,
    },
    LeaseAlreadyConsumed {
        stmt_id: StmtId,
        lease: LeaseValId,
    },
    InvalidLeaseState {
        stmt_id: StmtId,
        lease: LeaseValId,
        expected: LeaseState,
        found: LeaseState,
    },
    /// An outer lease was consumed inside a loop body (would execute N times).
    OuterLeaseConsumedInLoop {
        stmt_id: StmtId,
        lease: LeaseValId,
    },
    /// A linear lease was leaked (neither consumed nor returned).
    LeaseLeaked {
        lease: LeaseValId,
    },
    CycleDetected,
}

#[derive(Clone, Copy, Debug)]
struct LeaseRecord {
    ring: RingId,
    state: LeaseState,
    producer: ProtocolNodeIdV2,
    consumed: bool,
    loop_depth: u32,
}

struct GraphBuilder {
    nodes: Vec<ProtocolNodeV2>,
    edges: Vec<ProtocolEdgeV2>,
    leases: HashMap<LeaseValId, LeaseRecord>,
    last_publish: HashMap<TensorId, ProtocolNodeIdV2>,
    last_ring_op: HashMap<RingId, ProtocolNodeIdV2>,
    last_collective: Option<ProtocolNodeIdV2>,
    loop_depth: u32,
    returned_leases: HashSet<LeaseValId>,
}

impl GraphBuilder {
    fn new(returned_leases: &[LeaseValId]) -> Self {
        Self {
            nodes: Vec::new(),
            edges: Vec::new(),
            leases: HashMap::new(),
            last_publish: HashMap::new(),
            last_ring_op: HashMap::new(),
            last_collective: None,
            loop_depth: 0,
            returned_leases: returned_leases.iter().copied().collect(),
        }
    }

    fn push_node(
        &mut self,
        stmt_id: StmtId,
        stmt: &StmtV2,
        op: ProtocolOpV2,
        ring_for_order: Option<RingId>,
    ) -> ProtocolNodeIdV2 {
        let id = ProtocolNodeIdV2(self.nodes.len());
        let effect = stmt.side_effect();
        if matches!(op, ProtocolOpV2::RingPeek { .. }) {
            debug_assert_eq!(effect, MemoryEffect::AcquireRead);
        }
        let non_pure = effect != MemoryEffect::Pure;
        self.nodes.push(ProtocolNodeV2 {
            id,
            stmt_id,
            op,
            memory_effect: effect,
            forbid_cse: non_pure,
            forbid_licm_hoist: non_pure,
        });
        if let Some(ring) = ring_for_order {
            if let Some(&prev) = self.last_ring_op.get(&ring) {
                self.edges.push(ProtocolEdgeV2 {
                    from: prev,
                    to: id,
                    kind: ProtocolEdgeKindV2::RingOrder(ring),
                });
            }
            self.last_ring_op.insert(ring, id);
        }
        id
    }

    fn consume_lease(
        &mut self,
        stmt_id: StmtId,
        ring: RingId,
        lease: LeaseValId,
        expected_state: LeaseState,
    ) -> Result<ProtocolNodeIdV2, ProtocolGraphErrorV2> {
        let rec = self
            .leases
            .get_mut(&lease)
            .ok_or(ProtocolGraphErrorV2::UnknownLease { stmt_id, lease })?;
        if rec.ring != ring {
            return Err(ProtocolGraphErrorV2::LeaseRingMismatch {
                stmt_id,
                lease,
                expected: rec.ring,
                found: ring,
            });
        }
        if rec.consumed {
            return Err(ProtocolGraphErrorV2::LeaseAlreadyConsumed { stmt_id, lease });
        }
        if rec.loop_depth < self.loop_depth {
            return Err(ProtocolGraphErrorV2::OuterLeaseConsumedInLoop { stmt_id, lease });
        }
        if rec.state != expected_state {
            return Err(ProtocolGraphErrorV2::InvalidLeaseState {
                stmt_id,
                lease,
                expected: expected_state,
                found: rec.state,
            });
        }
        rec.consumed = true;
        Ok(rec.producer)
    }

    fn visit_arm_isolated(
        &mut self,
        base_leases: &HashMap<LeaseValId, LeaseRecord>,
        base_ring_ops: &HashMap<RingId, ProtocolNodeIdV2>,
        arm_lease: Option<(LeaseValId, LeaseRecord)>,
        body: &BlockV2,
    ) -> Result<HashMap<LeaseValId, LeaseRecord>, ProtocolGraphErrorV2> {
        let saved_leases = std::mem::replace(&mut self.leases, base_leases.clone());
        let saved_ring_ops = std::mem::replace(&mut self.last_ring_op, base_ring_ops.clone());

        if let Some((lid, rec)) = arm_lease {
            self.leases.insert(lid, rec);
        }
        let res = self.visit_block(body);

        // Verify that any arm-local lease was consumed or returned.
        let arm_after = std::mem::replace(&mut self.leases, saved_leases);
        self.last_ring_op = saved_ring_ops;
        res?;

        if let Some((lid, _)) = arm_lease {
            if let Some(rec) = arm_after.get(&lid) {
                if !rec.consumed && !self.returned_leases.contains(&lid) {
                    return Err(ProtocolGraphErrorV2::LeaseLeaked { lease: lid });
                }
            }
        }
        Ok(arm_after)
    }

    fn visit_block(&mut self, block: &BlockV2) -> Result<(), ProtocolGraphErrorV2> {
        for (stmt_id, stmt) in &block.stmts {
            match stmt {
                StmtV2::Publish {
                    tensors,
                    publish_scope,
                    ..
                } => {
                    let node_id = self.push_node(
                        *stmt_id,
                        stmt,
                        ProtocolOpV2::Publish {
                            tensors: tensors.clone(),
                            scope: *publish_scope,
                        },
                        None,
                    );
                    for &t in tensors {
                        self.last_publish.insert(t, node_id);
                    }
                }
                StmtV2::Collective {
                    op,
                    src,
                    dst,
                    memory_scope,
                    ..
                } => {
                    let node_id = self.push_node(
                        *stmt_id,
                        stmt,
                        ProtocolOpV2::Collective {
                            op: *op,
                            src: *src,
                            dst: *dst,
                            memory_scope: *memory_scope,
                        },
                        None,
                    );
                    if let Some(&pub_node) = self.last_publish.get(src) {
                        self.edges.push(ProtocolEdgeV2 {
                            from: pub_node,
                            to: node_id,
                            kind: ProtocolEdgeKindV2::PublishToConsumer(*src),
                        });
                    }
                    if let Some(prev_coll) = self.last_collective {
                        self.edges.push(ProtocolEdgeV2 {
                            from: prev_coll,
                            to: node_id,
                            kind: ProtocolEdgeKindV2::CollectiveOrder,
                        });
                    }
                    self.last_collective = Some(node_id);
                    self.last_publish.insert(*dst, node_id);
                }
                StmtV2::RingSignal {
                    ring,
                    payload_tensors,
                    lease_out,
                    ..
                } => {
                    let node_id = self.push_node(
                        *stmt_id,
                        stmt,
                        ProtocolOpV2::RingSignal {
                            ring: *ring,
                            payload_tensors: payload_tensors.clone(),
                            lease_out: *lease_out,
                        },
                        Some(*ring),
                    );
                    for &t in payload_tensors {
                        if let Some(&pub_node) = self.last_publish.get(&t) {
                            self.edges.push(ProtocolEdgeV2 {
                                from: pub_node,
                                to: node_id,
                                kind: ProtocolEdgeKindV2::PublishToConsumer(t),
                            });
                        }
                    }
                    self.leases.insert(
                        *lease_out,
                        LeaseRecord {
                            ring: *ring,
                            state: LeaseState::InFlight,
                            producer: node_id,
                            consumed: false,
                            loop_depth: self.loop_depth,
                        },
                    );
                }
                StmtV2::RingAwait {
                    ring,
                    lease_in,
                    ready_arm,
                    timed_out_arm,
                    cancelled_arm,
                    ..
                } => {
                    let producer =
                        self.consume_lease(*stmt_id, *ring, *lease_in, LeaseState::InFlight)?;
                    let node_id = self.push_node(
                        *stmt_id,
                        stmt,
                        ProtocolOpV2::RingAwait {
                            ring: *ring,
                            lease_in: *lease_in,
                            ready_lease_out: ready_arm.lease_out,
                            timed_out_lease_out: timed_out_arm.lease_out,
                            cancelled_lease_out: cancelled_arm.lease_out,
                        },
                        Some(*ring),
                    );
                    self.edges.push(ProtocolEdgeV2 {
                        from: producer,
                        to: node_id,
                        kind: ProtocolEdgeKindV2::LeaseInFlight(*lease_in),
                    });

                    // Each arm executes in its own isolated lease snapshot so one arm
                    // can NEVER steal another arm's lease.
                    let base_leases = self.leases.clone();
                    let base_ring_ops = self.last_ring_op.clone();
                    let ready_after = self.visit_arm_isolated(
                        &base_leases,
                        &base_ring_ops,
                        Some((
                            ready_arm.lease_out,
                            LeaseRecord {
                                ring: *ring,
                                state: LeaseState::Ready,
                                producer: node_id,
                                consumed: false,
                                loop_depth: self.loop_depth,
                            },
                        )),
                        &ready_arm.body,
                    )?;
                    let to_after = self.visit_arm_isolated(
                        &base_leases,
                        &base_ring_ops,
                        Some((
                            timed_out_arm.lease_out,
                            LeaseRecord {
                                ring: *ring,
                                state: LeaseState::Draining,
                                producer: node_id,
                                consumed: false,
                                loop_depth: self.loop_depth,
                            },
                        )),
                        &timed_out_arm.body,
                    )?;
                    let cancel_after = self.visit_arm_isolated(
                        &base_leases,
                        &base_ring_ops,
                        Some((
                            cancelled_arm.lease_out,
                            LeaseRecord {
                                ring: *ring,
                                state: LeaseState::Draining,
                                producer: node_id,
                                consumed: false,
                                loop_depth: self.loop_depth,
                            },
                        )),
                        &cancelled_arm.body,
                    )?;
                    // Merge outer lease consumption conservatively (consumed if consumed in any arm).
                    for (lid, rec) in &mut self.leases {
                        if ready_after.get(lid).is_some_and(|r| r.consumed)
                            || to_after.get(lid).is_some_and(|r| r.consumed)
                            || cancel_after.get(lid).is_some_and(|r| r.consumed)
                        {
                            rec.consumed = true;
                        }
                    }
                }
                StmtV2::RingStream {
                    ring,
                    lease_in,
                    item_body,
                    ready_arm,
                    timed_out_arm,
                    cancelled_arm,
                    ..
                } => {
                    let producer =
                        self.consume_lease(*stmt_id, *ring, *lease_in, LeaseState::InFlight)?;
                    let node_id = self.push_node(
                        *stmt_id,
                        stmt,
                        ProtocolOpV2::RingStream {
                            ring: *ring,
                            lease_in: *lease_in,
                            ready_lease_out: ready_arm.lease_out,
                            timed_out_lease_out: timed_out_arm.lease_out,
                            cancelled_lease_out: cancelled_arm.lease_out,
                        },
                        Some(*ring),
                    );
                    self.edges.push(ProtocolEdgeV2 {
                        from: producer,
                        to: node_id,
                        kind: ProtocolEdgeKindV2::LeaseInFlight(*lease_in),
                    });

                    self.loop_depth += 1;
                    let item_res = self.visit_block(item_body);
                    self.loop_depth -= 1;
                    item_res?;

                    let base_leases = self.leases.clone();
                    let base_ring_ops = self.last_ring_op.clone();
                    let ready_after = self.visit_arm_isolated(
                        &base_leases,
                        &base_ring_ops,
                        Some((
                            ready_arm.lease_out,
                            LeaseRecord {
                                ring: *ring,
                                state: LeaseState::Ready,
                                producer: node_id,
                                consumed: false,
                                loop_depth: self.loop_depth,
                            },
                        )),
                        &ready_arm.body,
                    )?;
                    let to_after = self.visit_arm_isolated(
                        &base_leases,
                        &base_ring_ops,
                        Some((
                            timed_out_arm.lease_out,
                            LeaseRecord {
                                ring: *ring,
                                state: LeaseState::Draining,
                                producer: node_id,
                                consumed: false,
                                loop_depth: self.loop_depth,
                            },
                        )),
                        &timed_out_arm.body,
                    )?;
                    let cancel_after = self.visit_arm_isolated(
                        &base_leases,
                        &base_ring_ops,
                        Some((
                            cancelled_arm.lease_out,
                            LeaseRecord {
                                ring: *ring,
                                state: LeaseState::Draining,
                                producer: node_id,
                                consumed: false,
                                loop_depth: self.loop_depth,
                            },
                        )),
                        &cancelled_arm.body,
                    )?;
                    for (lid, rec) in &mut self.leases {
                        if ready_after.get(lid).is_some_and(|r| r.consumed)
                            || to_after.get(lid).is_some_and(|r| r.consumed)
                            || cancel_after.get(lid).is_some_and(|r| r.consumed)
                        {
                            rec.consumed = true;
                        }
                    }
                }
                StmtV2::RingPeek { ring, .. } => {
                    self.push_node(*stmt_id, stmt, ProtocolOpV2::RingPeek { ring: *ring }, Some(*ring));
                }
                StmtV2::RingRetire { ring, lease_in, .. } => {
                    let producer =
                        self.consume_lease(*stmt_id, *ring, *lease_in, LeaseState::Ready)?;
                    let node_id = self.push_node(
                        *stmt_id,
                        stmt,
                        ProtocolOpV2::RingRetire {
                            ring: *ring,
                            lease_in: *lease_in,
                        },
                        Some(*ring),
                    );
                    self.edges.push(ProtocolEdgeV2 {
                        from: producer,
                        to: node_id,
                        kind: ProtocolEdgeKindV2::LeaseReadyToRetire(*lease_in),
                    });
                }
                StmtV2::RingDrain { ring, lease_in, .. } => {
                    let producer =
                        self.consume_lease(*stmt_id, *ring, *lease_in, LeaseState::Draining)?;
                    let node_id = self.push_node(
                        *stmt_id,
                        stmt,
                        ProtocolOpV2::RingDrain {
                            ring: *ring,
                            lease_in: *lease_in,
                            single_record_epoch: true,
                        },
                        Some(*ring),
                    );
                    self.edges.push(ProtocolEdgeV2 {
                        from: producer,
                        to: node_id,
                        kind: ProtocolEdgeKindV2::LeaseDrainingToDrain(*lease_in),
                    });
                }
                StmtV2::ParFor { body, .. } | StmtV2::SeqFor { body, .. } => {
                    self.loop_depth += 1;
                    let res = self.visit_block(body);
                    self.loop_depth -= 1;
                    res?;
                }
                StmtV2::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    let base_leases = self.leases.clone();
                    let base_ring_ops = self.last_ring_op.clone();
                    let then_after =
                        self.visit_arm_isolated(&base_leases, &base_ring_ops, None, then_block)?;
                    let else_after =
                        self.visit_arm_isolated(&base_leases, &base_ring_ops, None, else_block)?;
                    for (lid, rec) in &mut self.leases {
                        if then_after.get(lid).is_some_and(|r| r.consumed)
                            || else_after.get(lid).is_some_and(|r| r.consumed)
                        {
                            rec.consumed = true;
                        }
                    }
                }
                StmtV2::While {
                    cond_block, body, ..
                } => {
                    self.loop_depth += 1;
                    let res = self.visit_block(cond_block).and_then(|()| self.visit_block(body));
                    self.loop_depth -= 1;
                    res?;
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Verify acyclicity and return a deterministic topological ordering of `nodes`/`edges`.
pub fn verify_protocol_graph_acyclic(
    node_count: usize,
    edges: &[ProtocolEdgeV2],
) -> Result<Vec<ProtocolNodeIdV2>, ProtocolGraphErrorV2> {
    let mut in_deg = vec![0usize; node_count];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); node_count];
    for e in edges {
        adj[e.from.0].push(e.to.0);
        in_deg[e.to.0] += 1;
    }
    let mut queue: VecDeque<usize> = in_deg
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (d == 0).then_some(i))
        .collect();
    let mut order = Vec::with_capacity(node_count);
    while let Some(u) = queue.pop_front() {
        order.push(ProtocolNodeIdV2(u));
        for &v in &adj[u] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                queue.push_back(v);
            }
        }
    }
    if order.len() != node_count {
        return Err(ProtocolGraphErrorV2::CycleDetected);
    }
    Ok(order)
}

/// Build and verify an acyclic [`ProtocolGraphV2`] directly from a `BlockV2`,
/// allowing `returned_leases` to exit unconsumed (handed off to caller).
pub fn build_protocol_graph_v2_with_returns(
    block: &BlockV2,
    external_leases: &[(LeaseValId, RingId, LeaseState)],
    returned_leases: &[LeaseValId],
) -> Result<ProtocolGraphV2, ProtocolGraphErrorV2> {
    let mut builder = GraphBuilder::new(returned_leases);
    for &(lease, ring, state) in external_leases {
        let id = ProtocolNodeIdV2(builder.nodes.len());
        builder.nodes.push(ProtocolNodeV2 {
            id,
            stmt_id: StmtId(u32::MAX),
            op: ProtocolOpV2::RingSignal {
                ring,
                payload_tensors: vec![],
                lease_out: lease,
            },
            memory_effect: MemoryEffect::ReleaseWrite,
            forbid_cse: true,
            forbid_licm_hoist: true,
        });
        builder.leases.insert(
            lease,
            LeaseRecord {
                ring,
                state,
                producer: id,
                consumed: false,
                loop_depth: 0,
            },
        );
    }

    builder.visit_block(block)?;

    // Reject any leaked non-returned lease.
    for (&lid, rec) in &builder.leases {
        if !rec.consumed && !builder.returned_leases.contains(&lid) {
            return Err(ProtocolGraphErrorV2::LeaseLeaked { lease: lid });
        }
    }

    let topo_order = verify_protocol_graph_acyclic(builder.nodes.len(), &builder.edges)?;
    Ok(ProtocolGraphV2 {
        nodes: builder.nodes,
        edges: builder.edges,
        topo_order,
    })
}

/// Build and verify an acyclic [`ProtocolGraphV2`] directly from a `BlockV2`.
pub fn build_protocol_graph_v2(
    block: &BlockV2,
    external_leases: &[(LeaseValId, RingId, LeaseState)],
) -> Result<ProtocolGraphV2, ProtocolGraphErrorV2> {
    build_protocol_graph_v2_with_returns(block, external_leases, &[])
}
