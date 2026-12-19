// Synchronous callbacks control submission. An optional B0 borrow lasts
// exactly one tick. Both rank tasks have joined before the tick returns.
type StageTick<'a> = dyn FnMut(&mut ShardedMeshExecutor, usize, Option<StageFollowerLayer<'_>>) -> Result<(), String> + 'a;
type StageStart<'a> = dyn FnMut(&mut ShardedMeshExecutor, &mut StageTick<'_>) -> Result<(), String> + 'a;
enum StageInterleave<'a> {
    Alone,
    Lead(&'a mut StageStart<'a>),
    Follow(&'a mut StageTick<'a>, &'a [usize], bool),
}
type StageSuccess = (Vec<MeshVerifyAdvance>,MeshVerifyOutput);
type StageFailure = (Vec<MeshSequenceState>,String);
impl ShardedMeshExecutor {
    fn run_stage_pair(&mut self, a:StageGroup<'_>, b:StageGroup<'_>)
      -> Result<[StageSuccess;2], StageFailure> {
        let dual = a.mtp && b.mtp && !a.collect_full_logits && !b.collect_full_logits
            && (a.widths.len(), a.tokens.len(), b.widths.len(), b.tokens.len()) == (2, 6, 3, 8)
            && mesh_stage_dual_enabled() && self.stage_dual_available();
        let mut waiting=Some(b);
        let mut behind=None;
        let front={
            let mut start=|exec:&mut ShardedMeshExecutor,tick:&mut StageTick<'_>| {
                let group=waiting.take().ok_or("duplicate pipeline start")?;
                let widths=group.widths;
                let result=exec.run_mesh_group(group, StageInterleave::Follow(tick,widths,dual));
                let outcome=result.as_ref().map(|_| ()).map_err(|(_,e)| format!("pipeline follower: {e}"));
                behind=Some(result);
                outcome
            };
            self.run_mesh_group(a,StageInterleave::Lead(&mut start))
        };
        fn undo(exec:&mut ShardedMeshExecutor, group:Result<StageSuccess,StageFailure>) -> StageFailure {
            match group {
                Ok((pending,_))=>(pending.into_iter().map(|a|exec.abort_verify(a)).collect(),String::new()),
                Err(e)=>e,
            }
        }
        match (front,behind) {
            (Ok(a),Some(Ok(b))) => Ok([a,b]),
            (front,behind) => {
                let (mut back,err)=undo(self,front);
                let (tail,tail_err)=match behind {
                    Some(r)=>undo(self,r),
                    None=>(waiting.expect("no follower attempted").sequences,"stage pair was not launched".into()),
                };
                back.extend(tail);
                Err((back,if err.is_empty(){tail_err}else{err}))
            }
        }
    }
}
