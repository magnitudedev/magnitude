use crate::assessment::{CpuForm, Priced};
use crate::experts::landing::TierTensor;
use crate::kernel_cache::KernelCache;
use crate::planning::{BankLayout, ExpertBankPlan, LayerSite, Placer};
use seismic::Tensor;

/// A reserved host site. A reservation consumes memory but can receive work
/// only after measurement of this form under the load's precision contract.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BankSite {
    form: CpuForm,
    pub(in crate::experts) admitted: Option<SiteAdmission>,
}

impl BankSite {
    pub(crate) fn needs_expert_output_norm(&self) -> bool {
        self.form.expert_output_norm.is_some()
    }
}

#[derive(Clone, Copy, Debug)]
pub(in crate::experts) struct SiteAdmission(());

/// Read each measurement exactly once. A missing result reserves the site
/// without authorizing its arithmetic. Each planning decision and the bank
/// entry at the same index come from the same verdict.
pub(crate) fn assess_sites(
    draft: &crate::ExecutionPlanDraft,
    profile: &crate::ResolvedNumericalProfile,
    cache: Option<&KernelCache>,
) -> Result<(Vec<LayerSite>, Vec<Option<BankSite>>), String> {
    let requests = draft.site_requests(profile)?;
    let device = draft.device();
    let store = cache.map(|cache| KernelCache::measurement_records(cache.root()));
    Ok(requests
        .into_iter()
        .map(|request| {
            let Some(request) = request else {
                return (LayerSite::Unserved, None);
            };
            let form = request.form;
            match store
                .as_ref()
                .map(|store| request.verdict(device.topology(), device.executor(), store))
            {
                Some(Priced::Measured(())) => (
                    LayerSite::Served,
                    Some(BankSite {
                        form,
                        admitted: Some(SiteAdmission(())),
                    }),
                ),
                Some(Priced::Unavailable(reason)) => (LayerSite::Refused(reason), None),
                Some(Priced::Pending(_)) | None => (
                    LayerSite::Pending,
                    Some(BankSite {
                        form,
                        admitted: None,
                    }),
                ),
            }
        })
        .unzip())
}

/// What the CPU site's pool computes a layer's choices in: the element its
/// gate/up products are published in (`A`), its expansion's function (the
/// decode entries' `activation`) and clamp (their LB).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct SiteForm {
    pub activation: seismic::Element,
    pub function: i32,
    pub limit: Option<magnitude_family_contracts::GluLimit>,
    /// Per-expert output RMSNorm epsilon as F32 bits, when present.
    #[serde(default)]
    pub expert_output_norm: Option<u32>,
    /// Whether routed expert weights are stored in the `rht256` rotated input
    /// basis.
    #[serde(default)]
    pub input_basis: bool,
}

impl SiteForm {
    /// The form a layer of feed-forward `slot` computes in.
    pub(crate) fn of(slot: crate::planning::BankedFeedForward) -> Self {
        use crate::planning::BankedFeedForward;
        match slot {
            BankedFeedForward::Routed(binding) => Self {
                activation: binding.activation,
                function: crate::operators::routed::FUSED_ACTIVATION,
                // The fused form's experts are unclamped (`is_fused`).
                limit: None,
                expert_output_norm: None,
                input_basis: false,
            },
            BankedFeedForward::GeneralRouted(binding)
            | BankedFeedForward::Parallel(crate::ParallelBinding {
                routed: binding, ..
            }) => Self {
                activation: binding.activation,
                function: binding.shape.experts_expansion.activation,
                limit: binding.shape.experts_expansion.limit,
                expert_output_norm: binding.shape.expert_output_norm_epsilon,
                input_basis: binding.shape.input_basis,
            },
        }
    }
}

/// The site layers the executor serves: each streamed layer whose CPU site
/// the precision system admitted at its qualification
/// (`BankSite::admitted`), over its group's tier records (the CPU site reads
/// a host tier, which only a bank the device places into has); the
/// executor's threads, at the workers the job sized or `machine`'s widest
/// pool; and `lines` with each sited layer's CPU lines as the job stored
/// them, none until it has: its policy is then pending (`SiteLines::Pending`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn site_lines(
    plan: &ExpertBankPlan,
    layout: &BankLayout<Tensor>,
    tiers: Option<&[Vec<TierTensor>]>,
    sites: &[Option<BankSite>],
    expert_output_norms: &[Option<std::sync::Arc<[f32]>>],
    lines: std::sync::Arc<[crate::assessment::BankLines]>,
    machine: &super::Machine,
    cpu: &crate::assessment::StoredCpuSite,
) -> Result<
    (
        Vec<super::SiteLayer>,
        std::sync::Arc<[crate::assessment::BankLines]>,
        super::ComputeThreads,
    ),
    String,
> {
    let mut sited = Vec::new();
    let mut measured = lines.to_vec();
    let threads = machine.site_pool(crate::assessment::CpuCosts::shared_width(cpu.costs.values()))?;
    for (index, site) in sites.iter().enumerate() {
        measured[index].cpu = None;
        let Some(site) = site else { continue };
        let Some(_) = site.admitted else { continue };
        let (Placer::Tier, Some(tiers)) = (plan.placer(), tiers) else {
            return Err(format!(
                "streamed layer {index}'s CPU site has no host tier to read"
            ));
        };
        let output_norm = expert_output_norms.get(index).cloned().flatten();
        sited.push(site_layer(
            plan,
            layout,
            index,
            tiers,
            site.form,
            output_norm,
        )?);
        // While price is missing the policy publishes PRICED=0. The
        // device retains every choice and the site answers with zeros.
        measured[index].bind_cpu_pool(threads.count(), cpu.costs.get(&index));
    }
    Ok((sited, measured.into(), threads))
}

/// Streamed layer `index`'s site layer over its group's tier records
/// (`tiers`, the views the landings convert into, re-addressed with them on
/// a resize), in the form whose arithmetic was qualified.
fn site_layer(
    plan: &ExpertBankPlan,
    layout: &BankLayout<Tensor>,
    index: usize,
    tiers: &[Vec<TierTensor>],
    form: CpuForm,
    output_norm: Option<std::sync::Arc<[f32]>>,
) -> Result<super::SiteLayer, String> {
    use super::{SiteLayer, SiteRecords, SiteScales, SiteTensors};
    let group = plan.layers()[index].group;
    let records = plan.groups()[group].record;
    let mut views = tiers[group].iter().map(|tensor| tensor.records.clone());
    let mut tensor = |record: crate::planning::RecordTensor| -> Result<SiteRecords, String> {
        let [rows, columns] = record.matrix.map(|extent| extent as usize);
        SiteRecords::new(
            views.next().ok_or("a tier holds its record's tensors")?,
            rows,
            columns,
            record.resident,
        )
    };
    let tensors = SiteTensors {
        gate: records.gate.map(&mut tensor).transpose()?,
        up: tensor(records.up)?,
        down: tensor(records.down)?,
    };
    // Each expert's second-level scales of each stack that has them, which
    // the site layer admits (one a layer's expert).
    let scales = |scale: &Option<Tensor>| -> Result<Option<std::sync::Arc<[f32]>>, String> {
        scale
            .as_ref()
            .map(|tensor| {
                let bytes = tensor
                    .read_to_host()
                    .map_err(|error| format!("an expert scale: {error}"))?;
                if bytes.len() % 4 != 0 {
                    return Err(format!(
                        "an expert scale of {} bytes, no whole f32s",
                        bytes.len()
                    ));
                }
                Ok(bytes
                    .chunks_exact(4)
                    .map(|word| f32::from_le_bytes(word.try_into().expect("four bytes")))
                    .collect())
            })
            .transpose()
    };
    let rep = plan.stack_representative(plan.stack_of(index));
    let scales_layer = &layout.layers[rep];
    let scales = SiteScales {
        gate: scales(&scales_layer.expert_scales.gate.clone().flatten())?,
        up: scales(&scales_layer.expert_scales.up)?,
        output_norm,
    };
    let shape = super::SiteShape::of(&form, plan.layers()[index].input_basis)?;
    SiteLayer::over(layout.load.resident.device(), index, group, tensors, scales, shape)
}
