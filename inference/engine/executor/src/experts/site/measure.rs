use crate::experts::source::Records;
use seismic::Tensor;

/// The samples of a request of the most choices a site's measurement takes,
/// each over records no sample of it read before (`measure_site`), where the
/// form's experts hold them.
const SITE_SAMPLES: u64 = 16;

/// A CPU site's pool at `form` on `device`, on records of no model, what the
/// measurement job times (`assessment::CpuCosts`): the workers among the
/// machine's candidates ([`super::Machine::sized`], each timed on a decode
/// request, a row's choices, one row each: the site's stage) and its lines
/// there ([`magnitude_cost_model::CpuLines::measured`]: a request of no entries,
/// the handshake; requests of one expert of one row, of a decode row's
/// choices and of one expert of every decode row), each on a pool of its
/// own, over a layer of its own.
pub(crate) fn measure_cpu_site(charges: &seismic::Charges, form: &crate::assessment::CpuForm) -> Result<crate::assessment::CpuCosts, String> {
    use super::{SiteRecords, SiteScales, SiteTensors};
    let count = (form.choices * SITE_SAMPLES).min(form.experts);
    let records = |record: crate::planning::RecordTensor| -> Result<SiteRecords, String> {
        let shape = [count, record.matrix[0], record.matrix[1]];
        let tensor = Tensor::shared(charges, record.resident, &shape).map_err(|error| format!("a site's records: {error}"))?;
        // Bytes of no value a format reads as a fast case: real work is a
        // model's words, none of them all zero.
        // SAFETY: nothing reads the tensor yet.
        unsafe { tensor.write_shared(0, &vec![0x55; tensor.byte_len() as usize]) }.map_err(|error| format!("a site's records: {error}"))?;
        let views = Records::rows(&tensor, record.record_bytes()?, count)?;
        let [rows, columns] = record.matrix.map(|extent| extent as usize);
        SiteRecords::new(views, rows, columns, record.resident)
    };
    let tensors = SiteTensors { gate: form.record.gate.map(records).transpose()?, up: records(form.record.up)?, down: records(form.record.down)? };
    let shape = super::SiteShape::of(form, form.input_basis.then_some((0, 0)))?;
    let output_norm = shape
        .expert_output_norm
        .map(|_| vec![1.0f32; shape.experts * shape.hidden].into());
    let scales = SiteScales { gate: None, up: None, output_norm };
    let owned = || super::SiteLayer::owned(charges, tensors.clone(), scales.clone(), shape);
    let device = charges.device();
    let machine = super::Machine::site_machine(device.topology(), device.info());
    let experts = shape.choices.min(tensors.up.count());
    let mut lines = std::collections::BTreeMap::new();
    // The sizing sample is already one of the four line samples. Keep
    // each candidate's lines: file reads can cap the pool and a different
    // layer can select a wider pool shared by every visit.
    let preferred = machine.sized(|threads| {
        let stage = std::cell::Cell::new(None);
        let measured = magnitude_cost_model::CpuLines::measured(experts, shape.rows, &|requests| {
            let samples = super::measure_site(owned()?, threads, requests)?;
            let index = requests.iter().position(|&r| r == (experts, 1)).expect("decode operating point");
            stage.set(Some(samples[index]));
            Ok(samples)
        }).map_err(|error| error.to_string())?;
        lines.insert(threads.count(), measured);
        Ok(stage.get().expect("measured operating point"))
    }).map_err(|reason| format!("the expert compute pool could not be sized: {reason}"))?;
    Ok(crate::assessment::CpuCosts { workers: preferred.count(), lines: std::sync::Arc::new(lines) })
}
