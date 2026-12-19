//! Lease dedicated, charged handoff tensors across adjacent packed waves.
//! Only the successful, fenced and recycled path returns the lease. An
//! unfenced upload remains pinned by the existing quarantine references.
//! Graph outputs and model memory are never eligible as destinations.
use seismic::{Charges, Element, Tensor};
use std::sync::OnceLock;

const LIMIT: u64 = 4 << 20;

pub(super) fn enabled() -> bool {
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| std::env::var_os("MAGNITUDE_MESH_BRIDGE_SLOTS").as_deref()
        == Some(std::ffi::OsStr::new("1")))
}

#[derive(Default)]
pub(super) struct Lease {
    slots: [[Option<Tensor>; 2]; 2],
    hits: u64,
    allocated: u64,
    bytes: u64,
    failures: u64,
}

impl Lease {
    pub(super) fn upload(
        &mut self, rank: usize, aux: bool, charges: &Charges,
        source: &Tensor, bytes: &[u8],
    ) -> Result<Tensor, String> {
        let create = || Tensor::from_host(charges, Element::f32(), source.extents(), bytes)
            .map_err(|e| format!("stage activation upload: {e}"));
        if rank > 1 || source.element()!=Element::f32()
            || source.byte_len()!=bytes.len() as u64 || bytes.is_empty() || source.byte_len()>LIMIT {
            return create();
        }
        let slot = &mut self.slots[rank][usize::from(aux)];
        if let Some(mut prior) = slot.take() {
            if prior.belongs_to(&charges.device()) && prior.element()==Element::f32()
                && prior.extents()==source.extents() && prior.storage_bytes()==source.byte_len()
                && prior.byte_len()==source.byte_len() && !prior.shares_allocation(source) {
                // The API enforces exclusive access. Never expose an old or
                // partly written tensor when a copy fails.
                if let Err(e)=prior.write_from_host(bytes) {
                    self.failures+=1;
                    return Err(format!("stage activation overwrite: {e}"));
                }
                self.hits+=1;
                self.bytes+=source.byte_len();
                *slot=Some(prior.clone());
                return Ok(prior);
            }
        }
        let dst=create()?;
        if dst.storage_bytes()<=LIMIT && dst.storage_bytes()==source.byte_len() {
            *slot=Some(dst.clone());
            self.allocated+=1;
        }
        Ok(dst)
    }
    pub(super) fn report(&self, round: u64) {
        if round<=3 || round%64==1 {
            let held:u64=self.slots.iter().flatten().flatten().map(Tensor::storage_bytes).sum();
            eprintln!("mesh-opt-bridge-slots round={round} rewrites={} allocated={} held={} rewritten_bytes={} errors={}",
                self.hits,self.allocated,held,self.bytes,self.failures);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cpu()->Charges {
        Charges::tally(&crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),seismic::BackendName::Cpu).unwrap())
    }
    #[test]
    fn mesh_r19_exact_slot_overwrite_refreshes_every_byte() {
        let dev=cpu();
        let mut lease=Lease::default();
        for rows in [14u64,16] {
            for i in 0..4 {
                let bytes=vec![i+1;rows as usize*4*24];
                let src=Tensor::from_host(&dev,Element::f32(),&[rows,24],&bytes).unwrap();
                let dst=lease.upload(1,false,&dev,&src,&bytes).unwrap();
                assert!(!dst.shares_allocation(&src));
                assert_eq!(dst.read_to_host().unwrap(),bytes);
            }
        }
        assert_eq!((lease.allocated,lease.hits),(2,6));
    }
    #[test]
    fn mesh_r19_rank_and_auxiliary_slots_never_alias() {
        let dev=cpu();
        let mut lease=Lease::default();
        let data=vec![34;256];
        let src=Tensor::from_host(&dev,Element::f32(),&[16,4],&data).unwrap();
        let mut owned:Vec<Tensor>=vec![];
        for i in 0..4 {
            let dst=lease.upload(i/2,i%2==1,&dev,&src,&data).unwrap();
            assert!(!owned.iter().any(|x| x.shares_allocation(&dst)));
            owned.push(dst);
        }
        assert_eq!(lease.allocated,4);
        let x=lease.upload(0,false,&dev,&owned[0],&data).unwrap();
        assert!(!x.shares_allocation(&owned[0]));
        assert_eq!(lease.allocated,5);
    }
    #[test]
    fn mesh_r19_failed_or_abandoned_wave_loses_lease() {
        let mut retained=Lease::default();
        let dev=cpu();
        let data=vec![77;256];
        let src=Tensor::from_host(&dev,Element::f32(),&[16,4],&data).unwrap();
        let old=retained.upload(1,false,&dev,&src,&data).unwrap();
        let wave=std::mem::take(&mut retained);
        drop(wave);
        let next=retained.upload(1,false,&dev,&src,&data).unwrap();
        assert!(!old.shares_allocation(&next));
        assert_eq!(retained.hits,0);
    }
}
