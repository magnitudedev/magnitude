//! One fixture for dense, stored-key, and two-plane KV. The history
//! tensors below are the physical planes passed straight to dispatch.
#![allow(dead_code)]
#[path = "../rounding_model/mod.rs"]
mod key_codes;
use magnitude_kernels::entries::{attention_append as append, attention_kv as kv};
use seismic::kernel::{DispatchEncoder, KernelEntry, RowRegime};
use seismic::{Device, Element, PrecisionContract, SlabRegion, Tensor};

pub struct Input<'a> {
    pub m: usize,
    pub t: usize,
    pub kv: usize,
    pub g: usize,
    pub p: usize,
    pub s: usize,
    pub i: usize,
    pub u: usize,
    pub r: usize,
    pub slab: usize,
    pub adjacent: bool,
    pub trailing: bool,
    pub inverse: bool,
    pub stored: bool,
    pub rounded: bool,
    pub softplus: bool,
    pub q: &'a [f32],
    pub gate: &'a [f32],
    pub key: &'a [f32],
    pub value: &'a [f32],
    pub qn: &'a [f32],
    pub kn: &'a [f32],
    pub vn: &'a [f32],
    pub sinks: &'a [f32],
    pub components: &'a [i32],
    pub freq: &'a [f32],
    pub amp: Vec<f32>,
    pub coords: &'a [i32],
    pub visible: &'a [i32],
    pub fresh: &'a [i32],
    pub destinations: &'a [i32],
    pub selection: &'a [u32],
    pub block: usize,
    pub picks: &'a [i32],
    pub selected: &'a [f32],
    pub selected_slab: usize,
    pub hk: &'a [f32],
    pub hv: &'a [f32],
    pub eps: f32,
    pub scale: f32,
}

pub struct Plane {
    pub element: Element,
    pub width: usize,
    pub bytes: Vec<u8>,
}
pub fn bf_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&x| {
            ((seismic_lang::registry::bf16_round(x).to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect()
}
pub fn bf_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|x| f32::from_bits((u16::from_le_bytes(x.try_into().unwrap()) as u32) << 16))
        .collect()
}

pub fn range(charges: &seismic::Charges, shape: &[u64], pairs: &[i32]) -> Tensor {
    let encoded = pairs
        .chunks_exact(2)
        .flat_map(|pair| {
            let lo = u32::try_from(pair[0]).unwrap();
            let hi = u32::try_from(pair[1]).unwrap();
            assert!(lo <= hi);
            (lo as u64 | (hi as u64) << 32).to_le_bytes()
        })
        .collect::<Vec<_>>();
    Tensor::from_host(charges, Element::u64(), shape, &encoded).unwrap()
}

pub fn slabs(
    device: &Device,
    rows: usize,
    slab: usize,
    heads: usize,
    planes: &[Plane],
    reuse: bool,
) -> (seismic::SlabTensor, Vec<Tensor>) {
    let regions = planes
        .iter()
        .map(|p| SlabRegion {
            element: p.element,
            row_shape: vec![heads as u64, p.width as u64],
        })
        .collect::<Vec<_>>();
    let storage = crate::common::slab_tensor(device, slab as u64, rows as u64, &regions);
    let n = rows.div_ceil(slab);
    for j in 0..n {
        assert_eq!(storage.add_slab(seismic::SlabFill::Zeroed).unwrap(), j);
    }
    if reuse {
        assert!(n >= 3);
        storage.free_slab(1).unwrap();
        assert_eq!(storage.add_slab(seismic::SlabFill::Zeroed).unwrap(), 1);
    }
    for (idx, p) in planes.iter().enumerate() {
        let stride = p.bytes.len() / rows;
        for start in (0..rows).step_by(slab) {
            let end = (start + slab).min(rows);
            storage
                .region_rows(idx, start as u64, (end - start) as u64)
                .unwrap()
                .write_from_host(&p.bytes[start * stride..end * stride])
                .unwrap();
        }
    }
    let tensors = (0..planes.len())
        .map(|i| storage.logical_region(i).unwrap())
        .collect();
    (storage, tensors)
}
#[derive(PartialEq, Eq, Debug)]
pub struct Observed {
    pub out: Vec<u8>,
    pub history: Vec<Vec<u8>>,
}
impl Observed {
    pub fn dense(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        (
            bf_values(&self.out),
            bf_values(&self.history[0]),
            self.history.get(1).map_or_else(Vec::new, |x| bf_values(x)),
        )
    }
}
pub fn execute<E: KernelEntry>(
    device: &Device,
    spec: &E::Spec,
    regime: RowRegime,
    enc: &DispatchEncoder<'_>,
) {
    let kernel = device.prepare_kernel_with_regime::<E>(spec, regime).unwrap();
    let mut batch = device.batch();
    batch
        .enqueue_encoded(&kernel.bind_encoded(enc).unwrap(), enc)
        .unwrap();
    batch
        .submit_with_charges(&seismic::Charges::tally(device))
        .unwrap()
        .wait()
        .unwrap();
}
impl Input<'_> {
    pub fn width(&self) -> usize {
        2 * self.p + self.s
    }
    pub fn regime(&self) -> RowRegime {
        crate::evaluate::row_regime(self.m)
    }
    fn spec(&self, affine: bool) -> kv::Spec {
        let a = Element::bf16();
        kv::Spec {
            a,
            k: if affine {
                Element::named("AffineK8").unwrap()
            } else {
                a
            },
            v: if affine {
                Element::named("AffineV4").unwrap()
            } else {
                a
            },
            rotary_layout: if self.adjacent {
                kv::RotaryLayout::Adjacent
            } else {
                kv::RotaryLayout::HalfSplit
            },
            rotary_placement: if self.trailing {
                kv::RotaryPlacement::Trailing
            } else {
                kv::RotaryPlacement::Leading
            },
            output_rotary: self.inverse,
            stored_key_value: self.stored,
            key_rounding: self.rounded,
            gate_fn: if self.softplus {
                kv::GateFunction::Softplus
            } else {
                kv::GateFunction::Sigmoid
            },
            interleaved_gate: self.i > 0,
            has_gate: self.u > 0,
            has_fresh_k: !self.key.is_empty(),
            has_fresh_v: !self.value.is_empty() && !self.stored,
            has_query_norm: !self.qn.is_empty(),
            has_key_norm: !self.kn.is_empty(),
            has_value_norm: !self.vn.is_empty(),
            has_sinks: !self.sinks.is_empty(),
            has_selection: !self.selection.is_empty(),
            has_selected_rows: !self.picks.is_empty(),
            has_selected: !self.selected.is_empty(),
            has_history_v: !self.stored,
            precision: PrecisionContract::Exact,
        }
    }
    pub fn dense(
        &self,
        device: &Device,
        regime: RowRegime,
        append_only: bool,
        reuse: bool,
    ) -> Observed {
        let plane = |v: &[f32]| Plane {
            element: Element::bf16(),
            width: self.width(),
            bytes: bf_bytes(v),
        };
        let mut planes = vec![plane(self.hk)];
        if !self.stored {
            planes.push(plane(self.hv));
        }
        self.dispatch(device, regime, append_only, &planes, reuse)
    }
    pub fn dispatch(
        &self,
        device: &Device,
        regime: RowRegime,
        append_only: bool,
        planes: &[Plane],
        reuse: bool,
    ) -> Observed {
        let affine = planes.len() == 4;
        let spec = self.spec(affine);
        let c = seismic::Charges::tally(device);
        let (m, kv, g, w, p) = (self.m, self.kv, self.g, self.width(), self.p);
        let (words, ks, ts) = (
            self.selection.len() / m,
            self.picks.len() / m,
            self.selected.len() / (kv * w),
        );
        let upload = |e, shape: &[usize], bytes: &[u8]| {
            Tensor::from_host(
                &c,
                e,
                &shape.iter().map(|x| *x as u64).collect::<Vec<_>>(),
                bytes,
            )
            .unwrap()
        };
        let bf = |shape: &[usize], v: &[f32]| upload(Element::bf16(), shape, &bf_bytes(v));
        let floats = |shape: &[usize], v: &[f32]| {
            upload(
                Element::f32(),
                shape,
                &v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
            )
        };
        let ints = |shape: &[usize], v: &[i32]| {
            upload(
                Element::i32(),
                shape,
                &v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
            )
        };
        let words_t = |shape: &[usize], v: &[u32]| {
            upload(
                Element::u32(),
                shape,
                &v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
            )
        };
        let q = bf(&[m, kv, g, w + self.i], self.q);
        let gate = spec.has_gate.then(|| bf(&[m, kv, g, self.u], self.gate));
        let fk = spec.has_fresh_k.then(|| bf(&[m, kv, w], self.key));
        let fv = spec.has_fresh_v.then(|| bf(&[m, kv, w], self.value));
        let qn = spec.has_query_norm.then(|| floats(&[w], self.qn));
        let kn = spec.has_key_norm.then(|| floats(&[w], self.kn));
        let vn = spec.has_value_norm.then(|| floats(&[w], self.vn));
        let sinks = spec.has_sinks.then(|| floats(&[kv, g], self.sinks));
        let components = words_t(
            &[p],
            &self
                .components
                .iter()
                .map(|x| u32::try_from(*x).unwrap())
                .collect::<Vec<_>>(),
        );
        let frequencies = floats(&[p], self.freq);
        let amplitudes = floats(&[p], &self.amp);
        let coordinates = ints(&[m, 4], self.coords);
        let destinations = ints(&[m], self.destinations);
        let visible = range(&c, &[m as u64, self.r as u64], self.visible);
        let fresh = range(&c, &[m as u64], self.fresh);
        let selection = spec
            .has_selection
            .then(|| words_t(&[m, words], self.selection));
        let selected_rows = spec.has_selected_rows.then(|| ints(&[m, ks], self.picks));
        let selected = spec.has_selected.then(|| {
            slabs(
                device,
                ts,
                self.selected_slab,
                kv,
                &[Plane {
                    element: spec.a,
                    width: w,
                    bytes: bf_bytes(self.selected),
                }],
                false,
            )
        });
        let (_storage, history) = slabs(device, self.t, self.slab, kv, planes, reuse);
        let out = Tensor::zeros(&c, spec.a, &[m as u64, kv as u64, g as u64, w as u64]).unwrap();
        let mut enc = DispatchEncoder::with_capacity(32, 0);
        enc.push_dim("S", self.s as u64);
        if !append_only {
            for (name, n) in [
                ("I", self.i),
                ("U", self.u),
                ("B", words),
                ("KS", ks),
                ("TS", ts),
            ] {
                enc.push_dim(name, n as u64);
            }
            enc.push_tensor("q", &q, false);
            enc.push_opt_tensor("gate", gate.as_ref(), false);
            enc.push_opt_tensor("query_norm", qn.as_ref(), false);
            enc.push_opt_tensor("sinks", sinks.as_ref(), false);
            enc.push_tensor("visible", &visible, false);
            enc.push_tensor("fresh", &fresh, false);
            enc.push_opt_tensor("selection", selection.as_ref(), false);
            enc.push_opt_tensor("selected_rows", selected_rows.as_ref(), false);
            enc.push_opt_tensor("selected", selected.as_ref().map(|(_, t)| &t[0]), false);
            enc.push_scalar_u32("block_rows", self.block as u32);
            enc.push_scalar_u32("selected_slab_rows", self.selected_slab as u32);
            enc.push_scalar_f32("scale", self.scale);
            enc.push_tensor("out", &out, true);
            enc.push_opt_tensor("fresh_k", fk.as_ref(), false);
        } else {
            enc.push_tensor("fresh_k", fk.as_ref().unwrap(), false);
        }
        enc.push_opt_tensor("fresh_v", fv.as_ref(), false);
        enc.push_opt_tensor("key_norm", kn.as_ref(), false);
        enc.push_opt_tensor("value_norm", vn.as_ref(), false);
        enc.push_tensor("rotary_components", &components, false);
        enc.push_tensor("rotary_frequencies", &frequencies, false);
        enc.push_tensor("rotary_amplitudes", &amplitudes, false);
        enc.push_tensor("coordinates", &coordinates, false);
        enc.push_tensor("destinations", &destinations, false);
        if affine {
            enc.push_kv_planes("history_k", &history[0], &history[1], true);
            enc.push_kv_planes("history_v", &history[2], &history[3], true);
        } else {
            enc.push_tensor("history_k", &history[0], true);
            enc.push_opt_tensor("history_v", history.get(1), true);
        }
        enc.push_scalar_u32("slab_rows", self.slab as u32);
        enc.push_scalar_f32("eps", self.eps);
        let law = if self.rounded { key_codes::WINDOW } else { key_codes::NONE };
        enc.push_scalar_i32("block", law.block);
        enc.push_scalar_i32("element", law.element);
        enc.push_scalar_i32("rounding_scale", law.scale);
        enc.push_scalar_f32("amax_floor", law.amax_floor);
        if append_only {
            let spec = self.append_spec(spec);
            execute::<append::Entry>(device, &spec, regime, &enc)
        } else {
            execute::<kv::Entry>(device, &spec, regime, &enc)
        }
        Observed {
            out: if append_only {
                vec![]
            } else {
                out.read_to_host().unwrap()
            },
            history: history.iter().map(|t| t.read_to_host().unwrap()).collect(),
        }
    }

    fn append_spec(&self, spec: kv::Spec) -> append::Spec {
        append::Spec {
            a: spec.a,
            k: spec.k,
            v: spec.v,
            rotary_layout: if self.adjacent {
                append::RotaryLayout::Adjacent
            } else {
                append::RotaryLayout::HalfSplit
            },
            rotary_placement: if self.trailing {
                append::RotaryPlacement::Trailing
            } else {
                append::RotaryPlacement::Leading
            },
            stored_key_value: self.stored,
            key_rounding: self.rounded,
            has_fresh_v: spec.has_fresh_v,
            has_key_norm: spec.has_key_norm,
            has_value_norm: spec.has_value_norm,
            has_history_v: spec.has_history_v,
            precision: spec.precision,
        }
    }

    pub fn portable(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        self.portable_body(false)
    }

    pub fn portable_append(&self) -> (Vec<f32>, Vec<f32>) {
        let (_, k, v) = self.portable_body(true);
        (k, v)
    }

    fn portable_body(&self, append_only: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        use crate::evaluate::{
            activation, f32_arg, floats, i32_arg, portable, ranges, read_floats, signed, u32_arg, unsigned,
            zeros,
        };
        use seismic_lang::types::DType;
        use seismic_loop_ir::{InterpArg, InterpTensor};
        let spec = self.spec(false);
        let (m, kv, g, w, p) = (self.m, self.kv, self.g, self.width(), self.p);
        let (words, ks, ts) = (
            self.selection.len() / m,
            self.picks.len() / m,
            self.selected.len() / (kv * w),
        );
        let law = if self.rounded { key_codes::WINDOW } else { key_codes::NONE };
        let mut args = vec![
            ("q", activation(spec.a, [m, kv, g, w + self.i], self.q)),
            ("rotary_components", unsigned([p], self.components)),
            ("rotary_frequencies", floats([p], self.freq)),
            ("rotary_amplitudes", floats([p], &self.amp)),
            ("coordinates", signed([m, 4], self.coords)),
            ("visible", ranges([m, self.r], self.visible)),
            ("fresh", ranges([m], self.fresh)),
            ("destinations", signed([m], self.destinations)),
            ("history_k", activation(spec.a, [self.t, kv, w], self.hk)),
            ("slab_rows", u32_arg(self.slab as u32)),
            ("selected_slab_rows", u32_arg(self.selected_slab as u32)),
            ("block_rows", u32_arg(self.block as u32)),
            ("eps", f32_arg(self.eps)),
            ("block", i32_arg(law.block)),
            ("element", i32_arg(law.element)),
            ("rounding_scale", i32_arg(law.scale)),
            ("amax_floor", f32_arg(law.amax_floor)),
            ("scale", f32_arg(self.scale)),
            ("out", zeros(DType::BF16, [m, kv, g, w])),
        ];
        if spec.has_gate {
            args.push(("gate", activation(spec.a, [m, kv, g, self.u], self.gate)));
        }
        if spec.has_fresh_k {
            args.push(("fresh_k", activation(spec.a, [m, kv, w], self.key)));
        }
        if spec.has_fresh_v {
            args.push(("fresh_v", activation(spec.a, [m, kv, w], self.value)));
        }
        for (name, values) in [
            ("query_norm", self.qn),
            ("key_norm", self.kn),
            ("value_norm", self.vn),
        ] {
            if !values.is_empty() {
                args.push((name, floats([w], values)));
            }
        }
        if spec.has_sinks {
            args.push(("sinks", floats([kv, g], self.sinks)));
        }
        if spec.has_selection {
            args.push((
                "selection",
                InterpArg::Tensor(InterpTensor::from_u32(vec![m, words], self.selection)),
            ));
        }
        if spec.has_selected_rows {
            args.push(("selected_rows", signed([m, ks], self.picks)));
        }
        if spec.has_selected {
            args.push(("selected", activation(spec.a, [ts, kv, w], self.selected)));
        }
        let mut output = vec!["out", "history_k"];
        if spec.has_history_v {
            args.push(("history_v", activation(spec.a, [self.t, kv, w], self.hv)));
            output.push("history_v");
        }
        if append_only {
            let out = portable::<append::Entry>(
                &self.append_spec(spec),
                &[("M", m), ("T", self.t), ("KV", kv), ("P", p), ("S", self.s)],
                args,
                &output[1..],
            );
            return (
                Vec::new(),
                read_floats(&out["history_k"]),
                out.get("history_v").map_or_else(Vec::new, read_floats),
            );
        }
        let out = portable::<kv::Entry>(
            &spec,
            &[
                ("M", m),
                ("T", self.t),
                ("KV", kv),
                ("G", g),
                ("P", p),
                ("S", self.s),
                ("I", self.i),
                ("U", self.u),
                ("R", self.r),
                ("B", words),
                ("KS", ks),
                ("TS", ts),
            ],
            args,
            &output,
        );
        (
            read_floats(&out["out"]),
            read_floats(&out["history_k"]),
            out.get("history_v").map_or_else(Vec::new, read_floats),
        )
    }
}
