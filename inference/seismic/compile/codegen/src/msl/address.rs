//! Buffer provenance, coherence, address spaces and threadgroup layout.

use super::*;

impl MslState {
    fn buf_ordinal(base: MslU64) -> Option<usize> {
        match base {
            MslU64::Buf(ord)
            | MslU64::Ptr {
                buf_ordinal: ord, ..
            } => Some(ord),
            MslU64::Scalar(_) => None,
        }
    }

    pub(super) fn mark_buf_written(&mut self, base: MslU64) {
        if let Some(ord) = Self::buf_ordinal(base) {
            self.buf_written.insert(ord);
        }
    }

    pub(super) fn mark_buf_for_scope(&mut self, scope: MemScope, base: MslU64) {
        self.mark_buf_written(base);
        match scope {
            MemScope::Subgroup | MemScope::Workgroup => {}
            MemScope::Device => {
                if let Some(ord) = Self::buf_ordinal(base) {
                    self.buf_coherent.insert(ord);
                }
                // `coherent(device)` atomics are legal on Metal 3.1+; only
                // `coherent(system)` / `MemScope::System` require Metal 3.2.
                self.uses_metal_internals = true;
            }
            MemScope::System => {
                if let Some(ord) = Self::buf_ordinal(base) {
                    self.promote_buf_coherence(ord, StorageCoherence::HostVisible);
                }
                self.require_feature(MslFeature::MetalInternalsCoherent, "MemScope::System");
            }
        }
    }

    pub(super) fn atomic_scope_msl(scope: MemScope) -> (&'static str, &'static str) {
        match scope {
            MemScope::Subgroup => ("thread_scope_simdgroup", "device"),
            MemScope::Workgroup => ("thread_scope_threadgroup", "device"),
            MemScope::Device => ("thread_scope_device", "coherent(device) device"),
            // Metal AIR system memory scope (scope 3), matching `streaming/control.h`.
            MemScope::System => ("static_cast<thread_scope>(3)", "coherent(system) device"),
        }
    }

    pub(super) fn atomic_rmw_ptr_qual(&self, scope: MemScope, base: MslU64) -> &'static str {
        if scope == MemScope::System || self.base_coherence(base).is_system_coherent() {
            "coherent(system) device"
        } else if scope == MemScope::Device
            || Self::buf_ordinal(base).is_some_and(|ord| self.buf_coherent.contains(&ord))
        {
            "coherent(device) device"
        } else {
            "device"
        }
    }
    pub(super) fn promote_buf_coherence(&mut self, ord: usize, coherence: StorageCoherence) {
        let entry = &mut self.buf_coherence[ord];
        *entry = entry.merge(coherence);
        if entry.is_system_coherent() {
            self.require_feature(MslFeature::MetalInternalsCoherent, "coherent(system)");
        }
    }

    pub(super) fn base_coherence(&self, base: MslU64) -> StorageCoherence {
        match base {
            MslU64::Buf(ord) => self.buf_coherence[ord],
            MslU64::Ptr {
                id,
                buf_ordinal: ord,
            } => self.buf_coherence[ord].merge(self.ptr_coherence[id as usize]),
            MslU64::Scalar(id) => self.scalar_coherence[id as usize],
        }
    }

    pub(super) fn global_load_qual(&mut self, base: MslU64) -> &'static str {
        match self.base_coherence(base) {
            StorageCoherence::DeviceLocal => "device const",
            StorageCoherence::HostVisible => {
                self.require_feature(
                    MslFeature::MetalInternalsCoherent,
                    "HostVisible coherent(system) load",
                );
                "const coherent(system) device"
            }
            StorageCoherence::Awaited => {
                self.require_feature(
                    MslFeature::MetalInternalsCoherent,
                    "Awaited coherent(system) load",
                );
                "const volatile coherent(system) device"
            }
        }
    }

    pub(super) fn load_global_vector<const N: usize>(
        &mut self,
        base: MslU64,
        byte_offset: MslU32,
    ) -> [MslU32; N] {
        let uniformity = self
            .use_u64(base)
            .join(self.verifier.use_val(ValueKey::new(RegClass::U32, byte_offset.0)));
        let ptr = self.global_byte_ptr_expr(base, byte_offset);
        let qual = self.global_load_qual(base);
        let name = format!("v{N}_{}", self.fresh_tmp());
        self.emit(&format!(
            "const uint{N} {name} = *reinterpret_cast<{qual} uint{N}*>({ptr});"
        ));
        std::array::from_fn(|i| {
            let word = self.fresh_u32(uniformity);
            let component = ['x', 'y', 'z', 'w'][i];
            self.emit_u32(word, &format!("{name}.{component}"));
            word
        })
    }

    pub(super) fn global_store_qual(&mut self, base: MslU64) -> &'static str {
        match self.base_coherence(base) {
            StorageCoherence::DeviceLocal => "device",
            StorageCoherence::HostVisible => {
                self.require_feature(
                    MslFeature::MetalInternalsCoherent,
                    "HostVisible coherent(system) store",
                );
                "coherent(system) device"
            }
            StorageCoherence::Awaited => {
                self.require_feature(
                    MslFeature::MetalInternalsCoherent,
                    "Awaited coherent(system) store",
                );
                "volatile coherent(system) device"
            }
        }
    }

    pub(super) fn buf_ptr_qual(&self, ord: usize) -> &'static str {
        match self.buf_coherence[ord] {
            StorageCoherence::Awaited => "coherent(system) device uint8_t*",
            StorageCoherence::HostVisible => {
                if self.buf_written.contains(&ord) {
                    "coherent(system) device uint8_t*"
                } else {
                    "coherent(system) device const uint8_t*"
                }
            }
            StorageCoherence::DeviceLocal => {
                if self.buf_coherent.contains(&ord) {
                    "coherent(device) device uint8_t*"
                } else if self.buf_written.contains(&ord) {
                    "device uint8_t*"
                } else {
                    "device const uint8_t*"
                }
            }
        }
    }
    pub(super) fn base_expr(&self, base: MslU64) -> String {
        match base {
            MslU64::Buf(ord) => format!("buf_{ord}"),
            MslU64::Ptr { id, .. } => format!("ptr_{id}"),
            MslU64::Scalar(id) => format!("u64_{id}"),
        }
    }

    pub(super) fn global_byte_ptr_expr(&self, base: MslU64, byte_offset: MslU32) -> String {
        let b = self.base_expr(base);
        if let Some(&0) = self.const_u32s.get(&byte_offset.0) {
            b
        } else {
            format!("({b} + u32_{})", byte_offset.0)
        }
    }

    pub(super) fn global_byte_ptr_u64_expr(&self, base: MslU64, byte_offset: MslU64) -> String {
        format!(
            "({} + {})",
            self.base_expr(base),
            self.base_expr(byte_offset)
        )
    }

    pub(super) fn smem_byte_ptr_expr(&self, smem_offset: MslU32) -> String {
        if let Some(&0) = self.const_u32s.get(&smem_offset.0) {
            "smem_arena".to_string()
        } else {
            format!("(smem_arena + u32_{})", smem_offset.0)
        }
    }

    pub(super) fn alloc_smem_bytes(&mut self, name: &str, align: u32, bytes: u32) -> u32 {
        let align = align.max(16);
        assert!(
            align.is_power_of_two(),
            "MSL shared_alloc align must be a power of two, got {align}"
        );
        self.max_smem_align = self.max_smem_align.max(align);
        let rem = self.smem_total_bytes % align;
        let base_off = if rem == 0 {
            self.smem_total_bytes
        } else {
            self.smem_total_bytes + (align - rem)
        };
        let alloc_bytes = bytes.max(16);
        self.smem_total_bytes = base_off + alloc_bytes;
        self.shared_decls
            .push((name.to_string(), base_off, alloc_bytes));
        base_off
    }
}

impl MslState {
    pub(super) fn mark_ptr_system_coherent(&mut self, ptr: MslU64) {
        match ptr {
            MslU64::Buf(ord) => {
                self.promote_buf_coherence(ord, StorageCoherence::Awaited);
            }
            MslU64::Ptr { id, buf_ordinal } => {
                self.promote_buf_coherence(buf_ordinal, StorageCoherence::Awaited);
                self.ptr_coherence[id as usize] =
                    self.ptr_coherence[id as usize].merge(StorageCoherence::Awaited);
            }
            MslU64::Scalar(id) => {
                self.require_feature(
                    MslFeature::MetalInternalsCoherent,
                    "mark_ptr_system_coherent",
                );
                self.scalar_coherence[id as usize] =
                    self.scalar_coherence[id as usize].merge(StorageCoherence::Awaited);
            }
        }
    }
}
