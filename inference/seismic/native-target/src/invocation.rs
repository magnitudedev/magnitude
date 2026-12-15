//! Caller-side device and tensor descriptors for target bindings.

use seismic_lang::ids::RepresentationId;

/// A caller-side tensor descriptor, as generated bindings present it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDescriptor {
    pub device: DeviceIdentity,
    pub representation: RepresentationId,
    pub extents: Vec<u64>,
    pub strides: Vec<u64>,
    /// The identity of the storage the view lies in, and its byte range
    /// there: what identifies the tensor's storage to its holders (a host
    /// binding's validity gate keys on it). Binding is checked by the
    /// bytes the runtime binds, not by this.
    pub allocation: u64,
    pub byte_offset: u64,
    pub byte_len: u64,
}

/// Opaque identity of an opened device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceIdentity(pub u64);

#[cfg(test)]
mod descriptor_tests {
    use super::*;

    fn valid_tensor_descriptor(tensor: &TensorDescriptor) -> bool {
        seismic_lang::registry::valid_concrete_view(
            tensor.representation,
            &tensor.extents,
            &tensor.strides,
            tensor.byte_offset,
            tensor.byte_len,
        )
    }

    #[test]
    fn admitted_strided_descriptor_has_an_exact_aligned_footprint() {
        let descriptor = TensorDescriptor {
            device: DeviceIdentity(1),
            representation: seismic_lang::registry::dense(seismic_lang::types::DType::F32),
            extents: vec![2, 3],
            strides: vec![1, 2],
            allocation: 7,
            byte_offset: 4,
            byte_len: 24,
        };
        assert!(valid_tensor_descriptor(&descriptor));
        assert!(!valid_tensor_descriptor(&TensorDescriptor {
            byte_len: 20,
            ..descriptor.clone()
        }));
        assert!(!valid_tensor_descriptor(&TensorDescriptor {
            byte_offset: 2,
            ..descriptor.clone()
        }));
        assert!(!valid_tensor_descriptor(&TensorDescriptor {
            strides: vec![u64::MAX, 2],
            ..descriptor.clone()
        }));
        assert!(!valid_tensor_descriptor(&TensorDescriptor {
            byte_offset: u64::MAX - 3,
            ..descriptor
        }));
    }
}
