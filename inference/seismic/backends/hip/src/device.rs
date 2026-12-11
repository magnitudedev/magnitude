const INTEGRATED: i32 = 16; // hipDeviceAttributeIntegrated
use crate::api::{check, Hip, Properties};

use std::ffi::CStr;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    pub ordinal: i32,
    pub name: String,
    pub uuid: [u8; 16],
    pub pci: String,
    pub architecture: String,
    pub runtime: i32,
    pub integrated: bool,
    pub wave_size: u32,
    pub global_memory: usize,
}

pub fn discover() -> Result<Vec<Device>, String> {
    let hip = Hip::get()?;
    let mut count = 0;
    unsafe { check((hip.count)(&mut count), "hipGetDeviceCount", hip.error)? };
    let mut devices = Vec::new();
    let mut identities = std::collections::HashMap::new();
    for ordinal in 0..count {
        let device = describe(hip, ordinal)?;
        if device.uuid == [0; 16] {
            return Err(format!("HIP device {} has no stable UUID", device.pci));
        }
        if let Some(other) = identities.insert(device.uuid, device.pci.clone()) {
            return Err(format!(
                "HIP devices {other} and {} report the same UUID",
                device.pci
            ));
        }
        devices.push(device);
    }
    Ok(devices)
}

fn describe(hip: &Hip, ordinal: i32) -> Result<Device, String> {
    let mut properties = std::mem::MaybeUninit::<Properties>::zeroed();
    let mut pci = [0; 32];
    unsafe {
        check(
            (hip.properties)(properties.as_mut_ptr(), ordinal),
            "hipGetDevicePropertiesR0600",
            hip.error,
        )?;
        check(
            (hip.pci)(pci.as_mut_ptr(), pci.len() as i32, ordinal),
            "hipDeviceGetPCIBusId",
            hip.error,
        )?;
        let mut runtime = 0;
        let mut integrated = 0;
        check(
            (hip.version)(&mut runtime),
            "hipRuntimeGetVersion",
            hip.error,
        )?;
        check(
            (hip.attribute)(&mut integrated, INTEGRATED, ordinal),
            "hipDeviceGetAttribute(integrated)",
            hip.error,
        )?;
        let props = properties.assume_init();
        Ok(Device {
            runtime,
            integrated: integrated != 0,
            ordinal,
            name: CStr::from_ptr(props.name.as_ptr())
                .to_string_lossy()
                .into_owned(),
            uuid: props.uuid,
            pci: CStr::from_ptr(pci.as_ptr()).to_string_lossy().into_owned(),
            architecture: CStr::from_ptr(props.architecture.as_ptr())
                .to_string_lossy()
                .into_owned(),
            wave_size: props.wave_size as u32,
            global_memory: props.global_memory,
        })
    }
}
