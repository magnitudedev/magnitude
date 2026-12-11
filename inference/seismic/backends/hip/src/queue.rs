use crate::api::{check, Handle, Hip};
use crate::{discover, Device};
use std::{
    ffi::{c_void, CStr},
    ptr,
    rc::Rc,
};

/// A single ordered execution stream, with resources pinned to its device.
pub struct Queue {
    stream: Handle,
    test: Option<seismic_lang::registry::TestDevice>,
    device: Device,
    hip: &'static Hip,
}

impl Queue {
    pub fn open(uuid: [u8; 16]) -> Result<Rc<Self>, String> {
        let hip = Hip::get()?;
        let device = discover()?
            .into_iter()
            .find(|d| d.uuid == uuid)
            .ok_or_else(|| format!("HIP device {uuid:02x?} is not visible"))?;
        let mut stream = ptr::null_mut();
        unsafe {
            check((hip.set_device)(device.ordinal), "hipSetDevice", hip.error)?;
            check(
                (hip.create_stream)(&mut stream, 1),
                "hipStreamCreateWithFlags",
                hip.error,
            )?;
        }
        Ok(Rc::new(Self {
            stream,
            test: seismic_lang::registry::TestDevice::opened(
                seismic_lang::registry::BackendName::Hip,
            ),
            device,
            hip,
        }))
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    fn bind(&self) -> Result<(), String> {
        unsafe {
            check(
                (self.hip.set_device)(self.device.ordinal),
                "hipSetDevice",
                self.hip.error,
            )
        }
    }

    pub fn memory(&self) -> Result<(usize, usize), String> {
        self.bind()?;
        let (mut free, mut total) = (0, 0);
        unsafe {
            check(
                (self.hip.free_memory)(&mut free, &mut total),
                "hipMemGetInfo",
                self.hip.error,
            )?;
        }
        Ok((free, total))
    }

    pub fn synchronize(&self) -> Result<(), String> {
        self.bind()?;
        unsafe {
            check(
                (self.hip.sync)(self.stream),
                "hipStreamSynchronize",
                self.hip.error,
            )
        }
    }

    pub fn allocate(self: &Rc<Self>, bytes: usize) -> Result<Buffer, String> {
        self.try_allocate(bytes)?.ok_or_else(|| {
            let free = self.memory().map(|m| m.0).ok();
            format!("hipMalloc needs {bytes} bytes, out of device memory (available {free:?})")
        })
    }

    /// A capacity-dependent allocation can retry a smaller buffer on hipErrorOutOfMemory.
    pub fn try_allocate(self: &Rc<Self>, bytes: usize) -> Result<Option<Buffer>, String> {
        self.bind()?;
        let mut address = ptr::null_mut();
        let status = unsafe { (self.hip.alloc)(&mut address, bytes) };
        if status == 2 {
            return Ok(None);
        }
        check(status, "hipMalloc", self.hip.error)?;
        Ok(Some(Buffer {
            queue: self.clone(),
            address,
            bytes,
        }))
    }

    /// Load the code object returned by HIPRTC.
    ///
    /// # Safety
    /// The image must be a complete, valid code object. The HIP API takes no image length.
    pub unsafe fn load(self: &Rc<Self>, code: &[u8]) -> Result<Module, String> {
        self.bind()?;
        let mut handle = ptr::null_mut();
        check(
            (self.hip.load)(&mut handle, code.as_ptr().cast()),
            "hipModuleLoadData",
            self.hip.error,
        )?;
        Ok(Module {
            queue: self.clone(),
            handle,
        })
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        if self.bind().is_ok() {
            unsafe { (self.hip.destroy_stream)(self.stream) };
        }
    }
}

pub struct Buffer {
    queue: Rc<Queue>,
    address: Handle,
    bytes: usize,
}

impl Buffer {
    pub fn address(&self) -> *mut c_void {
        self.address
    }

    /// Validate a kernel operand before binding it to this ordered stream.
    pub fn address_on(&self, queue: &Queue, bytes: usize) -> Result<*mut c_void, String> {
        if !ptr::eq(self.queue.as_ref(), queue) {
            return Err("HIP operand belongs to a different stream".into());
        }
        self.range(0, bytes)
    }

    fn range(&self, offset: usize, bytes: usize) -> Result<Handle, String> {
        if offset > self.bytes || bytes > self.bytes - offset {
            return Err(format!(
                "HIP transfer of {bytes} bytes at {offset} exceeds {} bytes",
                self.bytes
            ));
        }
        self.queue.bind()?;
        Ok(self.address.wrapping_byte_add(offset))
    }

    pub fn write(&self, offset: usize, source: &[u8]) -> Result<(), String> {
        let target = self.range(offset, source.len())?;
        let q = &self.queue;
        unsafe {
            check(
                (q.hip.transfer)(target, source.as_ptr().cast(), source.len(), 1, q.stream),
                "hipMemcpyAsync H2D",
                q.hip.error,
            )?
        };
        q.synchronize()
    }

    pub fn read(&self, offset: usize, target: &mut [u8]) -> Result<(), String> {
        let source = self.range(offset, target.len())?;
        let q = &self.queue;
        unsafe {
            check(
                (q.hip.transfer)(
                    target.as_mut_ptr().cast(),
                    source,
                    target.len(),
                    2,
                    q.stream,
                ),
                "hipMemcpyAsync D2H",
                q.hip.error,
            )?
        };
        q.synchronize()
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.queue.bind().is_ok() {
            // hipFree synchronizes pending work on a hipMalloc allocation.
            unsafe { (self.queue.hip.free)(self.address) };
        }
    }
}

pub struct Module {
    queue: Rc<Queue>,
    handle: Handle,
}

impl Module {
    pub fn kernel(&self, name: &CStr) -> Result<Kernel<'_>, String> {
        self.queue.bind()?;
        let hip = self.queue.hip;
        let mut handle = ptr::null_mut();
        unsafe {
            check(
                (hip.function)(&mut handle, self.handle, name.as_ptr()),
                "hipModuleGetFunction",
                hip.error,
            )?
        };
        Ok(Kernel {
            module: self,
            handle,
        })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        if self.queue.bind().is_ok() {
            unsafe {
                (self.queue.hip.sync)(self.queue.stream);
                (self.queue.hip.unload)(self.handle);
            }
        }
    }
}

pub struct Kernel<'a> {
    module: &'a Module,
    handle: Handle,
}

impl Kernel<'_> {
    /// # Safety
    /// Arguments must point to host values of the kernel's declared types and sizes.
    /// Referenced device addresses must belong to this device, cover all bytes the kernel
    /// accesses and stay allocated until its stream completes.
    pub unsafe fn launch(
        &self,
        grid: [u32; 3],
        block: [u32; 3],
        shared: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), String> {
        let q = &self.module.queue;
        q.bind()?;
        check(
            (q.hip.launch)(
                self.handle,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared,
                q.stream,
                args.as_mut_ptr(),
                ptr::null_mut(),
            ),
            "hipModuleLaunchKernel",
            q.hip.error,
        )?;
        if let Some(test) = &q.test {
            test.ran();
        }
        Ok(())
    }
}
