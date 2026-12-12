//! CUDA Driver API + cuBLAS wrapper for `q4x-cuda`.
//!
//! One primary context + non-blocking streams per GPU, RAII device buffers (`Buf`),
//! pinned mapped write-combined host buffers (`HostBuf`), cuBLAS FP16/BF16/FP32 GEMMs,
//! and CUDA 13.5-compatible `cuStreamWaitValue32_v2` / `cuStreamWriteValue32_v2` ops.

#![allow(clippy::missing_safety_doc)]

use anyhow::{bail, Result};
use cudarc::cublas::sys as cb;
use cudarc::driver::sys as cu;
use std::cell::Cell;
use std::ffi::{c_void, CStr, CString};

pub fn check(r: cu::CUresult, what: &str) -> Result<()> {
    if r == cu::CUresult::CUDA_SUCCESS {
        return Ok(());
    }
    let mut msg: *const std::ffi::c_char = std::ptr::null();
    unsafe { cu::cuGetErrorString(r, &mut msg) };
    let text = if msg.is_null() {
        format!("{r:?}")
    } else {
        unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned()
    };
    bail!("{what}: {text}")
}

const KERNEL_IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/q4x.fatbin"));

/// Device memory buffer, freed automatically on drop.
pub struct Buf {
    pub ptr: u64,
    pub bytes: usize,
    ctx: cu::CUcontext,
}

unsafe impl Send for Buf {}

impl Buf {
    pub fn empty(ctx: cu::CUcontext) -> Self {
        Self {
            ptr: 0,
            bytes: 0,
            ctx,
        }
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = cu::cuCtxSetCurrent(self.ctx);
                CURRENT_CTX.with(|c| c.set(self.ctx as usize));
                let _ = cu::cuMemFree_v2(self.ptr);
            }
        }
    }
}

/// Pinned, portable, device-mapped host memory (optionally write-combined).
/// Directly accessible from both GPU0 (PCIe 4.0 x16) and GPU1 (PCIe 3.0 x4) via `dev_ptr`
/// without `cuMemcpyAsync` — validated at 24.2 us/hop (4 KB) and 37.5 us/hop (32 KB) on .102.
pub struct HostBuf {
    host: *mut u8,
    pub dev_ptr: u64,
    pub bytes: usize,
}

unsafe impl Send for HostBuf {}
unsafe impl Sync for HostBuf {}

impl HostBuf {
    /// Allocate pinned portable device-mapped host memory.
    /// `write_combined = true` uses `CU_MEMHOSTALLOC_WRITECOMBINED` (fastest GPU-to-GPU exchange).
    pub fn new(bytes: usize, write_combined: bool) -> Result<Self> {
        let mut p: *mut c_void = std::ptr::null_mut();
        let mut flags = cu::CU_MEMHOSTALLOC_PORTABLE | cu::CU_MEMHOSTALLOC_DEVICEMAP;
        if write_combined {
            flags |= cu::CU_MEMHOSTALLOC_WRITECOMBINED;
        }
        let alloc_bytes = bytes.max(64);
        let mut dev_ptr: u64 = 0;
        unsafe {
            check(
                cu::cuMemHostAlloc(&mut p, alloc_bytes, flags),
                "cuMemHostAlloc",
            )?;
            std::ptr::write_bytes(p as *mut u8, 0, alloc_bytes);
            check(
                cu::cuMemHostGetDevicePointer_v2(&mut dev_ptr, p, 0),
                "cuMemHostGetDevicePointer_v2",
            )?;
        }
        Ok(Self {
            host: p as *mut u8,
            dev_ptr,
            bytes: alloc_bytes,
        })
    }

    pub fn host_ptr(&self) -> *mut u8 {
        self.host
    }

    pub fn as_slice<T: Copy>(&self) -> &[T] {
        let n = self.bytes / std::mem::size_of::<T>();
        unsafe { std::slice::from_raw_parts(self.host as *const T, n) }
    }

    pub fn as_mut_slice<T: Copy>(&mut self) -> &mut [T] {
        let n = self.bytes / std::mem::size_of::<T>();
        unsafe { std::slice::from_raw_parts_mut(self.host as *mut T, n) }
    }
}

impl Drop for HostBuf {
    fn drop(&mut self) {
        if !self.host.is_null() {
            unsafe {
                let _ = cu::cuMemFreeHost(self.host as *mut c_void);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct Kernel(cu::CUfunction);
unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

#[derive(Clone, Copy)]
pub struct Event(cu::CUevent);
unsafe impl Send for Event {}

/// Instantiated CUDA Graph executable, freed automatically on drop.
pub struct GraphExec {
    exec: cu::CUgraphExec,
    ctx: cu::CUcontext,
}

unsafe impl Send for GraphExec {}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            unsafe {
                let _ = cu::cuCtxSetCurrent(self.ctx);
                CURRENT_CTX.with(|c| c.set(self.ctx as usize));
                let _ = cu::cuGraphExecDestroy(self.exec);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Arg {
    P(u64),
    I(i32),
    U(u32),
    U64(u64),
    F(f32),
}

pub struct Gpu {
    pub ordinal: i32,
    pub name: String,
    pub sms: usize,
    pub arch: u32,
    pub ctx: cu::CUcontext,
    pub stream: cu::CUstream,
    pub side: cu::CUstream,
    pub d2h: cu::CUstream,
    module: cu::CUmodule,
    moe16: Cell<cu::CUmodule>,
    blas: Cell<cb::cublasHandle_t>,
}

unsafe impl Send for Gpu {}

thread_local! {
    static CURRENT_CTX: Cell<usize> = const { Cell::new(0) };
}

impl Gpu {
    pub fn count() -> Result<i32> {
        let mut n = 0;
        unsafe {
            check(cu::cuInit(0), "cuInit")?;
            check(cu::cuDeviceGetCount(&mut n), "cuDeviceGetCount")?;
        }
        Ok(n)
    }

    pub fn new(ordinal: i32) -> Result<Self> {
        if KERNEL_IMAGE.is_empty() {
            bail!("q4x-cuda built without embedded CUDA fatbin (missing --features cuda)");
        }
        unsafe {
            check(cu::cuInit(0), "cuInit")?;
            let mut dev = 0;
            check(cu::cuDeviceGet(&mut dev, ordinal), "cuDeviceGet")?;
            let mut ctx = std::ptr::null_mut();
            check(
                cu::cuDevicePrimaryCtxRetain(&mut ctx, dev),
                "cuDevicePrimaryCtxRetain",
            )?;
            check(cu::cuCtxSetCurrent(ctx), "cuCtxSetCurrent")?;
            CURRENT_CTX.with(|c| c.set(ctx as usize));

            let mut name_buf = [0 as std::ffi::c_char; 256];
            check(
                cu::cuDeviceGetName(name_buf.as_mut_ptr(), 256, dev),
                "cuDeviceGetName",
            )?;
            let name = CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned();

            let attr = |a| -> Result<i32> {
                let mut v = 0;
                check(cu::cuDeviceGetAttribute(&mut v, a, dev), "cuDeviceGetAttribute")?;
                Ok(v)
            };
            use cu::CUdevice_attribute::*;
            let major = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
            let minor = attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
            let sms = attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as usize;

            let mut stream = std::ptr::null_mut();
            check(
                cu::cuStreamCreate(
                    &mut stream,
                    cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32,
                ),
                "cuStreamCreate(main)",
            )?;
            let mut side = std::ptr::null_mut();
            check(
                cu::cuStreamCreate(
                    &mut side,
                    cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32,
                ),
                "cuStreamCreate(side)",
            )?;
            let mut d2h = std::ptr::null_mut();
            check(
                cu::cuStreamCreate(
                    &mut d2h,
                    cu::CUstream_flags::CU_STREAM_NON_BLOCKING as u32,
                ),
                "cuStreamCreate(d2h)",
            )?;

            let module = Self::load_module(KERNEL_IMAGE)?;
            let mut blas_h = std::ptr::null_mut();
            let st = cb::cublasCreate_v2(&mut blas_h);
            if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                let (mut free_b, mut total_b) = (0usize, 0usize);
                let _ = cu::cuMemGetInfo_v2(&mut free_b, &mut total_b);
                bail!(
                    "cublasCreate_v2(gpu{ordinal}): {st:?} (free={} MB / total={} MB)",
                    free_b / (1024 * 1024),
                    total_b / (1024 * 1024)
                );
            }
            let st2 = cb::cublasSetStream_v2(blas_h, stream.cast());
            if st2 != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                bail!("cublasSetStream_v2(gpu{ordinal}): {st2:?}");
            }

            Ok(Self {
                ordinal,
                name,
                sms,
                arch: (major * 10 + minor) as u32,
                ctx,
                stream,
                side,
                d2h,
                module,
                moe16: Cell::new(std::ptr::null_mut()),
                blas: Cell::new(blas_h),
            })
        }
    }

    #[inline]
    pub fn bind(&self) {
        let want = self.ctx as usize;
        CURRENT_CTX.with(|c| {
            if c.get() != want {
                unsafe {
                    let _ = cu::cuCtxSetCurrent(self.ctx);
                }
                c.set(want);
            }
        });
    }

    fn load_module(image: &[u8]) -> Result<cu::CUmodule> {
        unsafe {
            // Ensure 8-byte alignment for cuModuleLoadData
            let mut aligned = vec![0u64; image.len().div_ceil(8)];
            std::slice::from_raw_parts_mut(aligned.as_mut_ptr() as *mut u8, image.len())
                .copy_from_slice(image);
            let mut module = std::ptr::null_mut();
            check(
                cu::cuModuleLoadData(&mut module, aligned.as_ptr() as *const c_void),
                "cuModuleLoadData",
            )?;
            Ok(module)
        }
    }

    pub fn kernel(&self, name: &str) -> Result<Kernel> {
        self.module_kernel(self.module, name)
    }

    pub(crate) fn moe16_kernel(&self, name: &str) -> Result<Kernel> {
        self.bind();
        if self.moe16.get().is_null() {
            let image = include_bytes!(concat!(env!("OUT_DIR"), "/moe16.fatbin"));
            self.moe16.set(Self::load_module(image)?);
        }
        self.module_kernel(self.moe16.get(), name)
    }

    fn module_kernel(&self, module: cu::CUmodule, name: &str) -> Result<Kernel> {
        self.bind();
        let c = CString::new(name)?;
        let mut f = std::ptr::null_mut();
        unsafe { check(cu::cuModuleGetFunction(&mut f, module, c.as_ptr()), name)? };
        Ok(Kernel(f))
    }

    pub fn set_smem(&self, k: Kernel, bytes: usize) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuFuncSetAttribute(
                    k.0,
                    cu::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    bytes as i32,
                ),
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
            )
        }
    }

    pub fn alloc(&self, bytes: usize) -> Result<Buf> {
        self.bind();
        let mut p = 0;
        let n = bytes.max(16);
        unsafe { check(cu::cuMemAlloc_v2(&mut p, n), "cuMemAlloc_v2")? };
        Ok(Buf {
            ptr: p,
            bytes: n,
            ctx: self.ctx,
        })
    }

    pub fn alloc_zeroed(&self, bytes: usize) -> Result<Buf> {
        let b = self.alloc(bytes)?;
        self.memset(b.ptr, b.bytes)?;
        Ok(b)
    }

    pub fn memset(&self, ptr: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind();
        unsafe { check(cu::cuMemsetD8Async(ptr, 0, bytes, self.stream), "cuMemsetD8Async") }
    }

    pub fn upload<T: Copy>(&self, data: &[T]) -> Result<Buf> {
        let bytes = std::mem::size_of_val(data);
        let b = self.alloc(bytes)?;
        if bytes > 0 {
            self.htod_sync(b.ptr, data)?;
        }
        Ok(b)
    }

    pub fn htod_sync<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, bytes, self.stream),
                "cuMemcpyHtoDAsync_v2",
            )?;
            check(cu::cuStreamSynchronize(self.stream), "cuStreamSynchronize")
        }
    }

    pub fn htod_async<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, bytes, self.stream),
                "cuMemcpyHtoDAsync_v2",
            )
        }
    }

    pub fn htod_async_side<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const c_void, bytes, self.side),
                "cuMemcpyHtoDAsync_v2(side)",
            )
        }
    }

    pub fn htod_ptr(&self, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyHtoDAsync_v2(dst, src as *const c_void, bytes, self.stream),
                "cuMemcpyHtoDAsync_v2",
            )
        }
    }

    pub fn htod_ptr_side(&self, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyHtoDAsync_v2(dst, src as *const c_void, bytes, self.side),
                "cuMemcpyHtoDAsync_v2(side)",
            )
        }
    }

    pub fn dtoh_ptr_d2h(&self, dst: *mut u8, src: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyDtoHAsync_v2(dst as *mut c_void, src, bytes, self.d2h),
                "cuMemcpyDtoHAsync_v2(d2h)",
            )
        }
    }

    pub fn dtoh_async<T: Copy>(&self, dst: &mut [T], src: u64) -> Result<()> {
        let bytes = std::mem::size_of_val(dst);
        if bytes == 0 {
            return Ok(());
        }
        self.bind();
        unsafe {
            check(
                cu::cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut c_void, src, bytes, self.stream),
                "cuMemcpyDtoHAsync_v2",
            )
        }
    }

    pub fn download<T: Copy + Default>(&self, src: u64, n: usize) -> Result<Vec<T>> {
        let mut v = vec![T::default(); n];
        if n == 0 {
            return Ok(v);
        }
        self.sync()?;
        unsafe {
            check(
                cu::cuMemcpyDtoH_v2(
                    v.as_mut_ptr() as *mut c_void,
                    src,
                    n * std::mem::size_of::<T>(),
                ),
                "cuMemcpyDtoH_v2",
            )?;
        }
        Ok(v)
    }

    pub fn dtod(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.bind();
        unsafe { check(cu::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.stream), "cuMemcpyDtoDAsync_v2") }
    }

    pub fn sync(&self) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuStreamSynchronize(self.stream), "cuStreamSynchronize") }
    }

    pub fn sync_side(&self) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuStreamSynchronize(self.side), "cuStreamSynchronize(side)") }
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        self.bind();
        let (mut free, mut total) = (0, 0);
        unsafe { check(cu::cuMemGetInfo_v2(&mut free, &mut total), "cuMemGetInfo_v2")? };
        Ok((free, total))
    }

    pub fn timed_event(&self) -> Result<Event> {
        self.bind();
        let mut e = std::ptr::null_mut();
        unsafe { check(cu::cuEventCreate(&mut e, 0), "cuEventCreate(timed)")? };
        Ok(Event(e))
    }

    pub fn event(&self) -> Result<Event> {
        self.bind();
        let mut e = std::ptr::null_mut();
        unsafe {
            check(
                cu::cuEventCreate(&mut e, cu::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32),
                "cuEventCreate",
            )?
        };
        Ok(Event(e))
    }

    pub fn record(&self, e: Event, side: bool) -> Result<()> {
        self.bind();
        let s = if side { self.side } else { self.stream };
        unsafe { check(cu::cuEventRecord(e.0, s), "cuEventRecord") }
    }

    pub fn wait_event(&self, e: Event, side: bool) -> Result<()> {
        self.bind();
        let s = if side { self.side } else { self.stream };
        unsafe { check(cu::cuStreamWaitEvent(s, e.0, 0), "cuStreamWaitEvent") }
    }

    pub fn record_on(&self, e: Event, stream: cu::CUstream) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuEventRecord(e.0, stream), "cuEventRecord") }
    }

    pub fn wait_event_on(&self, e: Event, stream: cu::CUstream) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuStreamWaitEvent(stream, e.0, 0), "cuStreamWaitEvent") }
    }

    pub fn wait_value_side(&self, dev_addr: u64, value: u32) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuStreamWaitValue32_v2(
                    self.side,
                    dev_addr,
                    value,
                    cu::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ as u32,
                ),
                "cuStreamWaitValue32_v2(side)",
            )
        }
    }

    pub fn write_value_d2h(&self, dev_addr: u64, value: u32) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuStreamWriteValue32_v2(self.d2h, dev_addr, value, 0),
                "cuStreamWriteValue32_v2(d2h)",
            )
        }
    }

    pub fn elapsed_ms(&self, a: Event, b: Event) -> Result<f32> {
        let mut ms = 0f32;
        unsafe { check(cu::cuEventElapsedTime_v2(&mut ms, a.0, b.0), "cuEventElapsedTime_v2")? };
        Ok(ms)
    }

    pub fn destroy_event(&self, e: Event) {
        self.bind();
        unsafe {
            let _ = cu::cuEventDestroy_v2(e.0);
        }
    }

    /// CUDA 13.5-safe stream wait on mapped host memory u32 >= value.
    pub fn wait_value(&self, dev_addr: u64, value: u32) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuStreamWaitValue32_v2(
                    self.stream,
                    dev_addr,
                    value,
                    cu::CUstreamWaitValue_flags::CU_STREAM_WAIT_VALUE_GEQ as u32,
                ),
                "cuStreamWaitValue32_v2",
            )
        }
    }

    /// CUDA 13.5-safe stream write of u32 to mapped host memory once prior stream ops finish.
    pub fn write_value(&self, dev_addr: u64, value: u32) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuStreamWriteValue32_v2(self.stream, dev_addr, value, 0),
                "cuStreamWriteValue32_v2",
            )
        }
    }

    /// CUDA 13.5-safe side-stream write of u32 to mapped host memory once prior side-stream ops finish.
    pub fn write_value_side(&self, dev_addr: u64, value: u32) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuStreamWriteValue32_v2(self.side, dev_addr, value, 0),
                "cuStreamWriteValue32_v2(side)",
            )
        }
    }

    pub fn launch(
        &self,
        k: Kernel,
        grid: (u32, u32, u32),
        block: u32,
        smem: u32,
        args: &[Arg],
    ) -> Result<()> {
        self.launch_on(self.stream, k, grid, block, smem, args)
    }

    pub fn launch_side(
        &self,
        k: Kernel,
        grid: (u32, u32, u32),
        block: u32,
        smem: u32,
        args: &[Arg],
    ) -> Result<()> {
        self.launch_on(self.side, k, grid, block, smem, args)
    }

    pub fn launch_on(
        &self,
        stream: cu::CUstream,
        k: Kernel,
        grid: (u32, u32, u32),
        block: u32,
        smem: u32,
        args: &[Arg],
    ) -> Result<()> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        self.bind();
        // Copy argument storage into local stack buffer so pointers stay valid during cuLaunchKernel.
        let mut vals = [0u64; 32];
        let mut ptrs = [std::ptr::null_mut::<c_void>(); 32];
        assert!(args.len() <= 32, "too many kernel args ({})", args.len());
        for (i, &a) in args.iter().enumerate() {
            match a {
                Arg::P(p) | Arg::U64(p) => vals[i] = p,
                Arg::I(v) => vals[i] = v as u32 as u64,
                Arg::U(v) => vals[i] = v as u64,
                Arg::F(f) => vals[i] = f.to_bits() as u64,
            }
            ptrs[i] = (&mut vals[i] as *mut u64).cast();
        }
        unsafe {
            check(
                cu::cuLaunchKernel(
                    k.0,
                    grid.0,
                    grid.1,
                    grid.2,
                    block,
                    1,
                    1,
                    smem,
                    stream,
                    ptrs.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "cuLaunchKernel",
            )
        }
    }

    fn blas(&self) -> Result<cb::cublasHandle_t> {
        if self.blas.get().is_null() {
            self.bind();
            let mut h = std::ptr::null_mut();
            unsafe {
                let st = cb::cublasCreate_v2(&mut h);
                if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                    bail!("cublasCreate_v2: {st:?}");
                }
                let st2 = cb::cublasSetStream_v2(h, self.stream.cast());
                if st2 != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                    bail!("cublasSetStream_v2: {st2:?}");
                }
            }
            self.blas.set(h);
        }
        Ok(self.blas.get())
    }

    #[inline]
    pub fn force_bind(&self) {
        unsafe {
            let _ = cu::cuCtxSetCurrent(self.ctx);
        }
        CURRENT_CTX.with(|c| c.set(self.ctx as usize));
    }

    pub fn begin_capture(&self) -> Result<()> {
        self.bind();
        unsafe {
            check(
                cu::cuStreamBeginCapture_v2(
                    self.stream,
                    cu::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
                ),
                "cuStreamBeginCapture_v2",
            )
        }
    }

    pub fn end_capture(&self) -> Result<GraphExec> {
        self.bind();
        let mut graph = std::ptr::null_mut();
        let mut exec = std::ptr::null_mut();
        unsafe {
            check(
                cu::cuStreamEndCapture(self.stream, &mut graph),
                "cuStreamEndCapture",
            )?;
            let r = cu::cuGraphInstantiateWithFlags(&mut exec, graph, 0);
            let _ = cu::cuGraphDestroy(graph);
            check(r, "cuGraphInstantiateWithFlags")?;
        }
        Ok(GraphExec {
            exec,
            ctx: self.ctx,
        })
    }

    pub fn abort_capture(&self) {
        self.bind();
        let mut graph = std::ptr::null_mut();
        unsafe {
            if cu::cuStreamEndCapture(self.stream, &mut graph) == cu::CUresult::CUDA_SUCCESS
                && !graph.is_null()
            {
                let _ = cu::cuGraphDestroy(graph);
            }
        }
    }

    pub fn launch_graph(&self, g: &GraphExec) -> Result<()> {
        self.bind();
        unsafe { check(cu::cuGraphLaunch(g.exec, self.stream), "cuGraphLaunch") }
    }

    /// y[rows][ldy] (f32) = x[rows][inp] (f16) @ w[out][inp]^T (f16), f32 accumulate.
    pub fn gemm_f16(
        &self,
        x: u64,
        w: u64,
        y: u64,
        rows: usize,
        inp: usize,
        out: usize,
        ldy: usize,
    ) -> Result<()> {
        self.force_bind();
        let h = self.blas()?;
        let (alpha, beta) = (1.0f32, 0.0f32);
        let st = unsafe {
            cb::cublasGemmEx(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const f32).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_16F,
                inp as i32,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_16F,
                inp as i32,
                (&beta as *const f32).cast(),
                y as *mut c_void,
                cb::cudaDataType_t::CUDA_R_32F,
                ldy as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!(
                "cublasGemmEx(f16, gpu={}, rows={rows}, inp={inp}, out={out}, ldy={ldy}): {st:?}",
                self.ordinal
            );
        }
        Ok(())
    }

    /// y[rows][ldy] (f32) = x[rows][inp] (bf16) @ w[out][inp]^T (bf16), f32 accumulate.
    pub fn gemm_bf16(
        &self,
        x: u64,
        w: u64,
        y: u64,
        rows: usize,
        inp: usize,
        out: usize,
        ldy: usize,
    ) -> Result<()> {
        self.force_bind();
        let h = self.blas()?;
        let (alpha, beta) = (1.0f32, 0.0f32);
        let st = unsafe {
            cb::cublasGemmEx(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                (&alpha as *const f32).cast(),
                w as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                inp as i32,
                x as *const c_void,
                cb::cudaDataType_t::CUDA_R_16BF,
                inp as i32,
                (&beta as *const f32).cast(),
                y as *mut c_void,
                cb::cudaDataType_t::CUDA_R_32F,
                ldy as i32,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!(
                "cublasGemmEx(bf16, gpu={}, rows={rows}, inp={inp}, out={out}, ldy={ldy}): {st:?}",
                self.ordinal
            );
        }
        Ok(())
    }

    /// y[rows][ldy] (f32) = x[rows][inp] (f32) @ w[out][inp]^T (f32), exact f32.
    pub fn gemm_f32(
        &self,
        x: u64,
        w: u64,
        y: u64,
        rows: usize,
        inp: usize,
        out: usize,
        ldy: usize,
    ) -> Result<()> {
        let h = self.blas()?;
        self.bind();
        let (alpha, beta) = (1.0f32, 0.0f32);
        let st = unsafe {
            cb::cublasSgemm_v2(
                h,
                cb::cublasOperation_t::CUBLAS_OP_T,
                cb::cublasOperation_t::CUBLAS_OP_N,
                out as i32,
                rows as i32,
                inp as i32,
                &alpha,
                w as *const f32,
                inp as i32,
                x as *const f32,
                inp as i32,
                &beta,
                y as *mut f32,
                ldy as i32,
            )
        };
        if st != cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
            bail!("cublasSgemm_v2: {st:?}");
        }
        Ok(())
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.bind();
        unsafe {
            let h = self.blas.get();
            if !h.is_null() {
                let _ = cb::cublasDestroy_v2(h);
            }
            if !self.moe16.get().is_null() {
                let _ = cu::cuModuleUnload(self.moe16.get());
            }
            let _ = cu::cuModuleUnload(self.module);
            let _ = cu::cuStreamDestroy_v2(self.d2h);
            let _ = cu::cuStreamDestroy_v2(self.side);
            let _ = cu::cuStreamDestroy_v2(self.stream);
        }
    }
}
