//! The Vulkan compute backend: the encoder (ops::encode) on any GPU with Vulkan 1.1, with no optional feature or
//! extension. The int8 weights stay int8 on the GPU and are unpacked in the shaders; the arithmetic is FP32.
//!
//! Five shaders (shaders/*.comp): embed, layernorm, linear, rotary, attention. The activations are five buffers of
//! `cap` tokens (x, h, qkv, ctx, f as in ops::encode); a forward pass is a list of dispatches over them. Every
//! dispatch covers a range of token rows, so a pass can be cut anywhere: the dispatches are submitted in groups sized
//! from the measured speed to take about SUBMIT_SECONDS each, because a GPU job that runs for seconds without
//! yielding freezes the desktop and gets killed by Windows. On a fast GPU that is a handful of submits per pass.
//!
//! Every Vulkan failure is an Err(String): the caller falls back to the CPU or reports it.
#[path = "vk/check.rs"]
pub mod check;
#[path = "vk/ffi.rs"]
mod ffi;

use crate::ops::Span;
use crate::weights::{Linear, Model, Norm};
use ffi::*;
use std::ptr::{null, null_mut};

const STAGING: usize = 32 << 20; // bytes of the host-visible buffer that uploads and downloads go through
const MAX_TOKENS: usize = 16384; // tokens per pass at most
const SUBMIT_SECONDS: f64 = 0.2; // aimed duration of one submit
const BATCH_SECONDS: f64 = 4.0; // aimed duration of one batch at most (batch_tokens)
const MIN_BUDGET: f64 = 1e8; // floating-point operations per submit at least
const ATTENTION_COST: f64 = 3.0; // an attention operation costs about this many linear-layer operations
const QUERIES: u32 = 256; // timestamp queries per submit (two per dispatch), with FINCH_TIMERS

const LINEAR_GROUP: (usize, usize) = (32, 32); // token rows and outputs per workgroup of linear.comp

/// The shaders, in the order of `Kind`: (SPIR-V, storage buffers bound, token rows per workgroup in y).
static SHADERS: [(&[u8], u32, usize); 5] = [
    (include_bytes!(concat!(env!("OUT_DIR"), "/embed.spv")), 3, 1),
    (include_bytes!(concat!(env!("OUT_DIR"), "/layernorm.spv")), 3, 1),
    (include_bytes!(concat!(env!("OUT_DIR"), "/linear.spv")), 4, LINEAR_GROUP.0),
    (include_bytes!(concat!(env!("OUT_DIR"), "/rotary.spv")), 3, 1),
    (include_bytes!(concat!(env!("OUT_DIR"), "/attention.spv")), 3, 32),
];
const KIND_NAMES: [&str; 5] = ["embed", "layernorm", "linear", "rotary", "attention"];

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Embed,
    Norm,
    Linear,
    Rotary,
    Attention,
}

/// One operation of the pass: a shader with its buffers. It is dispatched over ranges of token rows.
#[derive(Clone, Copy)]
struct Op {
    kind: Kind,
    set: Handle,     // descriptor set: the buffers
    push: [u32; 3],  // push constants after (first row, rows)
    groups_x: u32,   // workgroups in x
    cost: f64,       // floating-point operations per row (attention: per row and key), to size the submits
}

struct Pipe {
    pipeline: Handle,
    layout: Handle,
    set_layout: Handle,
    module: Handle,
}

struct Phys {
    pd: Ptr,
    name: String,
    kind: u32, // 0 other, 1 integrated, 2 discrete, 3 virtual, 4 cpu
    props: Properties,
    mem: MemoryProperties,
    heap: u64, // bytes of the largest device-local heap
}

unsafe fn physical_devices(f: &Fns, instance: Ptr) -> Result<Vec<Phys>, String> {
    let mut n = 0u32;
    check((f.vkEnumeratePhysicalDevices)(instance, &mut n, null_mut()), "vkEnumeratePhysicalDevices")?;
    let mut pds = vec![null_mut(); n as usize];
    let r = (f.vkEnumeratePhysicalDevices)(instance, &mut n, pds.as_mut_ptr());
    if r != 5 /* INCOMPLETE */ {
        check(r, "vkEnumeratePhysicalDevices")?;
    }
    Ok(pds[..n as usize].iter().map(|&pd| {
        let mut props = Properties([0; 103]);
        (f.vkGetPhysicalDeviceProperties)(pd, &mut props);
        let mut mem: MemoryProperties = std::mem::zeroed();
        (f.vkGetPhysicalDeviceMemoryProperties)(pd, &mut mem);
        let heaps = &mem.memoryHeaps[..(mem.memoryHeapCount as usize).min(16)];
        let local = heaps.iter().filter(|h| h.flags & 1 != 0).map(|h| h.size).max();
        let heap = local.or(heaps.iter().map(|h| h.size).max()).unwrap_or(0);
        Phys { pd, name: props.name(), kind: props.u32(OFF_DEVICE_TYPE), props, mem, heap }
    }).collect())
}

fn describe(i: usize, p: &Phys) -> String {
    let kind = ["other", "integrated", "discrete", "virtual", "cpu"].get(p.kind as usize).unwrap_or(&"?");
    format!("{i}: {} ({kind}, {:.1} GB)", p.name, p.heap as f64 / (1u64 << 30) as f64)
}

/// What a device's driver offers beyond what the backend uses today (for `finch info`): its Vulkan version, 16-bit
/// floats in shaders and in buffers, and the extensions that reach matrix hardware or packed arithmetic.
unsafe fn offers(f: &Fns, p: &Phys) -> String {
    let api = p.props.u32(OFF_API_VERSION);
    // VkExtensionProperties: char name[256], u32 specVersion (260 bytes each)
    let mut n = 0u32;
    let mut names = Vec::new();
    if (f.vkEnumerateDeviceExtensionProperties)(p.pd, null(), &mut n, null_mut()) == 0 && n > 0 {
        let mut raw = vec![0u8; n as usize * 260];
        let r = (f.vkEnumerateDeviceExtensionProperties)(p.pd, null(), &mut n, raw.as_mut_ptr());
        if r == 0 || r == 5 {
            for e in raw.chunks(260).take(n as usize) {
                let end = e[..256].iter().position(|&c| c == 0).unwrap_or(256);
                names.push(String::from_utf8_lossy(&e[..end]).into_owned());
            }
        }
    }
    let wanted = ["cooperative_matrix", "shader_bfloat16", "shader_integer_dot_product"];
    let mut found: Vec<&str> = names.iter().map(|s| s.as_str()).filter(|s| wanted.iter().any(|w| s.contains(w))).collect();
    found.sort();
    // VkPhysicalDeviceFeatures2 { sType, pNext, VkPhysicalDeviceFeatures (55 x u32) } chained to
    // VkPhysicalDeviceShaderFloat16Int8Features { sType, pNext, shaderFloat16, shaderInt8 } and
    // VkPhysicalDevice16BitStorageFeatures { sType, pNext, storageBuffer16BitAccess, ... } (Vulkan 1.1 devices)
    #[repr(C)]
    struct Chain { stype: u32, next: *mut std::ffi::c_void, flags: [u32; 4] }
    #[repr(C)]
    struct Features2 { stype: u32, next: *mut std::ffi::c_void, features: [u32; 56] }
    let has_f16 = api >= (1 << 22) | (2 << 12) || names.iter().any(|n| n == "VK_KHR_shader_float16_int8");
    let (mut float16, mut storage16) = (false, false);
    if api >= (1 << 22) | (1 << 12) {
        let mut st = Chain { stype: 1000083000, next: null_mut(), flags: [0; 4] };
        let mut fl = Chain { stype: 1000082000, next: &mut st as *mut Chain as *mut _, flags: [0; 4] };
        let head: *mut std::ffi::c_void = if has_f16 { &mut fl as *mut Chain as *mut _ } else { &mut st as *mut Chain as *mut _ };
        let mut f2 = Features2 { stype: 1000059000, next: head, features: [0; 56] };
        (f.vkGetPhysicalDeviceFeatures2)(p.pd, &mut f2 as *mut Features2 as *mut _);
        (float16, storage16) = (has_f16 && fl.flags[0] != 0, st.flags[0] != 0);
    }
    let yes = |b: bool| if b { "yes" } else { "no" };
    format!("Vulkan {}.{}, 16-bit floats in shaders: {}, in buffers: {}, matrix extensions: {}", api >> 22, (api >> 12) & 0x3ff,
            yes(float16), yes(storage16), if found.is_empty() { "none".to_string() } else { found.join(" ") })
}

/// The Vulkan devices on this computer (for `finch info`): "index: name (type, memory)".
pub fn devices() -> Vec<String> {
    let Ok((f, instance)) = instance() else { return Vec::new() };
    // SAFETY: a fresh instance, destroyed here
    unsafe {
        let all = physical_devices(&f, instance).unwrap_or_default();
        let lines = all.iter().enumerate().map(|(i, p)| format!("{} [{}]", describe(i, p), offers(&f, p))).collect();
        (f.vkDestroyInstance)(instance, null());
        lines
    }
}

/// A logical device with one queue, one command buffer and a staging buffer; it owns everything created through it.
struct Dev {
    f: Fns,
    instance: Ptr,
    device: Ptr,
    queue: Ptr,
    mem: MemoryProperties,
    heap: u64,
    align: u64,           // of offsets of buffer ranges bound to shaders
    max_range: u64,       // bytes one binding may cover
    max_groups: [u32; 3], // workgroups per dispatch
    period: f64,          // nanoseconds per timestamp tick; 0 without timestamps
    tick_mask: u64,       // the valid bits of a timestamp
    cmd_pool: Handle,
    cmd: Ptr,
    recording: bool,
    poisoned: bool,
    fence: Handle,
    set_pool: Handle,
    query_pool: Handle,
    pipes: Vec<Pipe>,
    buffers: Vec<Handle>,
    memories: Vec<Handle>,
    allocated: u64, // bytes of device memory
    staging: Handle,
    staging_map: *mut u8,
}

impl Drop for Dev {
    fn drop(&mut self) {
        // SAFETY: every handle was created by this device and is destroyed once, children before parents
        unsafe {
            let (f, d) = (&self.f, self.device);
            if !d.is_null() {
                (f.vkDeviceWaitIdle)(d);
                (f.vkDestroyQueryPool)(d, self.query_pool, null());
                (f.vkDestroyDescriptorPool)(d, self.set_pool, null());
                for p in &self.pipes {
                    (f.vkDestroyPipeline)(d, p.pipeline, null());
                    (f.vkDestroyPipelineLayout)(d, p.layout, null());
                    (f.vkDestroyDescriptorSetLayout)(d, p.set_layout, null());
                    (f.vkDestroyShaderModule)(d, p.module, null());
                }
                self.buffers.iter().for_each(|&b| (f.vkDestroyBuffer)(d, b, null()));
                self.memories.iter().for_each(|&m| (f.vkFreeMemory)(d, m, null()));
                (f.vkDestroyFence)(d, self.fence, null());
                (f.vkDestroyCommandPool)(d, self.cmd_pool, null());
                (f.vkDestroyDevice)(d, null());
            }
            (f.vkDestroyInstance)(self.instance, null());
        }
    }
}

impl Dev {
    /// `pick`: None = the best real GPU (discrete, then integrated, then virtual; the one with the most memory);
    /// Some(text) = the device with that index, or whose name contains the text.
    unsafe fn open(pick: Option<&str>, timers: bool) -> Result<(Dev, String), String> {
        let (f, instance) = instance()?;
        let mut d = Dev { f, instance, device: null_mut(), queue: null_mut(), mem: std::mem::zeroed(), heap: 0, align: 16,
            max_range: 0, max_groups: [0; 3], period: 0.0, tick_mask: 0, cmd_pool: 0, cmd: null_mut(), recording: false, poisoned: false, fence: 0,
            set_pool: 0, query_pool: 0, pipes: Vec::new(), buffers: Vec::new(), memories: Vec::new(), allocated: 0,
            staging: 0, staging_map: null_mut() };
        let mut all = physical_devices(&d.f, instance)?;
        let index = match pick {
            Some(text) => {
                let lower = text.to_lowercase();
                text.parse().ok().filter(|&i: &usize| i < all.len()).or_else(|| all.iter().position(|p| p.name.to_lowercase().contains(&lower)))
                    .ok_or_else(|| format!("no Vulkan device matches {text}"))?
            }
            None => {
                let rank = |p: &Phys| [0, 2, 3, 1, 0].get(p.kind as usize).copied().unwrap_or(0);
                (0..all.len()).filter(|&i| rank(&all[i]) > 0).max_by_key(|&i| (rank(&all[i]), all[i].heap, std::cmp::Reverse(i)))
                    .ok_or("no GPU with Vulkan on this computer")?
            }
        };
        let p = all.swap_remove(index);
        if p.props.u32(OFF_API_VERSION) < (1 << 22) | (1 << 12) {
            return Err(format!("{}: its driver is older than Vulkan 1.1", p.name));
        }
        let mut n = 0u32;
        (d.f.vkGetPhysicalDeviceQueueFamilyProperties)(p.pd, &mut n, null_mut());
        let mut families = vec![QueueFamilyProperties { queueFlags: 0, queueCount: 0, timestampValidBits: 0, granularity: [0; 3] }; n as usize];
        (d.f.vkGetPhysicalDeviceQueueFamilyProperties)(p.pd, &mut n, families.as_mut_ptr());
        let family = families.iter().position(|q| q.queueFlags & 2 != 0 && q.queueCount > 0).ok_or_else(|| format!("{}: no compute queue", p.name))?;

        // no features and no extensions: only what every Vulkan 1.1 device has
        let priority = 1.0f32;
        let queue = DeviceQueueCreateInfo { sType: 2, pNext: null(), flags: 0, queueFamilyIndex: family as u32, queueCount: 1,
            pQueuePriorities: &priority };
        let info = DeviceCreateInfo { sType: 3, pNext: null(), flags: 0, queueCreateInfoCount: 1, pQueueCreateInfos: &queue,
            enabledLayerCount: 0, ppEnabledLayerNames: null(), enabledExtensionCount: 0, ppEnabledExtensionNames: null(),
            pEnabledFeatures: null() };
        check((d.f.vkCreateDevice)(p.pd, &info, null(), &mut d.device), "vkCreateDevice")?;
        (d.f.vkGetDeviceQueue)(d.device, family as u32, 0, &mut d.queue);
        d.heap = p.heap;
        d.mem = p.mem;
        let align64 = p.props.u32(OFF_STORAGE_ALIGNMENT) as u64 | ((p.props.u32(OFF_STORAGE_ALIGNMENT + 4) as u64) << 32);
        d.align = align64.max(16);
        d.max_range = p.props.u32(OFF_MAX_STORAGE_BUFFER_RANGE) as u64;
        d.max_groups = [0, 1, 2].map(|i| p.props.u32(OFF_MAX_GROUP_COUNT + 4 * i));
        if families[family].timestampValidBits > 0 {
            d.period = f32::from_bits(p.props.u32(OFF_TIMESTAMP_PERIOD)) as f64;
            d.tick_mask = u64::MAX >> (64 - families[family].timestampValidBits.min(64));
        }

        let info = CommandPoolCreateInfo { sType: 39, pNext: null(), flags: 2 /* buffers can be re-recorded */,
            queueFamilyIndex: family as u32 };
        check((d.f.vkCreateCommandPool)(d.device, &info, null(), &mut d.cmd_pool), "vkCreateCommandPool")?;
        let info = CommandBufferAllocateInfo { sType: 40, pNext: null(), commandPool: d.cmd_pool, level: 0, commandBufferCount: 1 };
        check((d.f.vkAllocateCommandBuffers)(d.device, &info, &mut d.cmd), "vkAllocateCommandBuffers")?;
        check((d.f.vkCreateFence)(d.device, &FenceCreateInfo { sType: 8, pNext: null(), flags: 0 }, null(), &mut d.fence), "vkCreateFence")?;
        if timers && d.period > 0.0 {
            let info = QueryPoolCreateInfo { sType: 11, pNext: null(), flags: 0, queryType: 2 /* timestamp */,
                queryCount: QUERIES, pipelineStatistics: 0 };
            check((d.f.vkCreateQueryPool)(d.device, &info, null(), &mut d.query_pool), "vkCreateQueryPool")?;
        }
        let (staging, memory) = d.buffer(STAGING as u64, true)?;
        let mut map = null_mut();
        check((d.f.vkMapMemory)(d.device, memory, 0, u64::MAX, 0, &mut map), "vkMapMemory")?;
        (d.staging, d.staging_map) = (staging, map as *mut u8);
        Ok((d, p.name))
    }

    /// A buffer with its own memory: on the GPU, or (`host`) in memory this program can read and write.
    unsafe fn buffer(&mut self, size: u64, host: bool) -> Result<(Handle, Handle), String> {
        let info = BufferCreateInfo { sType: 12, pNext: null(), flags: 0, size, usage: 0x20 | 1 | 2 /* storage, copy from, copy to */,
            sharingMode: 0, queueFamilyIndexCount: 0, pQueueFamilyIndices: null() };
        let mut buffer = 0;
        check((self.f.vkCreateBuffer)(self.device, &info, null(), &mut buffer), "vkCreateBuffer")?;
        self.buffers.push(buffer);
        let mut req: MemoryRequirements = std::mem::zeroed();
        (self.f.vkGetBufferMemoryRequirements)(self.device, buffer, &mut req);
        // the memory types this buffer may use, best first: device-local for the GPU's buffers; for ours, visible and
        // coherent (every device has such a type), cached if possible
        let flags = |t: &u32| self.mem.memoryTypes[*t as usize].propertyFlags;
        let mut types: Vec<u32> = (0..self.mem.memoryTypeCount.min(32)).filter(|t| req.memoryTypeBits >> t & 1 != 0 && (!host || flags(t) & 6 == 6)).collect();
        types.sort_by_key(|t| if host { flags(t) & 8 == 0 } else { flags(t) & 1 == 0 });
        for t in types {
            let info = MemoryAllocateInfo { sType: 5, pNext: null(), allocationSize: req.size, memoryTypeIndex: t };
            let mut memory = 0;
            if (self.f.vkAllocateMemory)(self.device, &info, null(), &mut memory) == 0 {
                self.memories.push(memory);
                self.allocated += req.size;
                check((self.f.vkBindBufferMemory)(self.device, buffer, memory, 0), "vkBindBufferMemory")?;
                return Ok((buffer, memory));
            }
        }
        Err(format!("not enough GPU memory ({} MB more needed, {} MB in use by finch)", size >> 20, self.allocated >> 20))
    }

    /// A compute pipeline from SPIR-V with `bindings` storage buffers; `constant`: specialization constant 0.
    unsafe fn pipeline(&mut self, spirv: &[u8], bindings: u32, constant: u32) -> Result<(), String> {
        let (f, d) = (&self.f, self.device);
        let code: Vec<u32> = spirv.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        self.pipes.push(Pipe { pipeline: 0, layout: 0, set_layout: 0, module: 0 });
        let p = self.pipes.last_mut().unwrap();
        let info = ShaderModuleCreateInfo { sType: 16, pNext: null(), flags: 0, codeSize: spirv.len(), pCode: code.as_ptr() };
        check((f.vkCreateShaderModule)(d, &info, null(), &mut p.module), "vkCreateShaderModule")?;
        let slots: Vec<DescriptorSetLayoutBinding> = (0..bindings).map(|binding| DescriptorSetLayoutBinding { binding,
            descriptorType: 7 /* storage buffer */, descriptorCount: 1, stageFlags: 0x20 /* compute */, pImmutableSamplers: null() }).collect();
        let info = DescriptorSetLayoutCreateInfo { sType: 32, pNext: null(), flags: 0, bindingCount: bindings, pBindings: slots.as_ptr() };
        check((f.vkCreateDescriptorSetLayout)(d, &info, null(), &mut p.set_layout), "vkCreateDescriptorSetLayout")?;
        let range = PushConstantRange { stageFlags: 0x20, offset: 0, size: 20 };
        let info = PipelineLayoutCreateInfo { sType: 30, pNext: null(), flags: 0, setLayoutCount: 1, pSetLayouts: &p.set_layout,
            pushConstantRangeCount: 1, pPushConstantRanges: &range };
        check((f.vkCreatePipelineLayout)(d, &info, null(), &mut p.layout), "vkCreatePipelineLayout")?;
        let entry = SpecializationMapEntry { constantID: 0, offset: 0, size: 4 };
        let special = SpecializationInfo { mapEntryCount: 1, pMapEntries: &entry, dataSize: 4, pData: &constant as *const u32 as _ };
        let info = ComputePipelineCreateInfo { sType: 29, pNext: null(), flags: 0,
            stage: PipelineShaderStageCreateInfo { sType: 18, pNext: null(), flags: 0, stage: 0x20, module: p.module,
                pName: b"main\0".as_ptr() as _, pSpecializationInfo: &special },
            layout: p.layout, basePipelineHandle: 0, basePipelineIndex: -1 };
        check((f.vkCreateComputePipelines)(d, 0, 1, &info, null(), &mut p.pipeline), "vkCreateComputePipelines")
    }

    unsafe fn set_pool(&mut self, sets: u32) -> Result<(), String> {
        let size = DescriptorPoolSize { ty: 7, descriptorCount: 4 * sets };
        let info = DescriptorPoolCreateInfo { sType: 33, pNext: null(), flags: 0, maxSets: sets, poolSizeCount: 1, pPoolSizes: &size };
        check((self.f.vkCreateDescriptorPool)(self.device, &info, null(), &mut self.set_pool), "vkCreateDescriptorPool")
    }

    /// A descriptor set for shader `kind`: its bindings are the given (buffer, offset, bytes).
    unsafe fn set(&mut self, kind: Kind, buffers: &[(Handle, u64, u64)]) -> Result<Handle, String> {
        let info = DescriptorSetAllocateInfo { sType: 34, pNext: null(), descriptorPool: self.set_pool, descriptorSetCount: 1,
            pSetLayouts: &self.pipes[kind as usize].set_layout };
        let mut set = 0;
        check((self.f.vkAllocateDescriptorSets)(self.device, &info, &mut set), "vkAllocateDescriptorSets")?;
        if let Some(b) = buffers.iter().find(|b| b.2 > self.max_range) {
            return Err(format!("a {} MB buffer is more than this GPU can bind", b.2 >> 20));
        }
        let infos: Vec<DescriptorBufferInfo> = buffers.iter().map(|&(buffer, offset, range)| DescriptorBufferInfo { buffer, offset, range }).collect();
        let writes: Vec<WriteDescriptorSet> = infos.iter().enumerate().map(|(i, info)| WriteDescriptorSet { sType: 35, pNext: null(),
            dstSet: set, dstBinding: i as u32, dstArrayElement: 0, descriptorCount: 1, descriptorType: 7, pImageInfo: null(),
            pBufferInfo: info, pTexelBufferView: null() }).collect();
        (self.f.vkUpdateDescriptorSets)(self.device, writes.len() as u32, writes.as_ptr(), 0, null());
        Ok(set)
    }

    /// Starts recording the command buffer if it is not being recorded.
    unsafe fn begin(&mut self) -> Result<(), String> {
        if self.poisoned {
            return Err("the Vulkan device failed earlier and cannot be reused".into());
        }
        if !self.recording {
            let info = CommandBufferBeginInfo { sType: 42, pNext: null(), flags: 1 /* submitted once */, pInheritanceInfo: null() };
            check((self.f.vkBeginCommandBuffer)(self.cmd, &info), "vkBeginCommandBuffer")?;
            if self.query_pool != 0 {
                (self.f.vkCmdResetQueryPool)(self.cmd, self.query_pool, 0, QUERIES);
            }
            self.recording = true;
        }
        Ok(())
    }

    /// Submits what was recorded and waits for the GPU to finish it; the seconds that took.
    unsafe fn submit(&mut self) -> Result<f64, String> {
        self.recording = false;
        check((self.f.vkEndCommandBuffer)(self.cmd), "vkEndCommandBuffer")?;
        let info = SubmitInfo { sType: 4, pNext: null(), waitSemaphoreCount: 0, pWaitSemaphores: null(), pWaitDstStageMask: null(),
            commandBufferCount: 1, pCommandBuffers: &self.cmd, signalSemaphoreCount: 0, pSignalSemaphores: null() };
        let start = std::time::Instant::now();
        if let Err(e) = check((self.f.vkQueueSubmit)(self.queue, 1, &info, self.fence), "vkQueueSubmit") {
            self.poisoned = true;
            return Err(e);
        }
        if let Err(e) = check((self.f.vkWaitForFences)(self.device, 1, &self.fence, 1, 120_000_000_000), "waiting for the GPU") {
            self.poisoned = true;
            let _ = (self.f.vkDeviceWaitIdle)(self.device);
            return Err(e);
        }
        if let Err(e) = check((self.f.vkResetFences)(self.device, 1, &self.fence), "vkResetFences") {
            self.poisoned = true;
            return Err(e);
        }
        Ok(start.elapsed().as_secs_f64())
    }

    /// Copies between the staging buffer and `buffer` at `offset`, in its own submit.
    unsafe fn copy(&mut self, buffer: Handle, offset: u64, size: usize, upload: bool) -> Result<(), String> {
        self.begin()?;
        let (from, to, region) = if upload {
            (self.staging, buffer, BufferCopy { srcOffset: 0, dstOffset: offset, size: size as u64 })
        } else {
            // Make prior compute writes visible to transfer reads.
            let pre = MemoryBarrier { sType: 46, pNext: null(), srcAccessMask: 0x40 /* shader write */, dstAccessMask: 0x800 /* transfer read */ };
            (self.f.vkCmdPipelineBarrier)(self.cmd, 0x800 /* compute */, 0x1000 /* transfer */, 0, 1, &pre, 0, null(), 0, null());
            (buffer, self.staging, BufferCopy { srcOffset: offset, dstOffset: 0, size: size as u64 })
        };
        (self.f.vkCmdCopyBuffer)(self.cmd, from, to, 1, &region);
        let post = if upload {
            MemoryBarrier { sType: 46, pNext: null(), srcAccessMask: 0x1000 /* transfer write */, dstAccessMask: 0x20 /* shader read */ }
        } else {
            MemoryBarrier { sType: 46, pNext: null(), srcAccessMask: 0x1000 /* transfer write */, dstAccessMask: 0x2000 /* host read */ }
        };
        let dst_stage = if upload { 0x800 /* compute */ } else { 0x4000 /* host */ };
        (self.f.vkCmdPipelineBarrier)(self.cmd, 0x1000 /* transfer */, dst_stage, 0, 1, &post, 0, null(), 0, null());
        self.submit().map(|_| ())
    }

    /// Makes a buffer for the blob and fills it: the staging buffer is filled with as many of its arrays as fit, then
    /// copied in one submit.
    unsafe fn store(&mut self, blob: &Blob) -> Result<Handle, String> {
        let buffer = self.buffer(blob.len.max(4) as u64, false)?.0;
        let (mut regions, mut fill) = (Vec::new(), 0usize);
        for &(at, bytes) in &blob.parts {
            let mut done = 0;
            while done < bytes.len() {
                if fill == STAGING {
                    self.copy_regions(buffer, &mut regions)?;
                    fill = 0;
                }
                let n = (bytes.len() - done).min(STAGING - fill);
                std::ptr::copy_nonoverlapping(bytes[done..].as_ptr(), self.staging_map.add(fill), n);
                regions.push(BufferCopy { srcOffset: fill as u64, dstOffset: (at + done) as u64, size: n as u64 });
                (fill, done) = (fill + n, done + n);
            }
        }
        self.copy_regions(buffer, &mut regions)?;
        Ok(buffer)
    }
    /// Copies the staging buffer's regions into `buffer`, in one submit; empties the list.
    unsafe fn copy_regions(&mut self, buffer: Handle, regions: &mut Vec<BufferCopy>) -> Result<(), String> {
        if regions.is_empty() {
            return Ok(());
        }
        self.begin()?;
        (self.f.vkCmdCopyBuffer)(self.cmd, self.staging, buffer, regions.len() as u32, regions.as_ptr());
        let post = MemoryBarrier { sType: 46, pNext: null(), srcAccessMask: 0x1000 /* transfer write */, dstAccessMask: 0x20 /* shader read */ };
        (self.f.vkCmdPipelineBarrier)(self.cmd, 0x1000 /* transfer */, 0x800 /* compute */, 0, 1, &post, 0, null(), 0, null());
        regions.clear();
        self.submit().map(|_| ())
    }

    unsafe fn upload<T: Copy>(&mut self, buffer: Handle, offset: u64, data: &[T]) -> Result<(), String> {
        let bytes = std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data));
        for (i, piece) in bytes.chunks(STAGING).enumerate() {
            std::ptr::copy_nonoverlapping(piece.as_ptr(), self.staging_map, piece.len());
            self.copy(buffer, offset + (i * STAGING) as u64, piece.len(), true)?;
        }
        Ok(())
    }

    /// Appends the first `floats` floats of `buffer` to `out`.
    unsafe fn download(&mut self, buffer: Handle, floats: usize, out: &mut Vec<f32>) -> Result<(), String> {
        out.reserve(floats);
        for at in (0..floats * 4).step_by(STAGING) {
            let n = (floats * 4 - at).min(STAGING);
            self.copy(buffer, at as u64, n, false)?;
            std::ptr::copy_nonoverlapping(self.staging_map, out.as_mut_ptr().add(out.len()) as *mut u8, n);
            out.set_len(out.len() + n / 4);
        }
        Ok(())
    }
}

/// The weights of one layer (or the model-wide tables) laid out for one GPU buffer: every array starts at a multiple
/// of the device's binding alignment.
/// Arrays laid out for one buffer, each group at a multiple of `align`; the arrays are not copied here (`Dev::store`
/// copies them from where they are, the int8 matrices from the mapped weights file, through the staging buffer).
struct Blob<'a> {
    len: usize,
    align: usize,
    parts: Vec<(usize, &'a [u8])>,
}

impl<'a> Blob<'a> {
    fn new(align: usize) -> Blob<'a> {
        Blob { len: 0, align, parts: Vec::new() }
    }
    /// Places the arrays one after the other; their (offset, bytes) in the buffer.
    fn add<T: Copy>(&mut self, arrays: &[&'a [T]]) -> (u64, u64) {
        let (at, mut end) = (self.len, self.len);
        for a in arrays {
            // SAFETY: plain numbers viewed as bytes
            let bytes = unsafe { std::slice::from_raw_parts(a.as_ptr() as *const u8, std::mem::size_of_val(*a)) };
            if !bytes.is_empty() {
                self.parts.push((end, bytes));
            }
            end += bytes.len();
        }
        self.len = end.next_multiple_of(self.align);
        (at as u64, (self.len - at) as u64)
    }
}

pub struct Gpu {
    pub name: String,
    d: Dev,
    cap: usize,                 // tokens the activation buffers hold
    width: usize,
    vocab: usize,
    bufs: [Handle; 7],          // ids, tok, x, h, qkv, ctx, f
    embed: Op,
    layers: Vec<[Op; 8]>,       // per layer, in the order of ops::encode (rotary before attention)
    final_ln: Op,
    budget: f64,                // floating-point operations per submit
    adapt: bool,                // set the budget from the measured speed (always, but in tests)
    used: f64,                  // ... recorded since the last submit
    stamps: Vec<Kind>,          // with timers: the shader of each dispatch recorded since the last submit
    times: [f64; 5],            // with timers: GPU seconds per shader
    submits: (usize, f64, f64), // count, seconds in total, longest
}

const IDS: usize = 0;
const TOK: usize = 1;
const X: usize = 2;
const H: usize = 3;
const QKV: usize = 4;
const CTX: usize = 5;
const F: usize = 6;

impl Gpu {
    /// Opens a Vulkan device and uploads the weights. `pick`: None = the best real GPU (discrete before integrated;
    /// never a software device); Some(text) = the device whose index or name contains the text (software allowed).
    pub fn open(m: &Model, pick: Option<&str>) -> Result<Gpu, String> {
        Gpu::open_with(m, pick, std::env::var_os("FINCH_TIMERS").is_some())
    }

    /// `timers`: measure the GPU time per shader with timestamp queries.
    fn open_with(m: &Model, pick: Option<&str>, timers: bool) -> Result<Gpu, String> {
        let (w, ffn, hd, vocab) = (m.width, m.ffn, m.head_dim, m.embed.len() / m.width.max(1));
        if w == 0 || ffn == 0 || vocab == 0 || m.embed.len() != vocab * w || w % 4 != 0 || ffn % 4 != 0 || hd == 0 || hd % 4 != 0 || hd > 64 || m.heads * hd != w || m.cos.len() != 1024 * hd / 2 || m.window + 2 > 1024 {
            return Err("the GPU backend needs a width, MLP width and head size (64 at most) that are multiples of 4".into());
        }
        // SAFETY: Vulkan is called as its specification asks; `d` owns every object and outlives its use
        unsafe {
            let (mut d, name) = Dev::open(pick, timers)?;
            // memory: the int8 weights, and per token the five activation buffers (x, h, ctx: width; qkv: 3 width; f: ffn)
            let weights: u64 = m.layers.iter().map(|l| [&l.qkv, &l.out, &l.fc1, &l.fc2].map(|x| x.w.len() as u64).iter().sum::<u64>()).sum();
            let (per_token, widest) = (((6 * w + ffn) * 4 + 12) as u64, (3 * w).max(ffn) as u64 * 4);
            let cap = ((d.heap / 2).saturating_sub(weights) / per_token).min(d.max_range.min(1 << 30) / widest).clamp(1024, MAX_TOKENS as u64);
            if cap * widest > d.max_range || (weights + cap * per_token) as f64 > 0.9 * d.heap as f64 {
                return Err(format!("{name}: too little memory for this model ({:.1} GB needed, {:.1} GB there)",
                                   (weights + cap * per_token) as f64 / 1e9, d.heap as f64 / 1e9));
            }
            let cap = cap as usize;
            for (i, &(spirv, bindings, _)) in SHADERS.iter().enumerate() {
                d.pipeline(spirv, bindings, (hd / 4) as u32).map_err(|e| format!("{name}: shader {}: {e}", KIND_NAMES[i]))?;
            }
            d.set_pool(4 + 6 * m.layers.len() as u32)?;
            let mut bufs = [0; 7];
            for (i, floats) in [1, 2, w, w, 3 * w, w, ffn].into_iter().enumerate() {
                bufs[i] = d.buffer((cap * floats * 4) as u64, false)?.0;
            }
            let whole = |i: usize, floats: usize| (bufs[i], 0, (cap * floats * 4) as u64);
            let (ids, tok, x, h, qkv, ctx, f) = (whole(IDS, 1), whole(TOK, 2), whole(X, w), whole(H, w), whole(QKV, 3 * w), whole(CTX, w), whole(F, ffn));

            // model-wide tables: embeddings, rotary cos | sin, the final LayerNorm's gain | bias
            let mut blob = Blob::new(d.align as usize);
            let table = blob.add(&[&m.embed[..]]);
            let rot = blob.add(&[&m.cos[..], &m.sin[..]]);
            let last = blob.add(&[&m.final_ln.gain[..], &m.final_ln.bias[..]]);
            let globals = d.store(&blob)?;
            let groups = |n: usize, per: usize| n.div_ceil(per) as u32;
            let norm = |d: &mut Dev, buffer: Handle, at: (u64, u64), from, to| -> Result<Op, String> {
                Ok(Op { kind: Kind::Norm, set: d.set(Kind::Norm, &[from, (buffer, at.0, at.1), to])?, push: [w as u32, m.eps.to_bits(), 0],
                        groups_x: 1, cost: 8.0 * w as f64 })
            };
            let embed = Op { kind: Kind::Embed, set: d.set(Kind::Embed, &[ids, (globals, table.0, table.1), x])?, push: [w as u32, 0, 0],
                             groups_x: groups(w, 64), cost: w as f64 };
            let rotary = Op { kind: Kind::Rotary, set: d.set(Kind::Rotary, &[qkv, (globals, rot.0, rot.1), tok])?, push: [w as u32, (hd / 2) as u32, 0],
                              groups_x: groups(w, 64), cost: 6.0 * w as f64 };
            let attention = Op { kind: Kind::Attention, set: d.set(Kind::Attention, &[qkv, tok, ctx])?, push: [(w / 4) as u32, 0, 0],
                                 groups_x: m.heads as u32, cost: ATTENTION_COST * 4.0 * w as f64 };
            let final_ln = norm(&mut d, globals, last, x, h)?;

            // one buffer per layer: the four int8 matrices, their scale | bias, the two LayerNorms' gain | bias
            let mut layers = Vec::new();
            for l in &m.layers {
                let mut blob = Blob::new(d.align as usize);
                let mats = [&l.qkv, &l.out, &l.fc1, &l.fc2].map(|lin| (blob.add(&[&lin.w[..]]), blob.add(&[&lin.scale[..], &lin.bias[..]])));
                let norms = [&l.ln1, &l.ln2].map(|n| blob.add(&[&n.gain[..], &n.bias[..]]));
                let buffer = d.store(&blob)?;
                let mut linear = |i: usize, lin: &Linear, from, to, flags: u32| -> Result<Op, String> {
                    let (wt, sb) = mats[i];
                    Ok(Op { kind: Kind::Linear, set: d.set(Kind::Linear, &[from, (buffer, wt.0, wt.1), (buffer, sb.0, sb.1), to])?,
                            push: [(lin.n_in / 4) as u32, lin.n_out as u32, flags], groups_x: groups(lin.n_out, LINEAR_GROUP.1),
                            cost: 2.0 * (lin.n_in * lin.n_out) as f64 })
                };
                let (to_qkv, out, fc1, fc2) = (linear(0, &l.qkv, h, qkv, 0)?, linear(1, &l.out, ctx, x, 2)?, linear(2, &l.fc1, h, f, 1)?, linear(3, &l.fc2, f, x, 2)?);
                layers.push([norm(&mut d, buffer, norms[0], x, h)?, to_qkv, rotary, attention, out, norm(&mut d, buffer, norms[1], x, h)?, fc1, fc2]);
            }
            if layers.iter().flatten().chain([&embed, &final_ln]).any(|op| op.groups_x > d.max_groups[0]) {
                return Err(format!("{name}: the model is too wide for this GPU"));
            }
            if std::env::var_os("FINCH_DEBUG").is_some() {
                eprintln!("{name}: {} MB of GPU memory ({} MB of weights), {cap} tokens per pass", d.allocated >> 20, weights >> 20);
            }
            let mut g = Gpu { name: format!("{name} (Vulkan)"), d, cap, width: w, vocab, bufs, embed, layers, final_ln, budget: MIN_BUDGET, adapt: true,
                              used: 0.0, stamps: Vec::new(), times: [0.0; 5], submits: (0, 0.0, 0.0) };
            // the first budget: the speed of the first layer's MLP input on a few rows of zeros, measured on the second
            // run (the first one lets the driver finish preparing the shader)
            if let Some(op) = g.layers.first().map(|l| l[6]) {
                g.d.upload(g.bufs[H], 0, &vec![0f32; 64 * w])?;
                for _ in 0..2 {
                    g.budget = f64::INFINITY;
                    g.run(op, 0, 64, None)?;
                    g.budget = (64.0 * op.cost / g.flush()?.max(1e-6) * SUBMIT_SECONDS).max(MIN_BUDGET);
                }
                g.times = [0.0; 5];
                g.submits = (0, 0.0, 0.0);
            }
            Ok(g)
        }
    }

    /// Measured speed of the linear shader, in floating-point operations per second (from the last submits).
    pub fn speed(&self) -> f64 {
        self.budget / SUBMIT_SECONDS
    }

    /// Tokens per batch that suit this device: what its memory holds, and on a slow device no more than it encodes
    /// in a few seconds (but a whole window).
    pub fn batch_tokens(&self) -> usize {
        let per_token: f64 = self.layers.iter().flatten().filter(|op| op.kind == Kind::Linear).map(|op| op.cost).sum();
        ((self.budget / SUBMIT_SECONDS * BATCH_SECONDS / per_token.max(1.0)) as usize).clamp(1024.min(self.cap), self.cap)
    }

    /// As ops::encode: final hidden states (tokens, width) for the token list and its windows. `tap` is given only
    /// when the intermediate tensors are wanted (--dump): then it sees "emb", every "layerNN" and "final_ln".
    pub fn encode(&mut self, _m: &Model, ids: &[u32], spans: &[Span], tap: Option<&mut dyn FnMut(&str, &[f32])>) -> Result<Vec<f32>, String> {
        if ids.iter().any(|&id| id as usize >= self.vocab) {
            return Err("a token outside the vocabulary".into());
        }
        let mut end = 0;
        for s in spans {
            if s.start != end || s.len == 0 || s.len > 1024 {
                return Err("the windows do not tile the token list".into());
            }
            end += s.len;
        }
        if end != ids.len() {
            return Err("the windows do not tile the token list".into());
        }
        let mut out = Vec::with_capacity(ids.len() * self.width);
        let mut taps: Vec<(String, Vec<f32>)> = Vec::new();
        let mut i = 0;
        while i < spans.len() {
            // as many whole windows as the buffers hold (one always fits)
            let mut j = i + 1;
            while j < spans.len() && spans[j].start + spans[j].len - spans[i].start <= self.cap {
                j += 1;
            }
            let (a, b) = (spans[i].start, spans[j - 1].start + spans[j - 1].len);
            // SAFETY: as in open
            unsafe { self.forward(&ids[a..b], &spans[i..j], tap.is_some().then_some(&mut taps), &mut out)? };
            i = j;
        }
        if let Some(tap) = tap {
            taps.iter().for_each(|(name, x)| tap(name, x));
        }
        Ok(out)
    }

    /// One pass over at most `cap` tokens; appends the final hidden states to `out` and the tapped tensors to `taps`.
    unsafe fn forward(&mut self, ids: &[u32], spans: &[Span], mut taps: Option<&mut Vec<(String, Vec<f32>)>>, out: &mut Vec<f32>) -> Result<(), String> {
        let (t, w) = (ids.len(), self.width);
        // per token: (start, length) of its window; and the keys of all tokens before it (the cost of attention)
        let tok: Vec<u32> = spans.iter().flat_map(|s| std::iter::repeat([(s.start - spans[0].start) as u32, s.len as u32]).take(s.len)).flatten().collect();
        let mut keys = vec![0f64; t + 1];
        for i in 0..t {
            keys[i + 1] = keys[i] + tok[2 * i + 1] as f64;
        }
        self.d.upload(self.bufs[IDS], 0, ids)?;
        self.d.upload(self.bufs[TOK], 0, &tok)?;
        let mut tap_index = 0;
        let mut tap = |g: &mut Gpu, name: String, buffer: usize| -> Result<(), String> {
            if let Some(taps) = taps.as_mut() {
                g.flush()?;
                if tap_index == taps.len() {
                    taps.push((name, Vec::new()));
                }
                g.d.download(g.bufs[buffer], t * w, &mut taps[tap_index].1)?;
                tap_index += 1;
            }
            Ok(())
        };
        self.run(self.embed, 0, t, None)?;
        tap(self, "emb".into(), X)?;
        for i in 0..self.layers.len() {
            for op in self.layers[i] {
                self.run(op, 0, t, Some(&keys))?;
            }
            tap(self, format!("layer{i:02}"), X)?;
        }
        self.run(self.final_ln, 0, t, None)?;
        self.flush()?;
        tap(self, "final_ln".into(), H)?;
        self.d.download(self.bufs[H], t * w, out)
    }

    /// Records `op` over the token rows a .. b, in as many dispatches as the time budget asks for, and submits
    /// whenever the budget is used up. `keys[t]`: the keys of the tokens before t (attention's cost per row).
    unsafe fn run(&mut self, op: Op, a: usize, b: usize, keys: Option<&[f64]>) -> Result<(), String> {
        let per = SHADERS[op.kind as usize].2;
        let cost = |r0: usize, r1: usize| match keys {
            Some(k) if op.kind == Kind::Attention => (k[r1] - k[r0]) * op.cost,
            _ => (r1 - r0) as f64 * op.cost,
        };
        let mut r = a;
        while r < b {
            // the most workgroups (at least one) that fit what is left of the budget
            let (mut lo, mut hi) = (1, (b - r).div_ceil(per).min(self.d.max_groups[1] as usize));
            while lo < hi {
                let mid = (lo + hi + 1) / 2;
                if self.used + cost(r, (r + mid * per).min(b)) <= self.budget { lo = mid } else { hi = mid - 1 }
            }
            let n = (lo * per).min(b - r);
            self.d.begin()?;
            let (f, cmd, pipe) = (&self.d.f, self.d.cmd, &self.d.pipes[op.kind as usize]);
            let timed = self.d.query_pool != 0;
            let push = [r as u32, n as u32, op.push[0], op.push[1], op.push[2]];
            (f.vkCmdBindPipeline)(cmd, 1 /* compute */, pipe.pipeline);
            (f.vkCmdBindDescriptorSets)(cmd, 1, pipe.layout, 0, 1, &op.set, 0, null());
            (f.vkCmdPushConstants)(cmd, pipe.layout, 0x20, 0, 20, push.as_ptr() as _);
            if timed {
                (f.vkCmdWriteTimestamp)(cmd, 0x800 /* compute shader stage */, self.d.query_pool, 2 * self.stamps.len() as u32);
            }
            (f.vkCmdDispatch)(cmd, op.groups_x, lo as u32, 1);
            if timed {
                (f.vkCmdWriteTimestamp)(cmd, 0x800, self.d.query_pool, 2 * self.stamps.len() as u32 + 1);
                self.stamps.push(op.kind);
            }
            // what this dispatch wrote is read (or added to) by the next ones
            let barrier = MemoryBarrier { sType: 46, pNext: null(), srcAccessMask: 0x40 /* shader write */, dstAccessMask: 0x20 | 0x40 };
            (f.vkCmdPipelineBarrier)(cmd, 0x800, 0x800, 0, 1, &barrier, 0, null(), 0, null());
            self.used += cost(r, r + n);
            r += n;
            if self.used >= self.budget || 2 * self.stamps.len() as u32 == QUERIES {
                self.flush()?;
            }
        }
        Ok(())
    }

    /// Submits what was recorded, waits for it, and sets the next budget from the speed seen. The seconds it took.
    unsafe fn flush(&mut self) -> Result<f64, String> {
        if !self.d.recording {
            self.used = 0.0;
            self.stamps.clear();
            return Ok(0.0);
        }
        let used = std::mem::replace(&mut self.used, 0.0);
        let stamps = std::mem::take(&mut self.stamps);
        let seconds = self.d.submit()?;
        self.submits = (self.submits.0 + 1, self.submits.1 + seconds, self.submits.2.max(seconds));
        if self.adapt && (used >= 0.5 * self.budget || seconds > SUBMIT_SECONDS) {
            self.budget = (used / seconds.max(1e-6) * SUBMIT_SECONDS).min(self.budget * 8.0).max(MIN_BUDGET);
        }
        if !stamps.is_empty() {
            let mut ticks = vec![0u64; 2 * stamps.len()];
            check((self.d.f.vkGetQueryPoolResults)(self.d.device, self.d.query_pool, 0, ticks.len() as u32, 8 * ticks.len(), ticks.as_mut_ptr() as _, 8,
                                                   1 | 2 /* 64 bits, wait */), "vkGetQueryPoolResults")?;
            for (i, kind) in stamps.into_iter().enumerate() {
                self.times[kind as usize] += (ticks[2 * i + 1].wrapping_sub(ticks[2 * i]) & self.d.tick_mask) as f64 * self.d.period * 1e-9;
            }
        }
        Ok(seconds)
    }
}

impl Drop for Gpu {
    /// With FINCH_TIMERS: GPU time per shader (from timestamps) and the submits, as `TIMER name ms` lines.
    fn drop(&mut self) {
        if std::env::var_os("FINCH_TIMERS").is_some() {
            for (name, s) in KIND_NAMES.iter().zip(self.times).filter(|_| self.d.query_pool != 0) {
                eprintln!("TIMER vk_{name} {:.3}", s * 1e3);
            }
            eprintln!("TIMER vk_submits {:.3}\nTIMER vk_longest_submit {:.3}", self.submits.1 * 1e3, self.submits.2 * 1e3);
            eprintln!("vk: {} submits, {:.1e} operations per submit at the end", self.submits.0, self.budget);
        }
    }
}
