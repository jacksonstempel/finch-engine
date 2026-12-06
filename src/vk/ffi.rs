//! The part of Vulkan the backend uses, declared by hand (no crates): the loader is opened at run time
//! (libvulkan.so.1 / vulkan-1.dll), so a computer without Vulkan simply has no GPU device. Struct layouts are the
//! minimal subset of vulkan_core.h (checked against the Vulkan 1.4 headers with offsetof / sizeof).
#![allow(non_snake_case, dead_code)]
use std::ffi::{c_char, c_void};

pub type Handle = u64; // non-dispatchable handles (buffers, pipelines, ...)
pub type Ptr = *mut c_void; // dispatchable handles (instance, physical device, device, queue, command buffer)
pub type VkResult = i32;

#[cfg(unix)]
mod dl {
    use std::ffi::{c_char, c_int, c_void};
    #[cfg_attr(target_os = "linux", link(name = "dl"))] // dlopen lives in libdl before glibc 2.34
    extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    #[cfg(target_os = "macos")]
    pub const NAMES: &[&[u8]] = &[
        b"libvulkan.1.dylib\0",
        b"libvulkan.dylib\0",
        b"libMoltenVK.dylib\0",
        b"/opt/homebrew/lib/libvulkan.1.dylib\0",
        b"/usr/local/lib/libvulkan.1.dylib\0",
    ];
    #[cfg(not(target_os = "macos"))]
    pub const NAMES: &[&[u8]] = &[b"libvulkan.so.1\0", b"libvulkan.so\0"];
    pub unsafe fn open(name: &[u8]) -> *mut c_void {
        dlopen(name.as_ptr() as _, 2 /* RTLD_NOW */)
    }
    pub unsafe fn sym(lib: *mut c_void, name: &[u8]) -> *mut c_void {
        dlsym(lib, name.as_ptr() as _)
    }
}

#[cfg(windows)]
mod dl {
    use std::ffi::{c_char, c_void};
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    pub const NAMES: &[&[u8]] = &[b"vulkan-1.dll\0"];
    pub unsafe fn open(name: &[u8]) -> *mut c_void {
        LoadLibraryA(name.as_ptr() as _)
    }
    pub unsafe fn sym(lib: *mut c_void, name: &[u8]) -> *mut c_void {
        GetProcAddress(lib, name.as_ptr() as _)
    }
}

// ----------------------------------------------------------------------------- structs (vulkan_core.h subset)

#[repr(C)]
pub struct ApplicationInfo { pub sType: u32, pub pNext: *const c_void, pub pApplicationName: *const c_char,
    pub applicationVersion: u32, pub pEngineName: *const c_char, pub engineVersion: u32, pub apiVersion: u32 }
#[repr(C)]
pub struct InstanceCreateInfo { pub sType: u32, pub pNext: *const c_void, pub flags: u32,
    pub pApplicationInfo: *const ApplicationInfo, pub enabledLayerCount: u32, pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32, pub ppEnabledExtensionNames: *const *const c_char }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct QueueFamilyProperties { pub queueFlags: u32, pub queueCount: u32, pub timestampValidBits: u32,
    pub granularity: [u32; 3] }
#[repr(C)]
pub struct DeviceQueueCreateInfo { pub sType: u32, pub pNext: *const c_void, pub flags: u32, pub queueFamilyIndex: u32,
    pub queueCount: u32, pub pQueuePriorities: *const f32 }
#[repr(C)]
pub struct DeviceCreateInfo { pub sType: u32, pub pNext: *const c_void, pub flags: u32, pub queueCreateInfoCount: u32,
    pub pQueueCreateInfos: *const DeviceQueueCreateInfo, pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char, pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char, pub pEnabledFeatures: *const c_void }
#[repr(C)]
pub struct BufferCreateInfo { pub sType: u32, pub pNext: *const c_void, pub flags: u32, pub size: u64, pub usage: u32,
    pub sharingMode: u32, pub queueFamilyIndexCount: u32, pub pQueueFamilyIndices: *const u32 }
#[repr(C)]
pub struct MemoryRequirements { pub size: u64, pub alignment: u64, pub memoryTypeBits: u32 }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemoryType { pub propertyFlags: u32, pub heapIndex: u32 }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemoryHeap { pub size: u64, pub flags: u32 }
#[repr(C)]
pub struct MemoryProperties { pub memoryTypeCount: u32, pub memoryTypes: [MemoryType; 32], pub memoryHeapCount: u32,
    pub memoryHeaps: [MemoryHeap; 16] } // 520 bytes
#[repr(C)]
pub struct MemoryAllocateInfo { pub sType: u32, pub pNext: *const c_void, pub allocationSize: u64, pub memoryTypeIndex: u32 }
#[repr(C)]
pub struct ShaderModuleCreateInfo { pub sType: u32, pub pNext: *const c_void, pub flags: u32, pub codeSize: usize,
    pub pCode: *const u32 }
#[repr(C)]
pub struct DescriptorSetLayoutBinding { pub binding: u32, pub descriptorType: u32, pub descriptorCount: u32,
    pub stageFlags: u32, pub pImmutableSamplers: *const c_void }
#[repr(C)]
pub struct DescriptorSetLayoutCreateInfo { pub sType: u32, pub pNext: *const c_void, pub flags: u32, pub bindingCount: u32,
    pub pBindings: *const DescriptorSetLayoutBinding }
#[repr(C)]
pub struct PushConstantRange { pub stageFlags: u32, pub offset: u32, pub size: u32 }
#[repr(C)]
pub struct PipelineLayoutCreateInfo { pub sType: u32, pub pNext: *const c_void, pub flags: u32, pub setLayoutCount: u32,
    pub pSetLayouts: *const Handle, pub pushConstantRangeCount: u32, pub pPushConstantRanges: *const PushConstantRange }
#[repr(C)]
pub struct SpecializationMapEntry { pub constantID: u32, pub offset: u32, pub size: usize }
#[repr(C)]
pub struct SpecializationInfo { pub mapEntryCount: u32, pub pMapEntries: *const SpecializationMapEntry,
    pub dataSize: usize, pub pData: *const c_void }
#[repr(C)]
pub struct PipelineShaderStageCreateInfo { pub sType: u32, pub pNext: *const c_void, pub flags: u32, pub stage: u32,
    pub module: Handle, pub pName: *const c_char, pub pSpecializationInfo: *const SpecializationInfo }
#[repr(C)]
pub struct ComputePipelineCreateInfo { pub sType: u32, pub pNext: *const c_void, pub flags: u32,
    pub stage: PipelineShaderStageCreateInfo, pub layout: Handle, pub basePipelineHandle: Handle,
    pub basePipelineIndex: i32 }
#[repr(C)]
pub struct DescriptorPoolSize { pub ty: u32, pub descriptorCount: u32 }
#[repr(C)]
pub struct DescriptorPoolCreateInfo { pub sType: u32, pub pNext: *const c_void, pub flags: u32, pub maxSets: u32,
    pub poolSizeCount: u32, pub pPoolSizes: *const DescriptorPoolSize }
#[repr(C)]
pub struct DescriptorSetAllocateInfo { pub sType: u32, pub pNext: *const c_void, pub descriptorPool: Handle,
    pub descriptorSetCount: u32, pub pSetLayouts: *const Handle }
#[repr(C)]
pub struct DescriptorBufferInfo { pub buffer: Handle, pub offset: u64, pub range: u64 }
#[repr(C)]
pub struct WriteDescriptorSet { pub sType: u32, pub pNext: *const c_void, pub dstSet: Handle, pub dstBinding: u32,
    pub dstArrayElement: u32, pub descriptorCount: u32, pub descriptorType: u32, pub pImageInfo: *const c_void,
    pub pBufferInfo: *const DescriptorBufferInfo, pub pTexelBufferView: *const c_void }
#[repr(C)]
pub struct CommandPoolCreateInfo { pub sType: u32, pub pNext: *const c_void, pub flags: u32, pub queueFamilyIndex: u32 }
#[repr(C)]
pub struct CommandBufferAllocateInfo { pub sType: u32, pub pNext: *const c_void, pub commandPool: Handle, pub level: u32,
    pub commandBufferCount: u32 }
#[repr(C)]
pub struct CommandBufferBeginInfo { pub sType: u32, pub pNext: *const c_void, pub flags: u32,
    pub pInheritanceInfo: *const c_void }
#[repr(C)]
pub struct QueryPoolCreateInfo { pub sType: u32, pub pNext: *const c_void, pub flags: u32, pub queryType: u32,
    pub queryCount: u32, pub pipelineStatistics: u32 }
#[repr(C)]
pub struct SubmitInfo { pub sType: u32, pub pNext: *const c_void, pub waitSemaphoreCount: u32,
    pub pWaitSemaphores: *const Handle, pub pWaitDstStageMask: *const u32, pub commandBufferCount: u32,
    pub pCommandBuffers: *const Ptr, pub signalSemaphoreCount: u32, pub pSignalSemaphores: *const Handle }
#[repr(C)]
pub struct FenceCreateInfo { pub sType: u32, pub pNext: *const c_void, pub flags: u32 }
#[repr(C)]
pub struct MemoryBarrier { pub sType: u32, pub pNext: *const c_void, pub srcAccessMask: u32, pub dstAccessMask: u32 }
#[repr(C)]
pub struct BufferCopy { pub srcOffset: u64, pub dstOffset: u64, pub size: u64 }
#[repr(C)]
pub struct PhysicalDeviceFeatures2 { pub sType: u32, pub pNext: *mut c_void, pub features: [u32; 55] }
#[repr(C)]
pub struct PhysicalDeviceProperties2 { pub sType: u32, pub pNext: *mut c_void, pub properties: Properties }
#[repr(C)]
pub struct PhysicalDevice16BitStorageFeatures { pub sType: u32, pub pNext: *mut c_void,
    pub storageBuffer16BitAccess: u32, pub uniformAndStorageBuffer16BitAccess: u32,
    pub storagePushConstant16: u32, pub storageInputOutput16: u32 }
#[repr(C)]
pub struct PhysicalDeviceShaderFloat16Int8Features { pub sType: u32, pub pNext: *mut c_void,
    pub shaderFloat16: u32, pub shaderInt8: u32 }
#[repr(C)]
pub struct PhysicalDeviceVulkanMemoryModelFeatures { pub sType: u32, pub pNext: *mut c_void,
    pub vulkanMemoryModel: u32, pub vulkanMemoryModelDeviceScope: u32,
    pub vulkanMemoryModelAvailabilityVisibilityChains: u32 }
#[repr(C)]
pub struct PhysicalDeviceCooperativeMatrixFeaturesKHR { pub sType: u32, pub pNext: *mut c_void,
    pub cooperativeMatrix: u32, pub cooperativeMatrixRobustBufferAccess: u32 }
#[repr(C)]
pub struct PhysicalDeviceCooperativeMatrixPropertiesKHR { pub sType: u32, pub pNext: *mut c_void,
    pub cooperativeMatrixSupportedStages: u32 }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct CooperativeMatrixPropertiesKHR { pub sType: u32, pub pNext: *mut c_void,
    pub MSize: u32, pub NSize: u32, pub KSize: u32, pub AType: u32, pub BType: u32,
    pub CType: u32, pub ResultType: u32, pub saturatingAccumulation: u32, pub scope: u32 }
#[repr(C)]
pub struct PhysicalDeviceSubgroupProperties { pub sType: u32, pub pNext: *mut c_void,
    pub subgroupSize: u32, pub supportedStages: u32, pub supportedOperations: u32,
    pub quadOperationsInAllStages: u32 }

pub const STYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1000059000;
pub const STYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1000059001;
pub const STYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: u32 = 1000082000;
pub const STYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: u32 = 1000083000;
pub const STYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: u32 = 1000094000;
pub const STYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES: u32 = 1000211000;
pub const STYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: u32 = 1000506000;
pub const STYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR: u32 = 1000506001;
pub const STYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR: u32 = 1000506002;
pub const COMPONENT_TYPE_FLOAT16_KHR: u32 = 0;
pub const COMPONENT_TYPE_FLOAT32_KHR: u32 = 1;
pub const SCOPE_SUBGROUP_KHR: u32 = 3;

/// VkPhysicalDeviceProperties (824 bytes, 8-aligned), read through the offsets below.
#[repr(C)]
pub struct Properties(pub [u64; 103]);
pub const OFF_API_VERSION: usize = 0;
pub const OFF_DEVICE_TYPE: usize = 16;
pub const OFF_DEVICE_NAME: usize = 20;
pub const OFF_MAX_STORAGE_BUFFER_RANGE: usize = 324; // limits.*
pub const OFF_MAX_PUSH_CONSTANTS_SIZE: usize = 328;
pub const OFF_MAX_MEMORY_ALLOCATION_COUNT: usize = 332;
pub const OFF_MAX_STAGE_STORAGE_BUFFERS: usize = 372; // maxPerStageDescriptorStorageBuffers
pub const OFF_MAX_SHARED_MEMORY: usize = 512; // maxComputeSharedMemorySize
pub const OFF_MAX_GROUP_COUNT: usize = 516; // maxComputeWorkGroupCount[3]
pub const OFF_MAX_GROUP_INVOCATIONS: usize = 528;
pub const OFF_MAX_GROUP_SIZE: usize = 532; // maxComputeWorkGroupSize[3]
pub const OFF_STORAGE_ALIGNMENT: usize = 624; // minStorageBufferOffsetAlignment (u64)
pub const OFF_TIMESTAMP_PERIOD: usize = 720; // f32, nanoseconds per tick

impl Properties {
    pub fn u32(&self, off: usize) -> u32 {
        // SAFETY: every offset used is inside the 824 bytes
        unsafe { (self.0.as_ptr() as *const u8).add(off).cast::<u32>().read_unaligned() }
    }
    pub fn name(&self) -> String {
        let bytes: Vec<u8> = (0..256).map(|i| (self.u32(OFF_DEVICE_NAME + (i & !3)) >> (8 * (i & 3))) as u8).take_while(|&b| b != 0).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

// ----------------------------------------------------------------------------- function table

pub type GetInstanceProcAddr = unsafe extern "system" fn(Ptr, *const c_char) -> *mut c_void;
type CreateInstance = unsafe extern "system" fn(*const InstanceCreateInfo, *const c_void, *mut Ptr) -> VkResult;

macro_rules! vk_fns {
    ($($name:ident : fn($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        pub struct Fns {
            $(pub $name: unsafe extern "system" fn($($arg),*) $(-> $ret)?,)*
            pub vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR:
                Option<unsafe extern "system" fn(Ptr, *mut u32, *mut CooperativeMatrixPropertiesKHR) -> VkResult>,
        }
        impl Fns {
            unsafe fn load(gipa: GetInstanceProcAddr, instance: Ptr) -> Result<Fns, String> {
                let coop_props = gipa(instance, b"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR\0".as_ptr() as _);
                Ok(Fns {
                    $($name: {
                        let p = gipa(instance, concat!(stringify!($name), "\0").as_ptr() as _);
                        if p.is_null() {
                            return Err(concat!("the Vulkan library lacks ", stringify!($name)).to_string());
                        }
                        std::mem::transmute::<*mut c_void, unsafe extern "system" fn($($arg),*) $(-> $ret)?>(p)
                    },)*
                    vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR: (!coop_props.is_null()).then(|| std::mem::transmute(coop_props)),
                })
            }
        }
    };
}

vk_fns! {
    vkDestroyInstance: fn(Ptr, *const c_void);
    vkEnumeratePhysicalDevices: fn(Ptr, *mut u32, *mut Ptr) -> VkResult;
    vkGetPhysicalDeviceProperties: fn(Ptr, *mut Properties);
    vkGetPhysicalDeviceProperties2: fn(Ptr, *mut PhysicalDeviceProperties2);
    vkGetPhysicalDeviceQueueFamilyProperties: fn(Ptr, *mut u32, *mut QueueFamilyProperties);
    vkGetPhysicalDeviceMemoryProperties: fn(Ptr, *mut MemoryProperties);
    vkEnumerateDeviceExtensionProperties: fn(Ptr, *const c_char, *mut u32, *mut u8) -> VkResult;
    vkGetPhysicalDeviceFeatures2: fn(Ptr, *mut PhysicalDeviceFeatures2);
    vkCreateDevice: fn(Ptr, *const DeviceCreateInfo, *const c_void, *mut Ptr) -> VkResult;
    vkDestroyDevice: fn(Ptr, *const c_void);
    vkDeviceWaitIdle: fn(Ptr) -> VkResult;
    vkGetDeviceQueue: fn(Ptr, u32, u32, *mut Ptr);
    vkCreateBuffer: fn(Ptr, *const BufferCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkDestroyBuffer: fn(Ptr, Handle, *const c_void);
    vkGetBufferMemoryRequirements: fn(Ptr, Handle, *mut MemoryRequirements);
    vkAllocateMemory: fn(Ptr, *const MemoryAllocateInfo, *const c_void, *mut Handle) -> VkResult;
    vkFreeMemory: fn(Ptr, Handle, *const c_void);
    vkBindBufferMemory: fn(Ptr, Handle, Handle, u64) -> VkResult;
    vkMapMemory: fn(Ptr, Handle, u64, u64, u32, *mut *mut c_void) -> VkResult;
    vkCreateShaderModule: fn(Ptr, *const ShaderModuleCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkDestroyShaderModule: fn(Ptr, Handle, *const c_void);
    vkCreateDescriptorSetLayout: fn(Ptr, *const DescriptorSetLayoutCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkDestroyDescriptorSetLayout: fn(Ptr, Handle, *const c_void);
    vkCreatePipelineLayout: fn(Ptr, *const PipelineLayoutCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkDestroyPipelineLayout: fn(Ptr, Handle, *const c_void);
    vkCreateComputePipelines: fn(Ptr, Handle, u32, *const ComputePipelineCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkDestroyPipeline: fn(Ptr, Handle, *const c_void);
    vkCreateDescriptorPool: fn(Ptr, *const DescriptorPoolCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkDestroyDescriptorPool: fn(Ptr, Handle, *const c_void);
    vkAllocateDescriptorSets: fn(Ptr, *const DescriptorSetAllocateInfo, *mut Handle) -> VkResult;
    vkUpdateDescriptorSets: fn(Ptr, u32, *const WriteDescriptorSet, u32, *const c_void);
    vkCreateCommandPool: fn(Ptr, *const CommandPoolCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkDestroyCommandPool: fn(Ptr, Handle, *const c_void);
    vkAllocateCommandBuffers: fn(Ptr, *const CommandBufferAllocateInfo, *mut Ptr) -> VkResult;
    vkBeginCommandBuffer: fn(Ptr, *const CommandBufferBeginInfo) -> VkResult;
    vkEndCommandBuffer: fn(Ptr) -> VkResult;
    vkCmdBindPipeline: fn(Ptr, u32, Handle);
    vkCmdBindDescriptorSets: fn(Ptr, u32, Handle, u32, u32, *const Handle, u32, *const u32);
    vkCmdPushConstants: fn(Ptr, Handle, u32, u32, u32, *const c_void);
    vkCmdDispatch: fn(Ptr, u32, u32, u32);
    vkCmdPipelineBarrier: fn(Ptr, u32, u32, u32, u32, *const MemoryBarrier, u32, *const c_void, u32, *const c_void);
    vkCmdCopyBuffer: fn(Ptr, Handle, Handle, u32, *const BufferCopy);
    vkCreateQueryPool: fn(Ptr, *const QueryPoolCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkDestroyQueryPool: fn(Ptr, Handle, *const c_void);
    vkCmdResetQueryPool: fn(Ptr, Handle, u32, u32);
    vkCmdWriteTimestamp: fn(Ptr, u32, Handle, u32);
    vkGetQueryPoolResults: fn(Ptr, Handle, u32, u32, usize, *mut c_void, u64, u32) -> VkResult;
    vkCreateFence: fn(Ptr, *const FenceCreateInfo, *const c_void, *mut Handle) -> VkResult;
    vkDestroyFence: fn(Ptr, Handle, *const c_void);
    vkResetFences: fn(Ptr, u32, *const Handle) -> VkResult;
    vkQueueSubmit: fn(Ptr, u32, *const SubmitInfo, Handle) -> VkResult;
    vkWaitForFences: fn(Ptr, u32, *const Handle, u32, u64) -> VkResult;
}

/// A VkResult as an error message.
pub fn check(r: VkResult, what: &str) -> Result<(), String> {
    match r {
        0 => Ok(()),
        -1 | -2 => Err(format!("{what}: out of memory")),
        -4 => Err(format!("{what}: the GPU stopped responding (device lost)")),
        -9 => Err("no Vulkan driver for a GPU on this computer".to_string()),
        2 => Err(format!("{what}: timed out")),
        _ => Err(format!("{what} failed (VkResult {r})")),
    }
}

/// Opens the Vulkan loader and makes an instance (Vulkan 1.1, no layers, no extensions).
pub fn instance() -> Result<(Fns, Ptr), String> {
    // SAFETY: the symbols are looked up by their documented names and called with their documented signatures
    unsafe {
        let lib = dl::NAMES.iter().map(|name| dl::open(name)).find(|p| !p.is_null()).ok_or("no Vulkan library on this computer")?;
        let gipa = dl::sym(lib, b"vkGetInstanceProcAddr\0");
        if gipa.is_null() {
            return Err("the Vulkan library lacks vkGetInstanceProcAddr".into());
        }
        let gipa: GetInstanceProcAddr = std::mem::transmute(gipa);
        let create = gipa(std::ptr::null_mut(), b"vkCreateInstance\0".as_ptr() as _);
        if create.is_null() {
            return Err("the Vulkan library lacks vkCreateInstance".into());
        }
        let create: CreateInstance = std::mem::transmute(create);
        let enum_ver = gipa(std::ptr::null_mut(), b"vkEnumerateInstanceVersion\0".as_ptr() as _);
        let mut api = (1 << 22) | (1 << 12);
        if !enum_ver.is_null() {
            let f: unsafe extern "system" fn(*mut u32) -> VkResult = std::mem::transmute(enum_ver);
            let mut supported = 0u32;
            if f(&mut supported) == 0 && supported >= api {
                api = supported.min((1 << 22) | (3 << 12));
            }
        }
        let app = ApplicationInfo { sType: 0, pNext: std::ptr::null(), pApplicationName: b"finch\0".as_ptr() as _,
            applicationVersion: 1, pEngineName: std::ptr::null(), engineVersion: 0, apiVersion: api };
        let info = InstanceCreateInfo { sType: 1, pNext: std::ptr::null(), flags: 0, pApplicationInfo: &app,
            enabledLayerCount: 0, ppEnabledLayerNames: std::ptr::null(), enabledExtensionCount: 0,
            ppEnabledExtensionNames: std::ptr::null() };
        let mut instance: Ptr = std::ptr::null_mut();
        check(create(&info, std::ptr::null(), &mut instance), "vkCreateInstance")?;
        match Fns::load(gipa, instance) {
            Ok(f) => Ok((f, instance)),
            Err(e) => {
                let destroy = gipa(instance, b"vkDestroyInstance\0".as_ptr() as _);
                if !destroy.is_null() {
                    std::mem::transmute::<*mut c_void, unsafe extern "system" fn(Ptr, *const c_void)>(destroy)(instance, std::ptr::null());
                }
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn vulkan_struct_sizes_match_c_abi() {
        assert_eq!(size_of::<Properties>(), 824);
        assert_eq!(size_of::<PhysicalDeviceFeatures2>(), 240);
        assert_eq!(size_of::<PhysicalDeviceProperties2>(), 840);
        assert_eq!(size_of::<PhysicalDevice16BitStorageFeatures>(), 32);
        assert_eq!(size_of::<PhysicalDeviceShaderFloat16Int8Features>(), 24);
        assert_eq!(size_of::<PhysicalDeviceVulkanMemoryModelFeatures>(), 32);
        assert_eq!(size_of::<PhysicalDeviceCooperativeMatrixFeaturesKHR>(), 24);
        assert_eq!(size_of::<PhysicalDeviceCooperativeMatrixPropertiesKHR>(), 24);
        assert_eq!(size_of::<CooperativeMatrixPropertiesKHR>(), 56);
        assert_eq!(size_of::<PhysicalDeviceSubgroupProperties>(), 32);
    }
}
