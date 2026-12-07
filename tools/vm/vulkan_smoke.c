// End-to-end Vulkan 1.4 hardware smoke test for nvidia_rs + nvidia_rs_drm + nvidia_rs_modeset.
// Exercises:
//   1. DRM UAPI (/dev/dri/renderD128): VERSION, NVIDIA_GET_DEV_INFO, DMABUF_SUPPORTED,
//      FENCE_SUPPORTED, GET_CLIENT_CAPABILITY.
//   2. Vulkan instance + physical device enumeration + logical device creation.
//   3. DEVICE_LOCAL VRAM buffer + HOST_VISIBLE|HOST_COHERENT staging buffer.
//   4. Hardware vkCmdFillBuffer (0xdeadbeef) + vkCmdCopyBuffer + VkFence wait + readback check.
//   5. Hardware SPIR-V compute shader dispatch (data[i] = data[i] * 3 + 7) on 256 elements in
//      DEVICE_LOCAL VRAM, DMA readback to staging, and bit-exact verification.
//
// Zero external header dependencies: loads libvulkan.so.1 dynamically via dlopen.
// Build: gcc -O2 -Wall -Wextra tools/vm/vulkan_smoke.c -ldl -o target/vk/vulkan_smoke

#include <dlfcn.h>
#include <errno.h>
#include <stdbool.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef int32_t VkResult;

typedef struct VkInstance_T *VkInstance;
typedef struct VkPhysicalDevice_T *VkPhysicalDevice;
typedef struct VkDevice_T *VkDevice;
typedef struct VkQueue_T *VkQueue;
typedef struct VkCommandBuffer_T *VkCommandBuffer;

typedef uint64_t VkBuffer;
typedef uint64_t VkDeviceMemory;
typedef uint64_t VkCommandPool;
typedef uint64_t VkFence;
typedef uint64_t VkShaderModule;
typedef uint64_t VkDescriptorSetLayout;
typedef uint64_t VkDescriptorPool;
typedef uint64_t VkDescriptorSet;
typedef uint64_t VkPipelineLayout;
typedef uint64_t VkPipeline;
typedef uint64_t VkPipelineCache;

enum {
    VK_SUCCESS = 0,
    VK_INCOMPLETE = 5,
    VK_STRUCTURE_TYPE_APPLICATION_INFO = 0,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
    VK_STRUCTURE_TYPE_SUBMIT_INFO = 4,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT = 1000353000,
};

enum {
    VK_API_VERSION_1_3 = (1u << 22) | (3u << 12),
    VK_API_VERSION_1_4 = (1u << 22) | (4u << 12),
    VK_QUEUE_GRAPHICS_BIT = 0x1,
    VK_QUEUE_COMPUTE_BIT = 0x2,
    VK_QUEUE_TRANSFER_BIT = 0x4,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 0x1,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 0x2,
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 0x4,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT = 0x1,
    VK_BUFFER_USAGE_TRANSFER_DST_BIT = 0x2,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x20,
    VK_SHARING_MODE_EXCLUSIVE = 0,
    VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0,
    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 0x1,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7,
    VK_SHADER_STAGE_COMPUTE_BIT = 0x20,
    VK_PIPELINE_BIND_POINT_COMPUTE = 1,
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT = 0x800,
    VK_PIPELINE_STAGE_TRANSFER_BIT = 0x1000,
    VK_PIPELINE_STAGE_HOST_BIT = 0x4000,
    VK_ACCESS_SHADER_READ_BIT = 0x20,
    VK_ACCESS_SHADER_WRITE_BIT = 0x40,
    VK_ACCESS_TRANSFER_READ_BIT = 0x800,
    VK_ACCESS_TRANSFER_WRITE_BIT = 0x1000,
    VK_ACCESS_HOST_READ_BIT = 0x2000,
};

typedef struct {
    uint32_t sType;
    const void *pNext;
    const char *pApplicationName;
    uint32_t applicationVersion;
    const char *pEngineName;
    uint32_t engineVersion;
    uint32_t apiVersion;
} VkApplicationInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    const VkApplicationInfo *pApplicationInfo;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char deviceName[256];
    uint8_t pipelineCacheUUID[16];
    uint8_t pad[1024];
} VkPhysicalDeviceProperties;

typedef struct {
    uint32_t sType;
    void *pNext;
    VkBool32 hasPrimary;
    VkBool32 hasRender;
    int64_t primaryMajor;
    int64_t primaryMinor;
    int64_t renderMajor;
    int64_t renderMinor;
} VkPhysicalDeviceDrmPropertiesEXT;

typedef struct {
    uint32_t sType;
    void *pNext;
    VkPhysicalDeviceProperties properties;
} VkPhysicalDeviceProperties2;

typedef struct {
    VkFlags queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImageTransferGranularity[3];
} VkQueueFamilyProperties;

typedef struct {
    VkFlags propertyFlags;
    uint32_t heapIndex;
} VkMemoryType;

typedef struct {
    VkDeviceSize size;
    VkFlags flags;
} VkMemoryHeap;

typedef struct {
    uint32_t memoryTypeCount;
    VkMemoryType memoryTypes[32];
    uint32_t memoryHeapCount;
    VkMemoryHeap memoryHeaps[16];
} VkPhysicalDeviceMemoryProperties;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
    uint32_t queueCount;
    const float *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueCreateInfoCount;
    const VkDeviceQueueCreateInfo *pQueueCreateInfos;
    uint32_t enabledLayerCount;
    const char *const *ppEnabledLayerNames;
    uint32_t enabledExtensionCount;
    const char *const *ppEnabledExtensionNames;
    const void *pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    VkDeviceSize size;
    VkFlags usage;
    uint32_t sharingMode;
    uint32_t queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t memoryTypeBits;
} VkMemoryRequirements;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkDeviceSize allocationSize;
    uint32_t memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkCommandPool commandPool;
    uint32_t level;
    uint32_t commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    const void *pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
} VkBufferCopy;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags srcAccessMask;
    VkFlags dstAccessMask;
} VkMemoryBarrier;

typedef struct {
    uint32_t sType;
    const void *pNext;
    uint32_t waitSemaphoreCount;
    const uint64_t *pWaitSemaphores;
    const VkFlags *pWaitDstStageMask;
    uint32_t commandBufferCount;
    const VkCommandBuffer *pCommandBuffers;
    uint32_t signalSemaphoreCount;
    const uint64_t *pSignalSemaphores;
} VkSubmitInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
} VkFenceCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    size_t codeSize;
    const uint32_t *pCode;
} VkShaderModuleCreateInfo;

typedef struct {
    uint32_t binding;
    uint32_t descriptorType;
    uint32_t descriptorCount;
    VkFlags stageFlags;
    const uint64_t *pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t bindingCount;
    const VkDescriptorSetLayoutBinding *pBindings;
} VkDescriptorSetLayoutCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t setLayoutCount;
    const VkDescriptorSetLayout *pSetLayouts;
    uint32_t pushConstantRangeCount;
    const void *pPushConstantRanges;
} VkPipelineLayoutCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    VkFlags stage;
    VkShaderModule module;
    const char *pName;
    const void *pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout layout;
    VkPipeline basePipelineHandle;
    int32_t basePipelineIndex;
} VkComputePipelineCreateInfo;

typedef struct {
    uint32_t type;
    uint32_t descriptorCount;
} VkDescriptorPoolSize;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkFlags flags;
    uint32_t maxSets;
    uint32_t poolSizeCount;
    const VkDescriptorPoolSize *pPoolSizes;
} VkDescriptorPoolCreateInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkDescriptorPool descriptorPool;
    uint32_t descriptorSetCount;
    const VkDescriptorSetLayout *pSetLayouts;
} VkDescriptorSetAllocateInfo;

typedef struct {
    VkBuffer buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
} VkDescriptorBufferInfo;

typedef struct {
    uint32_t sType;
    const void *pNext;
    VkDescriptorSet dstSet;
    uint32_t dstBinding;
    uint32_t dstArrayElement;
    uint32_t descriptorCount;
    uint32_t descriptorType;
    const void *pImageInfo;
    const VkDescriptorBufferInfo *pBufferInfo;
    const uint64_t *pTexelBufferView;
} VkWriteDescriptorSet;

// DRM UAPI structs matching NVIDIA 580.126.09 nvidia-drm-ioctl.h
struct drm_version_uapi {
    int version_major;
    int version_minor;
    int version_patchlevel;
    size_t name_len;
    char *name;
    size_t date_len;
    char *date;
    size_t desc_len;
    char *desc;
};

struct drm_nvidia_get_dev_info_params {
    uint32_t gpu_id;
    uint32_t mig_device;
    uint32_t primary_index;
    uint32_t supports_alloc;
    uint32_t generic_page_kind;
    uint32_t page_kind_generation;
    uint32_t sector_layout;
    uint32_t supports_sync_fd;
    uint32_t supports_semsurf;
};

struct drm_nvidia_get_client_capability_params {
    uint64_t capability;
    uint64_t value;
};

#define DRM_IOCTL_VERSION_UAPI _IOWR('d', 0x00, struct drm_version_uapi)
#define DRM_IOCTL_NVIDIA_GET_DEV_INFO _IOWR('d', 0x40 + 0x03, struct drm_nvidia_get_dev_info_params)
#define DRM_IOCTL_NVIDIA_FENCE_SUPPORTED _IO('d', 0x40 + 0x04)
#define DRM_IOCTL_NVIDIA_GET_CLIENT_CAPABILITY _IOWR('d', 0x40 + 0x08, struct drm_nvidia_get_client_capability_params)
#define DRM_IOCTL_NVIDIA_DMABUF_SUPPORTED _IO('d', 0x40 + 0x0f)

struct drm_target_info {
    int64_t dev_major;
    int64_t dev_minor;
    uint32_t gpu_id;
};

static int open_nvidia_drm_node(const char *explicit_path, char *out_path, size_t out_sz) {
    char cand[64];
    for (int pass = 0; pass < 2; pass++) {
        int limit = explicit_path ? 1 : 8;
        for (int idx = 0; idx < limit; idx++) {
            const char *path = explicit_path;
            if (!path) {
                if (pass == 0)
                    snprintf(cand, sizeof(cand), "/dev/dri/renderD%d", 128 + idx);
                else
                    snprintf(cand, sizeof(cand), "/dev/dri/card%d", idx);
                path = cand;
            }
            int fd = open(path, O_RDWR);
            if (fd < 0)
                continue;
            char name[64] = {0}, date[64] = {0}, desc[128] = {0};
            struct drm_version_uapi ver = {
                .name_len = sizeof(name) - 1, .name = name,
                .date_len = sizeof(date) - 1, .date = date,
                .desc_len = sizeof(desc) - 1, .desc = desc,
            };
            if (ioctl(fd, DRM_IOCTL_VERSION_UAPI, &ver) == 0 && strcmp(name, "nvidia-drm") == 0) {
                snprintf(out_path, out_sz, "%s", path);
                return fd;
            }
            close(fd);
            if (explicit_path)
                return -1;
        }
        if (explicit_path)
            break;
    }
    return -1;
}

static int check_drm_uapi(const char *explicit_path, struct drm_target_info *out) {
    char used[64] = {0};
    int fd = open_nvidia_drm_node(explicit_path, used, sizeof(used));
    if (fd < 0) {
        fprintf(stderr, "DRM: no nvidia-drm node found\n");
        return -1;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        fprintf(stderr, "DRM: fstat(%s) failed: %s\n", used, strerror(errno));
        close(fd);
        return -1;
    }

    struct drm_nvidia_get_dev_info_params info = {0};
    if (ioctl(fd, DRM_IOCTL_NVIDIA_GET_DEV_INFO, &info) != 0) {
        fprintf(stderr, "DRM: GET_DEV_INFO failed: %s\n", strerror(errno));
        close(fd);
        return -1;
    }

    int fence_rc = ioctl(fd, DRM_IOCTL_NVIDIA_FENCE_SUPPORTED);
    int fence_err = fence_rc == 0 ? 0 : errno;
    int dmabuf_rc = ioctl(fd, DRM_IOCTL_NVIDIA_DMABUF_SUPPORTED);
    int dmabuf_err = dmabuf_rc == 0 ? 0 : errno;
    struct drm_nvidia_get_client_capability_params cap = {.capability = 1, .value = 0};
    int cap_rc = ioctl(fd, DRM_IOCTL_NVIDIA_GET_CLIENT_CAPABILITY, &cap);
    int cap_err = cap_rc == 0 ? 0 : errno;
    close(fd);
    // Stock nvidia-drm-drv.c (580.178.04) registers NVIDIA_GET_CLIENT_CAPABILITY without
    // DRM_RENDER_ALLOW, and so does the standalone nvidia_rs_drm: on a render node the DRM core
    // refuses it with EACCES before the driver sees it. Only a primary node must answer.
    bool render_node = minor(st.st_rdev) >= 128;
    bool cap_ok = cap_rc == 0 || (render_node && cap_err == EACCES);

    printf("DRM_OK node=%s dev=%u:%u driver=nvidia-drm gpu_id=0x%x primary=%u alloc=%u fence_err=%d dmabuf_err=%d cap1_rc=%d cap1_err=%d cap1=%llu\n",
           used, major(st.st_rdev), minor(st.st_rdev), info.gpu_id, info.primary_index,
           info.supports_alloc, fence_err, dmabuf_err, cap_rc, cap_err, (unsigned long long)cap.value);

    if (info.gpu_id == 0 || !cap_ok ||
        (fence_rc != 0 && fence_err != EOPNOTSUPP) ||
        (dmabuf_rc != 0 && dmabuf_err != EOPNOTSUPP)) {
        fprintf(stderr, "DRM: unexpected UAPI values\n");
        return -1;
    }
    out->dev_major = (int64_t)major(st.st_rdev);
    out->dev_minor = (int64_t)minor(st.st_rdev);
    out->gpu_id = info.gpu_id;
    return 0;
}

// SPIR-V 1.0 compute shader:
//   layout(local_size_x = 64) in;
//   layout(set = 0, binding = 0) buffer Buf { uint data[]; };
//   void main() { uint i = gl_GlobalInvocationID.x; data[i] = data[i] * 3u + 7u; }
static const uint32_t kComputeSpv[] = {
    // Header: magic, SPIR-V 1.0, generator=0, bound=26, schema=0
    0x07230203u, 0x00010000u, 0u, 26u, 0u,
    // OpCapability Shader
    (2u << 16) | 17u, 1u,
    // OpMemoryModel Logical GLSL450
    (3u << 16) | 14u, 0u, 1u,
    // OpEntryPoint GLCompute %4 "main" %11
    (6u << 16) | 15u, 5u, 4u, 0x6e69616du, 0x00000000u, 11u,
    // OpExecutionMode %4 LocalSize 64 1 1
    (6u << 16) | 16u, 4u, 17u, 64u, 1u, 1u,
    // OpDecorate %11 BuiltIn GlobalInvocationId(28)
    (4u << 16) | 71u, 11u, 11u, 28u,
    // OpDecorate %12 ArrayStride 4
    (4u << 16) | 71u, 12u, 6u, 4u,
    // OpMemberDecorate %13 0 Offset 0
    (5u << 16) | 72u, 13u, 0u, 35u, 0u,
    // OpDecorate %13 BufferBlock(3)
    (3u << 16) | 71u, 13u, 3u,
    // OpDecorate %15 DescriptorSet 0
    (4u << 16) | 71u, 15u, 34u, 0u,
    // OpDecorate %15 Binding 0
    (4u << 16) | 71u, 15u, 33u, 0u,
    // Types & constants
    (2u << 16) | 19u, 2u,                  // %2 = OpTypeVoid
    (3u << 16) | 33u, 3u, 2u,              // %3 = OpTypeFunction %2
    (4u << 16) | 21u, 6u, 32u, 0u,         // %6 = OpTypeInt 32 0 (u32)
    (4u << 16) | 43u, 6u, 7u, 0u,          // %7 = OpConstant %6 0
    (4u << 16) | 43u, 6u, 8u, 3u,          // %8 = OpConstant %6 3
    (4u << 16) | 43u, 6u, 18u, 7u,         // %18 = OpConstant %6 7
    (4u << 16) | 23u, 9u, 6u, 3u,          // %9 = OpTypeVector %6 3
    (4u << 16) | 32u, 10u, 1u, 9u,         // %10 = OpTypePointer Input %9
    (4u << 16) | 59u, 10u, 11u, 1u,        // %11 = OpVariable %10 Input
    (3u << 16) | 29u, 12u, 6u,             // %12 = OpTypeRuntimeArray %6
    (3u << 16) | 30u, 13u, 12u,            // %13 = OpTypeStruct %12
    (4u << 16) | 32u, 14u, 2u, 13u,        // %14 = OpTypePointer Uniform %13
    (4u << 16) | 59u, 14u, 15u, 2u,        // %15 = OpVariable %14 Uniform
    (4u << 16) | 32u, 16u, 1u, 6u,         // %16 = OpTypePointer Input %6
    (4u << 16) | 32u, 17u, 2u, 6u,         // %17 = OpTypePointer Uniform %6
    // Function %4 = main()
    (5u << 16) | 54u, 2u, 4u, 0u, 3u,      // OpFunction %2 %4 None %3
    (2u << 16) | 248u, 5u,                 // %5 = OpLabel
    (5u << 16) | 65u, 16u, 19u, 11u, 7u,   // %19 = OpAccessChain %16 %11 %7
    (4u << 16) | 61u, 6u, 20u, 19u,        // %20 = OpLoad %6 %19
    (6u << 16) | 65u, 17u, 21u, 15u, 7u, 20u, // %21 = OpAccessChain %17 %15 %7 %20
    (4u << 16) | 61u, 6u, 22u, 21u,        // %22 = OpLoad %6 %21
    (5u << 16) | 132u, 6u, 23u, 22u, 8u,   // %23 = OpIMul %6 %22 %8
    (5u << 16) | 128u, 6u, 24u, 23u, 18u,  // %24 = OpIAdd %6 %23 %18
    (3u << 16) | 62u, 21u, 24u,            // OpStore %21 %24
    (1u << 16) | 253u,                     // OpReturn
    (1u << 16) | 56u,                      // OpFunctionEnd
};

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits, VkFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((bits & (1u << i)) && ((mp->memoryTypes[i].propertyFlags & req) == req)) {
            return i;
        }
    }
    return UINT32_MAX;
}

#define VK_LOAD(name) fn_##name = dlsym(lib, #name); if (!fn_##name) { fprintf(stderr, "missing %s\n", #name); return 1; }
#define VK_CHECK(expr) do { VkResult _r = (expr); if (_r != VK_SUCCESS) { fprintf(stderr, "FAIL %s -> %d\n", #expr, _r); return 1; } } while (0)

int main(int argc, char **argv) {
    struct drm_target_info drm_target = {0};
    const char *explicit_drm = argc > 1 ? argv[1] : NULL;
    if (check_drm_uapi(explicit_drm, &drm_target) != 0) {
        return 1;
    }

    void *lib = dlopen("libvulkan.so.1", RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "dlopen libvulkan.so.1 failed: %s\n", dlerror());
        return 1;
    }

    VkResult (*fn_vkEnumerateInstanceVersion)(uint32_t *);
    VkResult (*fn_vkCreateInstance)(const VkInstanceCreateInfo *, const void *, VkInstance *);
    void (*fn_vkDestroyInstance)(VkInstance, const void *);
    VkResult (*fn_vkEnumeratePhysicalDevices)(VkInstance, uint32_t *, VkPhysicalDevice *);
    void (*fn_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties *);
    void (*fn_vkGetPhysicalDeviceProperties2)(VkPhysicalDevice, VkPhysicalDeviceProperties2 *);
    void (*fn_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
    void (*fn_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);
    VkResult (*fn_vkCreateDevice)(VkPhysicalDevice, const VkDeviceCreateInfo *, const void *, VkDevice *);
    void (*fn_vkDestroyDevice)(VkDevice, const void *);
    void (*fn_vkGetDeviceQueue)(VkDevice, uint32_t, uint32_t, VkQueue *);
    VkResult (*fn_vkCreateBuffer)(VkDevice, const VkBufferCreateInfo *, const void *, VkBuffer *);
    void (*fn_vkDestroyBuffer)(VkDevice, VkBuffer, const void *);
    void (*fn_vkGetBufferMemoryRequirements)(VkDevice, VkBuffer, VkMemoryRequirements *);
    VkResult (*fn_vkAllocateMemory)(VkDevice, const VkMemoryAllocateInfo *, const void *, VkDeviceMemory *);
    void (*fn_vkFreeMemory)(VkDevice, VkDeviceMemory, const void *);
    VkResult (*fn_vkBindBufferMemory)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
    VkResult (*fn_vkMapMemory)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void **);
    void (*fn_vkUnmapMemory)(VkDevice, VkDeviceMemory);
    VkResult (*fn_vkCreateCommandPool)(VkDevice, const VkCommandPoolCreateInfo *, const void *, VkCommandPool *);
    void (*fn_vkDestroyCommandPool)(VkDevice, VkCommandPool, const void *);
    VkResult (*fn_vkAllocateCommandBuffers)(VkDevice, const VkCommandBufferAllocateInfo *, VkCommandBuffer *);
    VkResult (*fn_vkBeginCommandBuffer)(VkCommandBuffer, const VkCommandBufferBeginInfo *);
    VkResult (*fn_vkEndCommandBuffer)(VkCommandBuffer);
    void (*fn_vkCmdFillBuffer)(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, uint32_t);
    void (*fn_vkCmdCopyBuffer)(VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy *);
    void (*fn_vkCmdPipelineBarrier)(VkCommandBuffer, VkFlags, VkFlags, VkFlags, uint32_t, const VkMemoryBarrier *, uint32_t, const void *, uint32_t, const void *);
    VkResult (*fn_vkCreateFence)(VkDevice, const VkFenceCreateInfo *, const void *, VkFence *);
    void (*fn_vkDestroyFence)(VkDevice, VkFence, const void *);
    VkResult (*fn_vkWaitForFences)(VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t);
    VkResult (*fn_vkResetFences)(VkDevice, uint32_t, const VkFence *);
    VkResult (*fn_vkQueueSubmit)(VkQueue, uint32_t, const VkSubmitInfo *, VkFence);
    VkResult (*fn_vkQueueWaitIdle)(VkQueue);
    VkResult (*fn_vkCreateShaderModule)(VkDevice, const VkShaderModuleCreateInfo *, const void *, VkShaderModule *);
    void (*fn_vkDestroyShaderModule)(VkDevice, VkShaderModule, const void *);
    VkResult (*fn_vkCreateDescriptorSetLayout)(VkDevice, const VkDescriptorSetLayoutCreateInfo *, const void *, VkDescriptorSetLayout *);
    void (*fn_vkDestroyDescriptorSetLayout)(VkDevice, VkDescriptorSetLayout, const void *);
    VkResult (*fn_vkCreatePipelineLayout)(VkDevice, const VkPipelineLayoutCreateInfo *, const void *, VkPipelineLayout *);
    void (*fn_vkDestroyPipelineLayout)(VkDevice, VkPipelineLayout, const void *);
    VkResult (*fn_vkCreateComputePipelines)(VkDevice, VkPipelineCache, uint32_t, const VkComputePipelineCreateInfo *, const void *, VkPipeline *);
    void (*fn_vkDestroyPipeline)(VkDevice, VkPipeline, const void *);
    VkResult (*fn_vkCreateDescriptorPool)(VkDevice, const VkDescriptorPoolCreateInfo *, const void *, VkDescriptorPool *);
    void (*fn_vkDestroyDescriptorPool)(VkDevice, VkDescriptorPool, const void *);
    VkResult (*fn_vkAllocateDescriptorSets)(VkDevice, const VkDescriptorSetAllocateInfo *, VkDescriptorSet *);
    void (*fn_vkUpdateDescriptorSets)(VkDevice, uint32_t, const VkWriteDescriptorSet *, uint32_t, const void *);
    void (*fn_vkCmdBindPipeline)(VkCommandBuffer, uint32_t, VkPipeline);
    void (*fn_vkCmdBindDescriptorSets)(VkCommandBuffer, uint32_t, VkPipelineLayout, uint32_t, uint32_t, const VkDescriptorSet *, uint32_t, const uint32_t *);
    void (*fn_vkCmdDispatch)(VkCommandBuffer, uint32_t, uint32_t, uint32_t);

    VK_LOAD(vkEnumerateInstanceVersion);
    VK_LOAD(vkCreateInstance);
    VK_LOAD(vkDestroyInstance);
    VK_LOAD(vkEnumeratePhysicalDevices);
    VK_LOAD(vkGetPhysicalDeviceProperties);
    fn_vkGetPhysicalDeviceProperties2 = dlsym(lib, "vkGetPhysicalDeviceProperties2");
    VK_LOAD(vkGetPhysicalDeviceQueueFamilyProperties);
    VK_LOAD(vkGetPhysicalDeviceMemoryProperties);
    VK_LOAD(vkCreateDevice);
    VK_LOAD(vkDestroyDevice);
    VK_LOAD(vkGetDeviceQueue);
    VK_LOAD(vkCreateBuffer);
    VK_LOAD(vkDestroyBuffer);
    VK_LOAD(vkGetBufferMemoryRequirements);
    VK_LOAD(vkAllocateMemory);
    VK_LOAD(vkFreeMemory);
    VK_LOAD(vkBindBufferMemory);
    VK_LOAD(vkMapMemory);
    VK_LOAD(vkUnmapMemory);
    VK_LOAD(vkCreateCommandPool);
    VK_LOAD(vkDestroyCommandPool);
    VK_LOAD(vkAllocateCommandBuffers);
    VK_LOAD(vkBeginCommandBuffer);
    VK_LOAD(vkEndCommandBuffer);
    VK_LOAD(vkCmdFillBuffer);
    VK_LOAD(vkCmdCopyBuffer);
    VK_LOAD(vkCmdPipelineBarrier);
    VK_LOAD(vkCreateFence);
    VK_LOAD(vkDestroyFence);
    VK_LOAD(vkWaitForFences);
    VK_LOAD(vkResetFences);
    VK_LOAD(vkQueueSubmit);
    VK_LOAD(vkQueueWaitIdle);
    VK_LOAD(vkCreateShaderModule);
    VK_LOAD(vkDestroyShaderModule);
    VK_LOAD(vkCreateDescriptorSetLayout);
    VK_LOAD(vkDestroyDescriptorSetLayout);
    VK_LOAD(vkCreatePipelineLayout);
    VK_LOAD(vkDestroyPipelineLayout);
    VK_LOAD(vkCreateComputePipelines);
    VK_LOAD(vkDestroyPipeline);
    VK_LOAD(vkCreateDescriptorPool);
    VK_LOAD(vkDestroyDescriptorPool);
    VK_LOAD(vkAllocateDescriptorSets);
    VK_LOAD(vkUpdateDescriptorSets);
    VK_LOAD(vkCmdBindPipeline);
    VK_LOAD(vkCmdBindDescriptorSets);
    VK_LOAD(vkCmdDispatch);

    uint32_t loader_ver = 0;
    VK_CHECK(fn_vkEnumerateInstanceVersion(&loader_ver));
    // The device must be Vulkan 1.4 (checked below); the loader only needs 1.3, which is what
    // Ubuntu 24.04 / Debian 13 ship (1.3.275). Ask the instance for what the loader offers.
    if (loader_ver < VK_API_VERSION_1_3) {
        fprintf(stderr, "Vulkan loader version %u.%u.%u < 1.3.0\n",
                (loader_ver >> 22) & 0x7f, (loader_ver >> 12) & 0x3ff, loader_ver & 0xfff);
        return 1;
    }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "nvdriver_vk_smoke",
        .apiVersion = loader_ver >= VK_API_VERSION_1_4 ? VK_API_VERSION_1_4 : VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    VkInstance inst = NULL;
    VK_CHECK(fn_vkCreateInstance(&ici, NULL, &inst));

    uint32_t dev_count = 0;
    VK_CHECK(fn_vkEnumeratePhysicalDevices(inst, &dev_count, NULL));
    if (dev_count == 0) {
        fprintf(stderr, "No Vulkan physical devices found\n");
        return 1;
    }
    VkPhysicalDevice pds[8];
    if (dev_count > 8) dev_count = 8;
    VkResult er = fn_vkEnumeratePhysicalDevices(inst, &dev_count, pds);
    if (er != VK_SUCCESS && er != VK_INCOMPLETE) {
        fprintf(stderr, "vkEnumeratePhysicalDevices failed: %d\n", er);
        return 1;
    }

    VkPhysicalDevice pd = NULL;
    VkPhysicalDeviceProperties props;
    memset(&props, 0, sizeof(props));
    for (uint32_t i = 0; i < dev_count; i++) {
        if (fn_vkGetPhysicalDeviceProperties2) {
            VkPhysicalDeviceDrmPropertiesEXT drm_p = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT,
            };
            VkPhysicalDeviceProperties2 p2 = {
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                .pNext = &drm_p,
            };
            fn_vkGetPhysicalDeviceProperties2(pds[i], &p2);
            if (p2.properties.vendorID == 0x10de) {
                int drm_match =
                    (drm_p.hasRender && drm_p.renderMajor == drm_target.dev_major &&
                     drm_p.renderMinor == drm_target.dev_minor) ||
                    (drm_p.hasPrimary && drm_p.primaryMajor == drm_target.dev_major &&
                     drm_p.primaryMinor == drm_target.dev_minor);
                if (drm_match) {
                    pd = pds[i];
                    props = p2.properties;
                    break;
                }
                if (!pd && !drm_p.hasRender && !drm_p.hasPrimary) {
                    pd = pds[i];
                    props = p2.properties;
                }
            }
        } else {
            fn_vkGetPhysicalDeviceProperties(pds[i], &props);
            if (props.vendorID == 0x10de) {
                pd = pds[i];
                break;
            }
        }
    }
    if (!pd) {
        fprintf(stderr, "No Vulkan physical device matched DRM node %lld:%lld\n",
                (long long)drm_target.dev_major, (long long)drm_target.dev_minor);
        return 1;
    }
    printf("VK_DEVICE name=\"%s\" vendor=0x%04x device=0x%04x api=%u.%u.%u\n",
           props.deviceName, props.vendorID, props.deviceID,
           (props.apiVersion >> 22) & 0x7f, (props.apiVersion >> 12) & 0x3ff, props.apiVersion & 0xfff);
    if (props.vendorID != 0x10de || props.apiVersion < VK_API_VERSION_1_4) {
        fprintf(stderr, "Expected NVIDIA Vulkan 1.4+ device, got vendor=0x%04x api=0x%x\n",
                props.vendorID, props.apiVersion);
        return 1;
    }

    uint32_t qf_count = 0;
    fn_vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, NULL);
    VkQueueFamilyProperties qfs[16];
    if (qf_count > 16) qf_count = 16;
    fn_vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs);
    uint32_t qf_idx = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; i++) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
            qf_idx = i;
            break;
        }
    }
    if (qf_idx == UINT32_MAX) {
        fprintf(stderr, "No compute queue family\n");
        return 1;
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qf_idx,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    VkDevice dev = NULL;
    VK_CHECK(fn_vkCreateDevice(pd, &dci, NULL, &dev));
    VkQueue queue = NULL;
    fn_vkGetDeviceQueue(dev, qf_idx, 0, &queue);

    VkPhysicalDeviceMemoryProperties mp;
    fn_vkGetPhysicalDeviceMemoryProperties(pd, &mp);

    const uint32_t N = 256;
    const VkDeviceSize buf_bytes = N * sizeof(uint32_t);

    VkBufferCreateInfo bci_dev = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = buf_bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBufferCreateInfo bci_host = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = buf_bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer dev_buf = 0, host_buf = 0;
    VK_CHECK(fn_vkCreateBuffer(dev, &bci_dev, NULL, &dev_buf));
    VK_CHECK(fn_vkCreateBuffer(dev, &bci_host, NULL, &host_buf));

    VkMemoryRequirements req_dev, req_host;
    fn_vkGetBufferMemoryRequirements(dev, dev_buf, &req_dev);
    fn_vkGetBufferMemoryRequirements(dev, host_buf, &req_host);

    uint32_t mt_dev = find_mem_type(&mp, req_dev.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    uint32_t mt_host = find_mem_type(&mp, req_host.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt_dev == UINT32_MAX || mt_host == UINT32_MAX) {
        fprintf(stderr, "Missing memory type (dev=%u host=%u)\n", mt_dev, mt_host);
        return 1;
    }

    VkMemoryAllocateInfo mai_dev = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req_dev.size,
        .memoryTypeIndex = mt_dev,
    };
    VkMemoryAllocateInfo mai_host = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req_host.size,
        .memoryTypeIndex = mt_host,
    };
    VkDeviceMemory dev_mem = 0, host_mem = 0;
    VK_CHECK(fn_vkAllocateMemory(dev, &mai_dev, NULL, &dev_mem));
    VK_CHECK(fn_vkAllocateMemory(dev, &mai_host, NULL, &host_mem));
    VK_CHECK(fn_vkBindBufferMemory(dev, dev_buf, dev_mem, 0));
    VK_CHECK(fn_vkBindBufferMemory(dev, host_buf, host_mem, 0));

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = qf_idx,
    };
    VkCommandPool pool = 0;
    VK_CHECK(fn_vkCreateCommandPool(dev, &cpci, NULL, &pool));

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 2,
    };
    VkCommandBuffer cbs[2] = {NULL, NULL};
    VK_CHECK(fn_vkAllocateCommandBuffers(dev, &cbai, cbs));

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = 0;
    VK_CHECK(fn_vkCreateFence(dev, &fci, NULL, &fence));

    // ---- Test 1: Hardware VRAM Fill + DMA Copy ----
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VK_CHECK(fn_vkBeginCommandBuffer(cbs[0], &cbbi));
    fn_vkCmdFillBuffer(cbs[0], dev_buf, 0, buf_bytes, 0xdeadbeefu);
    VkMemoryBarrier bar_fill = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
    };
    fn_vkCmdPipelineBarrier(cbs[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 1, &bar_fill, 0, NULL, 0, NULL);
    VkBufferCopy copy_region = {.srcOffset = 0, .dstOffset = 0, .size = buf_bytes};
    fn_vkCmdCopyBuffer(cbs[0], dev_buf, host_buf, 1, &copy_region);
    VkMemoryBarrier bar_host_read = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    fn_vkCmdPipelineBarrier(cbs[0], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                            0, 1, &bar_host_read, 0, NULL, 0, NULL);
    VK_CHECK(fn_vkEndCommandBuffer(cbs[0]));

    VkSubmitInfo si0 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cbs[0],
    };
    VK_CHECK(fn_vkQueueSubmit(queue, 1, &si0, fence));
    VK_CHECK(fn_vkWaitForFences(dev, 1, &fence, 1, 5000000000ULL));
    VK_CHECK(fn_vkResetFences(dev, 1, &fence));

    uint32_t *mapped = NULL;
    VK_CHECK(fn_vkMapMemory(dev, host_mem, 0, buf_bytes, 0, (void **)&mapped));
    uint32_t fill_bad = 0;
    for (uint32_t i = 0; i < N; i++) {
        if (mapped[i] != 0xdeadbeefu) {
            if (fill_bad < 4) fprintf(stderr, "FILL mismatch [%u]=0x%08x\n", i, mapped[i]);
            fill_bad++;
        }
    }
    if (fill_bad != 0) {
        fprintf(stderr, "VK_TRANSFER_FAIL mismatches=%u\n", fill_bad);
        return 1;
    }
    printf("VK_TRANSFER_OK dwords=%u pattern=0xdeadbeef\n", N);

    // ---- Test 2: Hardware SPIR-V Compute Dispatch (data[i] = data[i] * 3 + 7) ----
    for (uint32_t i = 0; i < N; i++) {
        mapped[i] = 100u + i;
    }

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof(kComputeSpv),
        .pCode = kComputeSpv,
    };
    VkShaderModule shader = 0;
    VK_CHECK(fn_vkCreateShaderModule(dev, &smci, NULL, &shader));

    VkDescriptorSetLayoutBinding dslb = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &dslb,
    };
    VkDescriptorSetLayout dsl = 0;
    VK_CHECK(fn_vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));

    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
    };
    VkPipelineLayout pl = 0;
    VK_CHECK(fn_vkCreatePipelineLayout(dev, &plci, NULL, &pl));

    VkComputePipelineCreateInfo cp_info = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = shader,
            .pName = "main",
        },
        .layout = pl,
    };
    VkPipeline pipe = 0;
    VK_CHECK(fn_vkCreateComputePipelines(dev, 0, 1, &cp_info, NULL, &pipe));

    VkDescriptorPoolSize dps = {
        .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .descriptorCount = 1,
    };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    VkDescriptorPool dpool = 0;
    VK_CHECK(fn_vkCreateDescriptorPool(dev, &dpci, NULL, &dpool));

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VkDescriptorSet dset = 0;
    VK_CHECK(fn_vkAllocateDescriptorSets(dev, &dsai, &dset));

    VkDescriptorBufferInfo dbi = {.buffer = dev_buf, .offset = 0, .range = buf_bytes};
    VkWriteDescriptorSet wds = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = dset,
        .dstBinding = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        .pBufferInfo = &dbi,
    };
    fn_vkUpdateDescriptorSets(dev, 1, &wds, 0, NULL);

    VK_CHECK(fn_vkBeginCommandBuffer(cbs[1], &cbbi));
    fn_vkCmdCopyBuffer(cbs[1], host_buf, dev_buf, 1, &copy_region);
    VkMemoryBarrier bar_h2c = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
    };
    fn_vkCmdPipelineBarrier(cbs[1], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 1, &bar_h2c, 0, NULL, 0, NULL);
    fn_vkCmdBindPipeline(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    fn_vkCmdBindDescriptorSets(cbs[1], VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 0, NULL);
    fn_vkCmdDispatch(cbs[1], N / 64, 1, 1);
    VkMemoryBarrier bar_c2h = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
    };
    fn_vkCmdPipelineBarrier(cbs[1], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 1, &bar_c2h, 0, NULL, 0, NULL);
    fn_vkCmdCopyBuffer(cbs[1], dev_buf, host_buf, 1, &copy_region);
    fn_vkCmdPipelineBarrier(cbs[1], VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                            0, 1, &bar_host_read, 0, NULL, 0, NULL);
    VK_CHECK(fn_vkEndCommandBuffer(cbs[1]));

    VkSubmitInfo si1 = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cbs[1],
    };
    VK_CHECK(fn_vkQueueSubmit(queue, 1, &si1, fence));
    VK_CHECK(fn_vkWaitForFences(dev, 1, &fence, 1, 5000000000ULL));
    VK_CHECK(fn_vkQueueWaitIdle(queue));

    uint32_t comp_bad = 0;
    for (uint32_t i = 0; i < N; i++) {
        uint32_t want = (100u + i) * 3u + 7u;
        if (mapped[i] != want) {
            if (comp_bad < 4) fprintf(stderr, "COMPUTE mismatch [%u]=%u want=%u\n", i, mapped[i], want);
            comp_bad++;
        }
    }
    if (comp_bad != 0) {
        fprintf(stderr, "VK_COMPUTE_FAIL mismatches=%u\n", comp_bad);
        return 1;
    }
    printf("VK_COMPUTE_OK dwords=%u sample0=%u sample255=%u\n", N, mapped[0], mapped[N - 1]);

    fn_vkUnmapMemory(dev, host_mem);
    fn_vkDestroyDescriptorPool(dev, dpool, NULL);
    fn_vkDestroyPipeline(dev, pipe, NULL);
    fn_vkDestroyPipelineLayout(dev, pl, NULL);
    fn_vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    fn_vkDestroyShaderModule(dev, shader, NULL);
    fn_vkDestroyFence(dev, fence, NULL);
    fn_vkDestroyCommandPool(dev, pool, NULL);
    fn_vkDestroyBuffer(dev, host_buf, NULL);
    fn_vkDestroyBuffer(dev, dev_buf, NULL);
    fn_vkFreeMemory(dev, host_mem, NULL);
    fn_vkFreeMemory(dev, dev_mem, NULL);
    fn_vkDestroyDevice(dev, NULL);
    fn_vkDestroyInstance(inst, NULL);
    printf("VK_SMOKE_PASS\n");
    return 0;
}
