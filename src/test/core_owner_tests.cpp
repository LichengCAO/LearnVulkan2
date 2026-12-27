#include "my_vulkan/device.h"
#include <algorithm>
#include <string_view>
#include <type_traits>
#include <utility>

// Both vk-bootstrap and Volk dispatch through this in-process Vulkan driver.
// Only the loader entry point is substituted. Exercise the real Device and VMA.
namespace
{
using Facade = const MyDevice&;
static_assert(std::is_same_v<decltype(std::declval<Facade>().GetVkInstance()), VkInstance>);
static_assert(std::is_same_v<decltype(std::declval<Facade>().GetVkSurface()), VkSurfaceKHR>);
static_assert(std::is_same_v<decltype(std::declval<Facade>().GetVkPhysicalDevice()), VkPhysicalDevice>);
static_assert(std::is_same_v<decltype(std::declval<Facade>().GetVkDevice()), VkDevice>);
static_assert(std::is_same_v<decltype(std::declval<Facade>().GetQueueFamilyIndices()), const MyDevice::QueueFamilyIndices&>);

enum class Fail { Surface, MissingCompute, LogicalDevice, Semaphore, Never };
enum class Release { Semaphore, Swapchain, Sampler, Device, Surface, Messenger, Instance };

struct Driver
{
    Fail fail = Fail::Never;
    uintptr_t generation = 0;
    VkInstance instance{};
    VkSurfaceKHR surface{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    bool universalQueue = false;
    bool invalid = false;
    bool injected = false;
    unsigned waits = 0;
    std::vector<Release> releases;
} driver;

template<class T> auto Handle(uintptr_t id) -> T { return reinterpret_cast<T>(driver.generation * 100 + id); }

auto VKAPI_PTR EnumerateInstanceVersion(uint32_t* version) -> VkResult
{
    *version = VK_API_VERSION_1_3;
    return VK_SUCCESS;
}

auto VKAPI_PTR EnumerateInstanceLayerProperties(uint32_t* count, VkLayerProperties*) -> VkResult
{
    *count = 0;
    return VK_SUCCESS;
}

template<size_t N>
auto Extensions(const VkExtensionProperties (&items)[N], uint32_t* count, VkExtensionProperties* out) -> VkResult
{
    if (out) std::copy_n(items, N, out);
    *count = N;
    return VK_SUCCESS;
}

auto VKAPI_PTR EnumerateInstanceExtensionProperties(const char*, uint32_t* count, VkExtensionProperties* out) -> VkResult
{
    constexpr VkExtensionProperties items[] = {
        {"VK_KHR_surface"}, {"VK_KHR_win32_surface"}, {"VK_KHR_xlib_surface"}, {"VK_EXT_metal_surface"},
        {VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME}, {VK_EXT_DEBUG_UTILS_EXTENSION_NAME},
        {VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME}};
    return Extensions(items, count, out);
}

auto VKAPI_PTR CreateInstance(const VkInstanceCreateInfo*, const VkAllocationCallbacks*, VkInstance* out) -> VkResult
{
    CHECK_TRUE(!driver.instance);
    ++driver.generation;
    *out = driver.instance = Handle<VkInstance>(1);
    return VK_SUCCESS;
}

void VKAPI_PTR DestroyInstance(VkInstance instance, const VkAllocationCallbacks*)
{
    if (instance != driver.instance || !MyDevice::GetInstance().GetWindow()) driver.invalid = true;
    driver.instance = {};
    driver.physical = {};
    driver.releases.push_back(Release::Instance);
}

auto VKAPI_PTR CreateDebugUtilsMessengerEXT(VkInstance, const VkDebugUtilsMessengerCreateInfoEXT*,
    const VkAllocationCallbacks*, VkDebugUtilsMessengerEXT* out) -> VkResult
{
    *out = Handle<VkDebugUtilsMessengerEXT>(2);
    return VK_SUCCESS;
}

void VKAPI_PTR DestroyDebugUtilsMessengerEXT(VkInstance, VkDebugUtilsMessengerEXT, const VkAllocationCallbacks*)
{
    driver.releases.push_back(Release::Messenger);
}

void VKAPI_PTR DestroySurfaceKHR(VkInstance instance, VkSurfaceKHR surface, const VkAllocationCallbacks*)
{
    if (instance != driver.instance || surface != driver.surface || !MyDevice::GetInstance().GetWindow())
        driver.invalid = true;
    driver.surface = {};
    driver.releases.push_back(Release::Surface);
}

auto VKAPI_PTR EnumeratePhysicalDevices(VkInstance, uint32_t* count, VkPhysicalDevice* out) -> VkResult
{
    *count = 1;
    if (out) *out = driver.physical = Handle<VkPhysicalDevice>(4);
    return VK_SUCCESS;
}

auto VKAPI_PTR EnumerateDeviceExtensionProperties(VkPhysicalDevice, const char*, uint32_t* count,
    VkExtensionProperties* out) -> VkResult
{
    constexpr VkExtensionProperties items[] = {
        {VK_KHR_SWAPCHAIN_EXTENSION_NAME}, {VK_KHR_MAINTENANCE1_EXTENSION_NAME}, {VK_KHR_MAINTENANCE3_EXTENSION_NAME},
        {VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME}, {VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME},
        {VK_EXT_MESH_SHADER_EXTENSION_NAME}, {VK_KHR_SPIRV_1_4_EXTENSION_NAME}, {VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME},
        {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME}, {VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME},
        {VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME}, {VK_KHR_RAY_QUERY_EXTENSION_NAME}};
    return Extensions(items, count, out);
}

void VKAPI_PTR GetPhysicalDeviceProperties(VkPhysicalDevice physical, VkPhysicalDeviceProperties* out)
{
    CHECK_TRUE(physical == driver.physical);
    *out = {};
    out->apiVersion = VK_API_VERSION_1_3;
    out->deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    out->deviceID = static_cast<uint32_t>(driver.generation);
    out->limits.bufferImageGranularity = out->limits.nonCoherentAtomSize = out->limits.minMemoryMapAlignment = 64;
    out->limits.maxMemoryAllocationCount = 4096;
}

void VKAPI_PTR GetPhysicalDeviceProperties2(VkPhysicalDevice physical, VkPhysicalDeviceProperties2* out)
{
    GetPhysicalDeviceProperties(physical, &out->properties);
    static_cast<VkPhysicalDeviceRayTracingPipelinePropertiesKHR*>(out->pNext)->shaderGroupHandleSize = 32;
}

void VKAPI_PTR GetPhysicalDeviceMemoryProperties(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties* out)
{
    *out = {};
    out->memoryHeapCount = out->memoryTypeCount = 1;
    out->memoryHeaps[0] = {1024 * 1024, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
    out->memoryTypes[0] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0};
}

void VKAPI_PTR GetPhysicalDeviceFeatures(VkPhysicalDevice, VkPhysicalDeviceFeatures* out)
{
    out->geometryShader = out->samplerAnisotropy = out->sampleRateShading = VK_TRUE;
    out->fragmentStoresAndAtomics = out->shaderInt64 = out->shaderFloat64 = VK_TRUE;
}

void VKAPI_PTR GetPhysicalDeviceFeatures2(VkPhysicalDevice physical, VkPhysicalDeviceFeatures2* out)
{
    GetPhysicalDeviceFeatures(physical, &out->features);
    // vk-bootstrap seeds the chain with requested features. Support all of them.
}

void VKAPI_PTR GetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice, uint32_t* count, VkQueueFamilyProperties* out)
{
    if (driver.fail == Fail::MissingCompute) driver.injected = true;
    *count = driver.universalQueue ? 1 : 2;
    if (!out) return;
    out[0] = {VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, 1};
    if (driver.fail == Fail::MissingCompute) out[0].queueFlags = VK_QUEUE_GRAPHICS_BIT;
    if (*count == 2) out[1] = {VK_QUEUE_TRANSFER_BIT, 1};
}

auto VKAPI_PTR GetPhysicalDeviceSurfaceSupportKHR(VkPhysicalDevice, uint32_t family, VkSurfaceKHR surface,
    VkBool32* supported) -> VkResult
{
    CHECK_TRUE(surface == driver.surface);
    *supported = family == 0;
    return VK_SUCCESS;
}

auto VKAPI_PTR GetPhysicalDeviceSurfaceFormatsKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t* count,
    VkSurfaceFormatKHR* out) -> VkResult
{
    *count = 1;
    if (out) *out = {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    return VK_SUCCESS;
}

auto VKAPI_PTR GetPhysicalDeviceSurfacePresentModesKHR(VkPhysicalDevice, VkSurfaceKHR, uint32_t* count,
    VkPresentModeKHR* out) -> VkResult
{
    *count = 1;
    if (out) *out = VK_PRESENT_MODE_FIFO_KHR;
    return VK_SUCCESS;
}

auto VKAPI_PTR GetPhysicalDeviceSurfaceCapabilitiesKHR(VkPhysicalDevice, VkSurfaceKHR, VkSurfaceCapabilitiesKHR* out)
    -> VkResult
{
    out->minImageCount = out->maxImageCount = 1;
    out->currentExtent = {800, 600};
    out->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    out->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    return VK_SUCCESS;
}

auto VKAPI_PTR CreateDevice(VkPhysicalDevice physical, const VkDeviceCreateInfo* info, const VkAllocationCallbacks*,
    VkDevice* out) -> VkResult
{
    CHECK_TRUE(physical == driver.physical && info->queueCreateInfoCount == (driver.universalQueue ? 1u : 2u));
    if (driver.fail == Fail::LogicalDevice)
    {
        driver.injected = true;
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *out = driver.device = Handle<VkDevice>(5);
    return VK_SUCCESS;
}

void VKAPI_PTR DestroyDevice(VkDevice device, const VkAllocationCallbacks*)
{
    if (device != driver.device || MyDevice::GetInstance().GetMemoryAllocator()) driver.invalid = true;
    driver.device = {};
    driver.releases.push_back(Release::Device);
}

void VKAPI_PTR GetDeviceQueue(VkDevice device, uint32_t family, uint32_t index, VkQueue* out)
{
    CHECK_TRUE(device == driver.device && family < 2 && index == 0);
    *out = Handle<VkQueue>(6 + family);
}

auto VKAPI_PTR CreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR* info,
    const VkAllocationCallbacks*, VkSwapchainKHR* out) -> VkResult
{
    CHECK_TRUE(device == driver.device && info->surface == driver.surface);
    *out = Handle<VkSwapchainKHR>(8);
    return VK_SUCCESS;
}

void VKAPI_PTR DestroySwapchainKHR(VkDevice device, VkSwapchainKHR, const VkAllocationCallbacks*)
{
    if (device != driver.device) driver.invalid = true;
    driver.releases.push_back(Release::Swapchain);
}

auto VKAPI_PTR GetSwapchainImagesKHR(VkDevice, VkSwapchainKHR, uint32_t* count, VkImage* out) -> VkResult
{
    *count = 1;
    if (out) *out = Handle<VkImage>(9);
    return VK_SUCCESS;
}

auto VKAPI_PTR CreateSemaphore(VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*,
    VkSemaphore* out) -> VkResult
{
    if (driver.fail == Fail::Semaphore)
    {
        driver.injected = true;
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    *out = Handle<VkSemaphore>(10);
    return VK_SUCCESS;
}

void VKAPI_PTR DestroySemaphore(VkDevice device, VkSemaphore, const VkAllocationCallbacks*)
{
    if (device != driver.device) driver.invalid = true;
    driver.releases.push_back(Release::Semaphore);
}

auto VKAPI_PTR CreateSampler(VkDevice device, const VkSamplerCreateInfo*, const VkAllocationCallbacks*,
    VkSampler* out) -> VkResult
{
    CHECK_TRUE(device == driver.device);
    *out = Handle<VkSampler>(11);
    return VK_SUCCESS;
}

void VKAPI_PTR DestroySampler(VkDevice device, VkSampler sampler, const VkAllocationCallbacks*)
{
    if (device != driver.device || sampler != Handle<VkSampler>(11)) driver.invalid = true;
    driver.releases.push_back(Release::Sampler);
}

auto VKAPI_PTR DeviceWaitIdle(VkDevice) -> VkResult { ++driver.waits; return VK_SUCCESS; }

// VMA validates the presence of these functions, but constructing an empty
// allocator must not allocate any GPU resources.
template<typename Function> struct Unexpected;
template<typename R, typename... Args>
struct Unexpected<R (VKAPI_PTR *)(Args...)>
{
    static auto VKAPI_PTR Call(Args...) -> R { throw std::runtime_error("Unexpected Vulkan allocation or transfer!"); }
};

auto VKAPI_PTR GetDeviceProcAddr(VkDevice, const char* name) -> PFN_vkVoidFunction
{
    const std::string_view requested(name);
#define PROC(fn) if (requested == "vk" #fn) return reinterpret_cast<PFN_vkVoidFunction>(static_cast<PFN_vk##fn>(fn))
    PROC(DestroyDevice);
    PROC(GetDeviceQueue);
    PROC(DeviceWaitIdle);
    PROC(CreateSwapchainKHR);
    PROC(DestroySwapchainKHR);
    PROC(GetSwapchainImagesKHR);
    PROC(CreateSemaphore);
    PROC(DestroySemaphore);
    PROC(CreateSampler);
    PROC(DestroySampler);
#define UNUSED_PROC(fn) if (requested == "vk" #fn) return reinterpret_cast<PFN_vkVoidFunction>(Unexpected<PFN_vk##fn>::Call)
    UNUSED_PROC(AllocateMemory);
    UNUSED_PROC(FreeMemory);
    UNUSED_PROC(MapMemory);
    UNUSED_PROC(UnmapMemory);
    UNUSED_PROC(FlushMappedMemoryRanges);
    UNUSED_PROC(InvalidateMappedMemoryRanges);
    UNUSED_PROC(BindBufferMemory);
    UNUSED_PROC(BindImageMemory);
    UNUSED_PROC(GetBufferMemoryRequirements);
    UNUSED_PROC(GetImageMemoryRequirements);
    UNUSED_PROC(CreateBuffer);
    UNUSED_PROC(DestroyBuffer);
    UNUSED_PROC(CreateImage);
    UNUSED_PROC(DestroyImage);
    UNUSED_PROC(CmdCopyBuffer);
#undef UNUSED_PROC
    return nullptr;
}

auto VKAPI_PTR GetInstanceProcAddr(VkInstance, const char* name) -> PFN_vkVoidFunction
{
    const std::string_view requested(name);
    PROC(EnumerateInstanceVersion);
    PROC(EnumerateInstanceLayerProperties);
    PROC(EnumerateInstanceExtensionProperties);
    PROC(CreateInstance);
    PROC(DestroyInstance);
    PROC(CreateDebugUtilsMessengerEXT);
    PROC(DestroyDebugUtilsMessengerEXT);
    PROC(DestroySurfaceKHR);
    PROC(EnumeratePhysicalDevices);
    PROC(EnumerateDeviceExtensionProperties);
    PROC(GetPhysicalDeviceProperties);
    PROC(GetPhysicalDeviceProperties2);
    PROC(GetPhysicalDeviceMemoryProperties);
    PROC(GetPhysicalDeviceFeatures);
    PROC(GetPhysicalDeviceFeatures2);
    PROC(GetPhysicalDeviceQueueFamilyProperties);
    PROC(GetPhysicalDeviceSurfaceSupportKHR);
    PROC(GetPhysicalDeviceSurfaceFormatsKHR);
    PROC(GetPhysicalDeviceSurfacePresentModesKHR);
    PROC(GetPhysicalDeviceSurfaceCapabilitiesKHR);
    PROC(CreateDevice);
    PROC(GetDeviceProcAddr);
#undef PROC
    return GetDeviceProcAddr({}, name);
}

void CheckEmpty(MyDevice& device)
{
    const auto& families = device.GetQueueFamilyIndices();
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR ray{};
    device.GetPhysicalDeviceRayTracingProperties(ray);
    CHECK_TRUE(!device.GetVkInstance() && !device.GetVkSurface() && !device.GetVkPhysicalDevice() &&
        !device.GetVkDevice() && !device.GetWindow() && !device.GetMemoryAllocator() &&
        !families.graphicsFamily && !families.graphicsAndComputeFamily && !families.presentFamily &&
        !families.transferFamily && !device.GetQueueByQueueFamilyIndex(0) && !device.GetQueueByQueueFamilyIndex(1) &&
        !device.GetCachedPhysicalDeviceProperties().deviceID && !ray.shaderGroupHandleSize,
        "Device exposed handles, queues or properties outside its lifetime!");
    CHECK_TRUE(!driver.device && !driver.instance && !driver.physical && !driver.surface &&
        !driver.invalid && !driver.waits, "Device leaked, waited or destroyed a dependency too early!");
}

void CheckRollback(MyDevice& device, Fail failure, const std::vector<Release>& releases)
{
    driver.fail = failure;
    driver.injected = false;
    driver.releases.clear();
    bool failed = false;
    try { device.Create(); } catch (const std::runtime_error&) { failed = true; }
    CHECK_TRUE(driver.injected && failed && driver.releases == releases,
        "Partial Device initialization failed to reach the injected failure and roll back in order!");
    CheckEmpty(device);
    device.Destroy();
    CHECK_TRUE(driver.releases == releases, "Destroy after rollback released native objects again!");
}
}

extern "C" auto InitializeTestVolk() -> VkResult
{
    volkInitializeCustom(GetInstanceProcAddr);
    return vkb::SystemInfo::get_system_info(GetInstanceProcAddr) ? VK_SUCCESS : VK_ERROR_INITIALIZATION_FAILED;
}

extern "C" auto glfwCreateWindowSurface(VkInstance instance, GLFWwindow* window, const VkAllocationCallbacks*,
    VkSurfaceKHR* out) -> VkResult
{
    if (instance != driver.instance || window != MyDevice::GetInstance().GetWindow())
    {
        driver.invalid = true;
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    *out = Handle<VkSurfaceKHR>(3);
    if (driver.fail == Fail::Surface)
    {
        driver.injected = true;
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    driver.surface = *out;
    return VK_SUCCESS;
}

void RunCoreOwnerTests()
{
    using enum Release;
    auto& device = MyDevice::GetInstance();
    CheckEmpty(device);
    CheckRollback(device, Fail::Surface, {Messenger, Instance});
    CheckRollback(device, Fail::MissingCompute, {Surface, Messenger, Instance});
    CheckRollback(device, Fail::LogicalDevice, {Surface, Messenger, Instance});
    CheckRollback(device, Fail::Semaphore, {Swapchain, Device, Surface, Messenger, Instance});

    driver.fail = Fail::Never;
    VkDevice previous{};
    for (int attempt = 0; attempt != 2; ++attempt)
    {
        driver.universalQueue = attempt == 1;
        driver.releases.clear();
        device.Create();
        const auto instance = device.GetVkInstance();
        const auto surface = device.GetVkSurface();
        const auto physical = device.GetVkPhysicalDevice();
        const auto logical = device.GetVkDevice();
        const auto families = device.GetQueueFamilyIndices();
        device.Create();
        CHECK_TRUE(instance && instance == driver.instance && surface && surface == driver.surface &&
            physical && physical == driver.physical && logical && logical == driver.device && logical != previous &&
            device.GetVkDevice() == logical && driver.releases.empty(), "Create must expose the current native handles!");
        const uint32_t transfer = driver.universalQueue ? 0u : 1u;
        CHECK_TRUE(families.isComplete() && families.graphicsFamily == 0 && families.graphicsAndComputeFamily == 0 &&
            families.presentFamily == 0 && families.transferFamily == transfer &&
            device.GetQueueOfType(QueueFamilyType::GRAPHICS) == Handle<VkQueue>(6) &&
            device.GetQueueOfType(QueueFamilyType::COMPUTE) == Handle<VkQueue>(6) &&
            device.GetQueueOfType(QueueFamilyType::TRANSFER) == Handle<VkQueue>(6 + transfer) &&
            device.GetQueueByQueueFamilyIndex(transfer) == Handle<VkQueue>(6 + transfer),
            "Transfer must use its dedicated family when available and fall back to a graphics/compute queue!");
        VkPhysicalDeviceRayTracingPipelinePropertiesKHR ray{};
        device.GetPhysicalDeviceRayTracingProperties(ray);
        CHECK_TRUE(device.GetCachedPhysicalDeviceProperties().deviceID == driver.generation &&
            ray.shaderGroupHandleSize == 32 && device.GetMemoryAllocator());
        ::Sampler sampler;
        device.GetOrCreateSampler(sampler, SamplerCreateInfo{});
        device.Destroy();
        device.Destroy();
        CheckEmpty(device);
        const std::vector<Release> expected{Semaphore, Swapchain, Sampler, Device, Surface, Messenger, Instance};
        CHECK_TRUE(driver.releases == expected, "Swapchain and cache must release before native Device teardown!");
        // Compare saved values only. They neither retain the generation nor authorize further native use.
        CHECK_TRUE(instance == Handle<VkInstance>(1) && surface == Handle<VkSurfaceKHR>(3) &&
            physical == Handle<VkPhysicalDevice>(4) && logical == Handle<VkDevice>(5) &&
            families.isComplete() && sampler.GetVkSampler() == Handle<VkSampler>(11));
        previous = logical;
    }
}
