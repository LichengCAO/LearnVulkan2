#include "my_vulkan/device.h"
#include "device_core_test_probe.h"

#include <algorithm>
#include <utility>

// Isolate the native Device setup from other suites. Use the real size callback
// and window loop on GLFW's headless platform, without starting Vulkan.
struct SwapchainTestProbe
{
    std::unique_ptr<MyDevice> previous = std::move(MyDevice::s_uptrInstance);
    MyDevice& device = MyDevice::GetInstance();

    void Initialize()
    {
        glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_NULL);
        device.m_window.Create();
        CHECK_TRUE(device.GetWindow(), "Headless window creation failed!");
        DeviceCoreTestProbe::Device(device) = reinterpret_cast<VkDevice>(1);
        DeviceCoreTestProbe::PhysicalDevice(device) = reinterpret_cast<VkPhysicalDevice>(2);
        DeviceCoreTestProbe::Surface(device) = reinterpret_cast<VkSurfaceKHR>(3);
        device.m_core.presentQueue = reinterpret_cast<VkQueue>(4);
        DeviceCoreTestProbe::Families(device).graphicsFamily = 1;
        DeviceCoreTestProbe::Families(device).presentFamily = 2;
        device._CreateSwapchain();
    }

    // Stand in for DeviceContext submitting the graphics wait.
    static void CommitWait(SwapchainImage& image) { image._CommitAcquireWait(); }

    void Destroy()
    {
        // The swapchain owns its release dependencies. The injected core handles
        // have no vk-bootstrap destroy functions and are not owned by this test.
        DeviceCoreTestProbe::Device(device) = VK_NULL_HANDLE;
        DeviceCoreTestProbe::Surface(device) = VK_NULL_HANDLE;
        device.Destroy();
    }

    ~SwapchainTestProbe()
    {
        if (device.GetWindow()) Destroy();
        glfwInitHint(GLFW_PLATFORM, GLFW_ANY_PLATFORM);
        MyDevice::s_uptrInstance = std::move(previous);
    }
};

namespace
{
template<typename T>
auto Handle(uintptr_t value) -> T { return reinterpret_cast<T>(value); }

enum class Failure { NoFailure, Surface, ZeroExtent, NoOpaqueAlpha, Create, Images, SecondSemaphore };
struct NativeState
{
    Failure fail = Failure::NoFailure;
    VkResult acquire = VK_SUCCESS;
    VkResult present = VK_SUCCESS;
    VkSwapchainKHR current = VK_NULL_HANDLE;
    VkSwapchainKHR replaced = VK_NULL_HANDLE;
    VkImage images[2]{};
    std::set<VkSwapchainKHR> live;
    std::unordered_map<VkSemaphore, VkSwapchainKHR> semaphores;
    std::unordered_map<VkImageView, VkSwapchainKHR> views;
    uint32_t creates = 0, destroys = 0, semaphoreCreates = 0, semaphoreDestroys = 0;
    uint32_t waits = 0, acquires = 0, createAttempts = 0, surfaceQueries = 0;
    bool invalidRelease = false;
};
NativeState* state = nullptr;

auto VKAPI_PTR Capabilities(VkPhysicalDevice, VkSurfaceKHR, VkSurfaceCapabilitiesKHR* caps) -> VkResult
{
    ++state->surfaceQueries;
    if (state->fail == Failure::Surface) return VK_ERROR_SURFACE_LOST_KHR;
    *caps = {};
    // Request min + 1 initially, then clamp to a fixed two-image surface.
    caps->minImageCount = state->creates == 0 ? 1 : 2;
    caps->maxImageCount = state->creates == 0 ? 0 : 2;
    caps->currentExtent = {UINT32_MAX, UINT32_MAX};
    caps->minImageExtent = {1, 1};
    caps->maxImageExtent = {4096, 4096};
    caps->maxImageArrayLayers = 1;
    caps->currentTransform = VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR;
    caps->supportedTransforms = caps->currentTransform;
    caps->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    caps->supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (state->fail == Failure::ZeroExtent) caps->currentExtent = {};
    if (state->fail == Failure::NoOpaqueAlpha) caps->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    return VK_SUCCESS;
}

auto VKAPI_PTR Formats(VkPhysicalDevice, VkSurfaceKHR, uint32_t* count, VkSurfaceFormatKHR* formats) -> VkResult
{
    *count = 2;
    if (formats)
    {
        formats[0] = {VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
        formats[1] = {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    }
    return VK_SUCCESS;
}

auto VKAPI_PTR Modes(VkPhysicalDevice, VkSurfaceKHR, uint32_t* count, VkPresentModeKHR* modes) -> VkResult
{
    *count = state->creates == 0 ? 1 : 2;
    if (modes)
    {
        modes[0] = VK_PRESENT_MODE_FIFO_KHR;
        if (*count == 2) modes[1] = VK_PRESENT_MODE_MAILBOX_KHR;
    }
    return VK_SUCCESS;
}

auto VKAPI_PTR Create(VkDevice device, const VkSwapchainCreateInfoKHR* info,
    const VkAllocationCallbacks*, VkSwapchainKHR* result) -> VkResult
{
    ++state->createAttempts;
    CHECK_TRUE(device == Handle<VkDevice>(1) && info->surface == Handle<VkSurfaceKHR>(3) &&
        info->minImageCount == 2 && info->imageUsage == VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT &&
        info->imageFormat == VK_FORMAT_B8G8R8A8_SRGB && info->imageColorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR &&
        info->presentMode == (state->creates == 0 ? VK_PRESENT_MODE_FIFO_KHR : VK_PRESENT_MODE_MAILBOX_KHR) &&
        info->clipped == VK_TRUE && info->compositeAlpha == VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR &&
        info->preTransform == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR, "Unexpected surface creation policy!");
    const auto& families = MyDevice::GetInstance().GetQueueFamilyIndices();
    if (families.graphicsFamily == families.presentFamily)
    {
        CHECK_TRUE(info->imageSharingMode == VK_SHARING_MODE_EXCLUSIVE, "One queue family needs exclusive sharing!");
    }
    else
    {
        CHECK_TRUE(info->imageSharingMode == VK_SHARING_MODE_CONCURRENT && info->queueFamilyIndexCount == 2 &&
            info->pQueueFamilyIndices && std::min(info->pQueueFamilyIndices[0], info->pQueueFamilyIndices[1]) == 1 &&
            std::max(info->pQueueFamilyIndices[0], info->pQueueFamilyIndices[1]) == 2,
            "Concurrent sharing must include both graphics and present families!");
    }
    state->replaced = info->oldSwapchain;
    CHECK_TRUE(state->replaced == state->current &&
        (!state->replaced || state->live.contains(state->replaced)), "Replacement requires the live current handle!");
    state->current = VK_NULL_HANDLE; // Vulkan retires oldSwapchain even if creation fails.
    if (state->fail == Failure::Create)
    {
        *result = Handle<VkSwapchainKHR>(9999);
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    *result = state->current = Handle<VkSwapchainKHR>(++state->creates);
    state->live.insert(*result);
    state->images[0] = Handle<VkImage>(100 * state->creates);
    state->images[1] = Handle<VkImage>(100 * state->creates + 1);
    return VK_SUCCESS;
}

void VKAPI_PTR Destroy(VkDevice device, VkSwapchainKHR swapchain, const VkAllocationCallbacks*)
{
    const auto belongs = [swapchain](const auto& entry) { return entry.second == swapchain; };
    if (device != Handle<VkDevice>(1) || !state->live.erase(swapchain) ||
        std::ranges::any_of(state->semaphores, belongs) || std::ranges::any_of(state->views, belongs))
        state->invalidRelease = true;
    if (state->current == swapchain) state->current = VK_NULL_HANDLE;
    ++state->destroys;
}

auto VKAPI_PTR Images(VkDevice, VkSwapchainKHR swapchain, uint32_t* count, VkImage* images) -> VkResult
{
    CHECK_TRUE(swapchain == state->current && state->live.contains(swapchain));
    if (images)
    {
        if (state->fail == Failure::Images) return VK_ERROR_OUT_OF_HOST_MEMORY;
        CHECK_TRUE(*count >= 2);
        std::ranges::copy(state->images, images);
    }
    *count = 2;
    return VK_SUCCESS;
}

auto VKAPI_PTR CreateSemaphoreStub(VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*,
    VkSemaphore* result) -> VkResult
{
    if (state->fail == Failure::SecondSemaphore && std::ranges::any_of(state->semaphores,
        [](const auto& entry) { return entry.second == state->current; }))
    {
        *result = Handle<VkSemaphore>(9999); // Failed native calls have unspecified output.
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    *result = Handle<VkSemaphore>(++state->semaphoreCreates);
    state->semaphores.emplace(*result, state->current);
    return VK_SUCCESS;
}

void VKAPI_PTR DestroySemaphoreStub(VkDevice device, VkSemaphore semaphore, const VkAllocationCallbacks*)
{
    if (device != Handle<VkDevice>(1) || !state->semaphores.erase(semaphore)) state->invalidRelease = true;
    ++state->semaphoreDestroys;
}

auto VKAPI_PTR CreateView(VkDevice, const VkImageViewCreateInfo* info, const VkAllocationCallbacks*,
    VkImageView* result) -> VkResult
{
    CHECK_TRUE(info->image == state->images[1]);
    *result = Handle<VkImageView>(state->creates);
    state->views.emplace(*result, state->current);
    return VK_SUCCESS;
}

void VKAPI_PTR DestroyView(VkDevice device, VkImageView view, const VkAllocationCallbacks*)
{
    if (device != Handle<VkDevice>(1) || !state->views.erase(view)) state->invalidRelease = true;
}

void VKAPI_PTR DestroyImage(VkDevice, VkImage, const VkAllocationCallbacks*) { state->invalidRelease = true; }
auto VKAPI_PTR Idle(VkDevice) -> VkResult { ++state->waits; return VK_SUCCESS; }

auto VKAPI_PTR Acquire(VkDevice, VkSwapchainKHR swapchain, uint64_t timeout, VkSemaphore semaphore,
    VkFence fence, uint32_t* index) -> VkResult
{
    ++state->acquires;
    CHECK_TRUE(state->live.contains(swapchain) && swapchain == state->current &&
        timeout == UINT64_MAX && semaphore == Handle<VkSemaphore>(500) && !fence);
    *index = 1;
    return state->acquire;
}

auto VKAPI_PTR Present(VkQueue queue, const VkPresentInfoKHR* info) -> VkResult
{
    CHECK_TRUE(queue == Handle<VkQueue>(4) && info->swapchainCount == 1 &&
        *info->pSwapchains == state->current && *info->pImageIndices == 1 &&
        info->waitSemaphoreCount == 1 && state->semaphores.at(*info->pWaitSemaphores) == state->current);
    return state->present;
}

template<typename T>
struct ScopedValue
{
    T& target;
    T saved;
    ScopedValue(T& slot, T value) : target(slot), saved(std::exchange(slot, value)) {}
    ~ScopedValue() { target = saved; }
};

void ExpectFailure(auto action)
{
    try { action(); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("Expected a swapchain failure!");
}

auto AcquireAndPresent(MyDevice& device) -> ImageView
{
    const auto semaphore = Handle<VkSemaphore>(500);
    auto* image = device.GetNextAvailableSwapchainImage(semaphore);
    CHECK_TRUE(image && image->GetIndex() == 1 && image->GetVkImage() == state->images[1] &&
        image->GetAcquireSemaphore() == semaphore && image->GetImageInformation().isSwapchainImage &&
        image->GetImageSize().width == device.GetSwapchainExtent().width);
    auto view = image->View();
    ExpectFailure([&] { device.PresentSwapchainImage(*image); });
    SwapchainTestProbe::CommitWait(*image);
    device.PresentSwapchainImage(*image);
    return view;
}
}

void RunSwapchainTests()
{
    NativeState native;
    const ScopedValue active(state, &native);
    const ScopedValue capabilities(vkGetPhysicalDeviceSurfaceCapabilitiesKHR, Capabilities);
    const ScopedValue formats(vkGetPhysicalDeviceSurfaceFormatsKHR, Formats);
    const ScopedValue modes(vkGetPhysicalDeviceSurfacePresentModesKHR, Modes);
    const ScopedValue create(vkCreateSwapchainKHR, Create);
    const ScopedValue destroy(vkDestroySwapchainKHR, Destroy);
    const ScopedValue images(vkGetSwapchainImagesKHR, Images);
    const ScopedValue createSemaphore(vkCreateSemaphore, CreateSemaphoreStub);
    const ScopedValue destroySemaphore(vkDestroySemaphore, DestroySemaphoreStub);
    const ScopedValue createView(vkCreateImageView, CreateView);
    const ScopedValue destroyView(vkDestroyImageView, DestroyView);
    const ScopedValue destroyImage(vkDestroyImage, DestroyImage);
    const ScopedValue idle(vkDeviceWaitIdle, Idle);
    const ScopedValue acquire(vkAcquireNextImageKHR, Acquire);
    const ScopedValue present(vkQueuePresentKHR, Present);

    SwapchainTestProbe probe;
    probe.Initialize();
    auto& device = probe.device;
    CHECK_TRUE(native.creates == 1 && !native.replaced && native.semaphoreCreates == 2 &&
        !device.NeedRecreateSwapchain() && device.GetSwapchainFormat() == VK_FORMAT_B8G8R8A8_SRGB &&
        device.GetSwapchainExtent().width > 0 && native.waits == 0, "Invalid initial swapchain!");

    auto retained = AcquireAndPresent(device);
    const auto first = native.current;
    const auto firstImage = retained.GetVkImage();
    const auto firstView = retained.GetVkImageView();
    const auto previousExtent = device.GetSwapchainExtent();
    const int width = previousExtent.width == 640 ? 800 : 640;
    glfwSetWindowSize(device.GetWindow(), width, 480);
    CHECK_TRUE(device.NeedRecreateSwapchain() && native.waits == 0 && native.surfaceQueries == 1 &&
        native.createAttempts == 1 && native.current == first && native.semaphoreDestroys == 0 &&
        device.GetSwapchainExtent().width == previousExtent.width && device.GetSwapchainExtent().height == previousExtent.height,
        "Resize must only signal recreation and leave the current swapchain untouched!");
    device.RecreateSwapchain();
    CHECK_TRUE(native.replaced == first && native.creates == 2 && native.destroys == 0 &&
        native.waits == 1 && native.semaphoreDestroys == 2 && native.semaphores.size() == 2 &&
        !device.NeedRecreateSwapchain() && device.GetSwapchainExtent().width == static_cast<uint32_t>(width) &&
        device.GetSwapchainExtent().height == 480, "Recreation must retire only the old wrappers!");
    native.acquire = VK_SUBOPTIMAL_KHR;
    auto second = AcquireAndPresent(device);
    CHECK_TRUE(device.NeedRecreateSwapchain() && second.GetVkImage() != firstImage &&
        retained.GetVkImage() == firstImage && retained.GetVkImageView() == firstView &&
        native.views.at(firstView) == first && native.live.contains(first));
    retained.Reset();
    CHECK_TRUE(native.destroys == 1 && !native.live.contains(first) &&
        native.live.contains(native.current) && !native.invalidRelease, "Released the wrong generation!");
    second.Reset();

    native.acquire = VK_ERROR_OUT_OF_DATE_KHR;
    CHECK_TRUE(!device.GetNextAvailableSwapchainImage(Handle<VkSemaphore>(500)));
    native.acquire = VK_SUCCESS;
    const auto current = native.current;
    for (auto failure : {Failure::Surface, Failure::ZeroExtent, Failure::NoOpaqueAlpha})
    {
        native.fail = failure;
        ExpectFailure([&] { device.RecreateSwapchain(); });
        CHECK_TRUE(native.createAttempts == 2 && native.current == current && native.live.contains(current) &&
            native.destroys == 1 && device.GetSwapchainExtent().width == static_cast<uint32_t>(width) &&
            device.NeedRecreateSwapchain(), "Surface validation must preserve the generation without attempting replacement!");
    }

    for (auto failure : {Failure::Create, Failure::Images, Failure::SecondSemaphore})
    {
        const auto old = native.current;
        const auto creates = native.creates;
        const auto semaphores = native.semaphoreCreates;
        native.fail = failure;
        ExpectFailure([&] { device.RecreateSwapchain(); });
        CHECK_TRUE(native.replaced == old && native.creates == creates + (failure != Failure::Create) &&
            native.semaphoreCreates == semaphores + (failure == Failure::SecondSemaphore) &&
            native.destroys == native.creates && native.semaphoreDestroys == native.semaphoreCreates &&
            native.live.empty() && native.views.empty() && !native.invalidRelease &&
            device.NeedRecreateSwapchain() && !device.GetSwapchainExtent().width &&
            device.GetSwapchainFormat() == VK_FORMAT_UNDEFINED, "A failed replacement leaked or published state!");
        const auto acquires = native.acquires;
        ExpectFailure([&] { device.GetNextAvailableSwapchainImage(Handle<VkSemaphore>(500)); });
        CHECK_TRUE(native.acquires == acquires, "Acquire must never use a retired or absent swapchain!");
        native.fail = Failure::NoFailure;
        DeviceCoreTestProbe::Families(device).presentFamily = device.GetQueueFamilyIndices().graphicsFamily;
        device.RecreateSwapchain();
        CHECK_TRUE(!native.replaced && !device.NeedRecreateSwapchain(), "Retry reused a retired handle!");
        native.present = VK_ERROR_OUT_OF_DATE_KHR;
        AcquireAndPresent(device);
        CHECK_TRUE(device.NeedRecreateSwapchain(), "Out-of-date presentation must request recreation!");
    }

    const auto waits = native.waits;
    probe.Destroy();
    CHECK_TRUE(!device.GetWindow() && !device.NeedRecreateSwapchain(), "Teardown left stale window or resize state!");
    CHECK_TRUE(native.waits == waits && native.live.empty() && native.views.empty() && native.semaphores.empty() &&
        native.creates == native.destroys && native.semaphoreCreates == native.semaphoreDestroys &&
        !native.invalidRelease, "Destroy must release views and semaphores before each swapchain without waiting!");
}
