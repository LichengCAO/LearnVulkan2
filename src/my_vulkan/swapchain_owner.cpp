#include "device.h"
#include <algorithm>
#include <limits>
#include <utility>

namespace
{
template<class T, class Query, class... Args>
auto Enumerate(Query query, Args... args) -> std::vector<T>
{
	std::vector<T> values;
	VkResult result;
	do
	{
		uint32_t count = 0;
		VK_CHECK(query(args..., &count, nullptr), "Failed to query swapchain item count!");
		CHECK_TRUE(count != 0, "Empty swapchain query!");
		values.resize(count);
		result = query(args..., &count, values.data());
		if (result == VK_SUCCESS)
		{
			CHECK_TRUE(count != 0, "Empty swapchain query!");
			values.resize(count);
		}
	} while (result == VK_INCOMPLETE);
	VK_CHECK(result, "Failed to enumerate swapchain items!");
	return values;
}

auto ChooseExtent(GLFWwindow* window, const VkSurfaceCapabilitiesKHR& capabilities) -> VkExtent2D
{
	if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max())
		return capabilities.currentExtent;

	int width, height;
	glfwGetFramebufferSize(window, &width, &height);
	return {
		std::clamp(static_cast<uint32_t>(width), capabilities.minImageExtent.width, capabilities.maxImageExtent.width),
		std::clamp(static_cast<uint32_t>(height), capabilities.minImageExtent.height, capabilities.maxImageExtent.height)
	};
}

auto CreateGeneration(VkDevice device, const VkSwapchainCreateInfoKHR& info)
	-> IntrusivePtr<VulkanDetail::SwapchainResource>
{
	// Adopt the handle before the first image query, which can itself fail.
	VkSwapchainKHR handle = VK_NULL_HANDLE;
	VK_CHECK(vkCreateSwapchainKHR(device, &info, nullptr, &handle), "Failed to create swapchain!");
	const auto destroy = [device](VkSwapchainKHR swapchain) {
		vkDestroySwapchainKHR(device, swapchain, nullptr);
	};
	try
	{
		return MakeIntrusive<VulkanDetail::SwapchainResource>(handle, destroy);
	}
	catch (...)
	{
		destroy(handle);
		throw;
	}
}
}

void MyDevice::SwapchainOwner::Replace(const MyDevice& device)
{
	needRecreate = true;
	VkSurfaceCapabilitiesKHR capabilities{};
	VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device.vkPhysicalDevice, device.vkSurface, &capabilities),
		"Failed to query surface capabilities!");
	CHECK_TRUE(capabilities.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
		"Swapchain images must support color attachments!");
	CHECK_TRUE(capabilities.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
		"Surface must support opaque composite alpha!");
	const auto formats = Enumerate<VkSurfaceFormatKHR>(
		vkGetPhysicalDeviceSurfaceFormatsKHR, device.vkPhysicalDevice, device.vkSurface);
	const auto preferred = std::find_if(formats.begin(), formats.end(), [](VkSurfaceFormatKHR candidate) -> bool {
		return candidate.format == VK_FORMAT_B8G8R8A8_SRGB && candidate.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
	});
	const auto surfaceFormat = preferred != formats.end() ? *preferred : formats.front();
	const auto modes = Enumerate<VkPresentModeKHR>(
		vkGetPhysicalDeviceSurfacePresentModesKHR, device.vkPhysicalDevice, device.vkSurface);
	const uint32_t families[] = { device.queueFamilyIndices.graphicsFamily.value(), device.queueFamilyIndices.presentFamily.value() };

	VkSwapchainCreateInfoKHR info{ VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR };
	info.surface = device.vkSurface;
	info.minImageCount = capabilities.minImageCount + 1;
	if (capabilities.maxImageCount != 0)
		info.minImageCount = std::min(info.minImageCount, capabilities.maxImageCount);
	info.imageFormat = surfaceFormat.format;
	info.imageColorSpace = surfaceFormat.colorSpace;
	info.imageExtent = ChooseExtent(device.pWindow, capabilities);
	CHECK_TRUE(info.imageExtent.width != 0 && info.imageExtent.height != 0, "Swapchain extent must be nonzero!");
	info.imageArrayLayers = 1;
	info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
	info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
	if (families[0] != families[1])
	{
		info.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
		info.queueFamilyIndexCount = 2;
		info.pQueueFamilyIndices = families;
	}
	info.preTransform = capabilities.currentTransform;
	info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
	info.presentMode = std::find(modes.begin(), modes.end(), VK_PRESENT_MODE_MAILBOX_KHR) != modes.end()
		? VK_PRESENT_MODE_MAILBOX_KHR : VK_PRESENT_MODE_FIFO_KHR;
	info.clipped = VK_TRUE;

	// Vulkan retires oldSwapchain even if creation fails. Keep it alive across the
	// call, but never expose it for acquisition or pass it to a second attempt.
	const auto previous = generation;
	info.oldSwapchain = previous ? previous->GetHandle() : VK_NULL_HANDLE;
	Reset();
	needRecreate = true;
	SwapchainOwner next;
	next.generation = CreateGeneration(device.vkDevice, info);
	next.extent = info.imageExtent;
	next.format = info.imageFormat;
	const auto handles = Enumerate<VkImage>(vkGetSwapchainImagesKHR, device.vkDevice, next.generation->GetHandle());
	next.images.reserve(handles.size());
	for (const VkImage handle : handles)
	{
		auto image = std::unique_ptr<SwapchainImage>(new SwapchainImage(static_cast<uint32_t>(next.images.size())));
		image->_ImportSwapchain(handle, info.imageUsage, next.format, next.extent, next.generation);
		image->_CreateRenderFinishedSemaphore(device.vkDevice);
		next.images.push_back(std::move(image));
	}
	*this = std::move(next);
}

void MyDevice::SwapchainOwner::Reset() noexcept
{
	images.clear();
	generation.reset();
	extent = {};
	format = VK_FORMAT_UNDEFINED;
	needRecreate = false;
}

auto MyDevice::SwapchainOwner::Acquire(VkDevice device, VkSemaphore acquireSemaphore) -> SwapchainImage*
{
	CHECK_TRUE(generation, "No current swapchain!");
	CHECK_TRUE(acquireSemaphore != VK_NULL_HANDLE, "Swapchain acquire semaphore is invalid!");
	uint32_t imageIndex = 0;
	const VkResult result = vkAcquireNextImageKHR(
		device, generation->GetHandle(), UINT64_MAX, acquireSemaphore, VK_NULL_HANDLE, &imageIndex);
	if (result == VK_ERROR_OUT_OF_DATE_KHR)
	{
		needRecreate = true;
		return nullptr;
	}
	if (result == VK_SUBOPTIMAL_KHR)
		needRecreate = true;
	else if (result != VK_SUCCESS)
		throw std::runtime_error("Failed to acquire swap chain image!");

	CHECK_TRUE(imageIndex < images.size(), "Acquired swapchain image index is out of range!");
	SwapchainImage* image = images[imageIndex].get();
	image->_SetAcquireSemaphore(acquireSemaphore);
	return image;
}

void MyDevice::SwapchainOwner::Present(const MyDevice& device, const SwapchainImage& image)
{
	const uint32_t index = image.GetIndex();
	CHECK_TRUE(index < images.size() && images[index].get() == &image, "Presented image is not in the current swapchain!");
	CHECK_TRUE(image.m_acquireSemaphore != VK_NULL_HANDLE && image.m_acquireWaitSubmitted,
		"Swapchain acquire wait must be submitted before present!");
	const VkSemaphore renderFinished = image.GetRenderFinishedSemaphore();
	const VkSwapchainKHR handle = generation->GetHandle();
	VkPresentInfoKHR info{ VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
	info.waitSemaphoreCount = 1;
	info.pWaitSemaphores = &renderFinished;
	info.swapchainCount = 1;
	info.pSwapchains = &handle;
	info.pImageIndices = &index;

	VkResult result;
	{
		auto queueLock = device._AcquireQueueHostLock(device.m_vkPresentQueue);
		result = vkQueuePresentKHR(device.m_vkPresentQueue, &info);
	}
	if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR)
		needRecreate = true;
	else if (result != VK_SUCCESS)
		throw std::runtime_error("Failed to present swapchain!");
	images[index]->_MarkPresented();
}
