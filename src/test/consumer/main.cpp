#include <my_vulkan/resource/buffer.h>
#include <my_vulkan/device.h>

static_assert(__cplusplus >= 202002L);

auto main() -> int
{
	const Buffer buffer;
	const auto& device = MyDevice::GetInstance();
	return buffer.IsValid() || device.GetVkInstance() || device.GetVkSurface() ||
		device.GetVkPhysicalDevice() || device.GetVkDevice() || device.GetQueueFamilyIndices().isComplete() ? 1 : 0;
}
