#pragma once
#include "my_vulkan/device.h"

// For fixtures that inject non-owning handles without running MyDevice::Create.
// Read through the facade. Restore borrowed inputs before native teardown.
struct DeviceCoreTestProbe
{
    static auto Instance(MyDevice& owner) -> VkInstance& { return owner.m_core.instance.instance; }
    static auto Surface(MyDevice& owner) -> VkSurfaceKHR& { return owner.m_core.device.surface; }
    static auto PhysicalDevice(MyDevice& owner) -> VkPhysicalDevice&
    {
        return owner.m_core.device.physical_device.physical_device;
    }
    static auto Device(MyDevice& owner = MyDevice::GetInstance()) -> VkDevice& { return owner.m_core.device.device; }
    static auto Families(MyDevice& owner = MyDevice::GetInstance()) -> MyDevice::QueueFamilyIndices&
    {
        return owner.m_core.familyIndices;
    }
};
