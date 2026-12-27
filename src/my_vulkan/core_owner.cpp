#include "device.h"

#include <algorithm>
#include <iostream>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace
{
auto GetInstanceRequiredExtensions() -> std::vector<const char*>
{
	uint32_t glfwExtensionsCount = 0;
	const char** glfwExtensions = glfwGetRequiredInstanceExtensions(&glfwExtensionsCount);
	std::vector<const char*> requiredExtensions;

	for (uint32_t i = 0; i < glfwExtensionsCount; ++i) {
		requiredExtensions.emplace_back(glfwExtensions[i]);
	}
	requiredExtensions.emplace_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
	requiredExtensions.emplace_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
	requiredExtensions.emplace_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
	return requiredExtensions;
}

auto FindQueueFamilies(VkPhysicalDevice physicalDevice, VkSurfaceKHR surface) -> MyDevice::QueueFamilyIndices
{
	MyDevice::QueueFamilyIndices indices;
	uint32_t queueFamilyCount = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, nullptr);
	std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
	vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, queueFamilies.data());
	for (uint32_t i = 0; i < queueFamilyCount; ++i)
	{
		const auto flags = queueFamilies[i].queueFlags;
		if (flags & VK_QUEUE_GRAPHICS_BIT)
		{
			indices.graphicsFamily = i;
			if (flags & VK_QUEUE_COMPUTE_BIT)
				indices.graphicsAndComputeFamily = i;
		}
		else if (flags & VK_QUEUE_TRANSFER_BIT)
			indices.transferFamily = i;

		VkBool32 supportPresent = VK_FALSE;
		vkGetPhysicalDeviceSurfaceSupportKHR(physicalDevice, i, surface, &supportPresent);
		if (supportPresent)
			indices.presentFamily = i;
		if (indices.isComplete()) break;
	}
	return indices;
}

auto CreateInstance() -> vkb::Instance
{
	vkb::InstanceBuilder instanceBuilder;
	instanceBuilder.enable_extensions(GetInstanceRequiredExtensions());
	instanceBuilder.request_validation_layers(true);
	instanceBuilder.set_app_name("Hello Triangle");
	instanceBuilder.set_app_version(VK_MAKE_VERSION(1, 0, 0));
	instanceBuilder.set_engine_name("No Engine");
	instanceBuilder.set_engine_version(VK_MAKE_VERSION(1, 0, 0));
	instanceBuilder.require_api_version(VK_API_VERSION_1_3);
	instanceBuilder.set_debug_callback(
		[](
			VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
			VkDebugUtilsMessageTypeFlagsEXT messageType,
			const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
			void* pUserData) -> VkBool32
		{
			if (messageSeverity > VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
			{
				std::cout << "message based on severity" << std::endl;
				std::cerr << "validation layer: " << pCallbackData->pMessage << std::endl;
			}
			return VK_FALSE;
		}
	);

	auto instanceBuildResult = instanceBuilder.build();
	if (!instanceBuildResult)
	{
		throw std::runtime_error("Failed to create instance!");
	}

	return instanceBuildResult.value();
}

// Request descriptor indexing and host query reset through Vulkan 1.2.
// The corresponding extension feature structs cannot share its pNext chain.
void AddBaseExtensionsAndFeatures(vkb::PhysicalDeviceSelector& selector)
{
	VkPhysicalDeviceFeatures requiredFeatures{};
	VkPhysicalDeviceSynchronization2FeaturesKHR sync2Feature{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR };

	requiredFeatures.geometryShader = VK_TRUE;
	requiredFeatures.samplerAnisotropy = VK_TRUE;
	requiredFeatures.sampleRateShading = VK_TRUE;
	requiredFeatures.fragmentStoresAndAtomics = VK_TRUE;
	requiredFeatures.shaderInt64 = VK_TRUE;
	requiredFeatures.shaderFloat64 = VK_TRUE;
	sync2Feature.synchronization2 = VK_TRUE;

	selector.add_required_extensions(
		{
			VK_KHR_SWAPCHAIN_EXTENSION_NAME,
			VK_KHR_MAINTENANCE1_EXTENSION_NAME,
			VK_KHR_MAINTENANCE3_EXTENSION_NAME,
			VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME,
			VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME,
		});
	selector.set_required_features(requiredFeatures);
	selector.add_required_extension_features(sync2Feature);
}

void AddRayTracingExtensionsAndFeatures(vkb::PhysicalDeviceSelector& selector)
{
	VkPhysicalDeviceAccelerationStructureFeaturesKHR accelerationStructureFeatures{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR };
	VkPhysicalDeviceRayTracingPipelineFeaturesKHR rayTracingPipelineFeatures{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR };
	VkPhysicalDeviceVulkan12Features vulkan12Features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };

	accelerationStructureFeatures.accelerationStructure = VK_TRUE;
	rayTracingPipelineFeatures.rayTracingPipeline = VK_TRUE;
	vulkan12Features.bufferDeviceAddress = VK_TRUE;
	vulkan12Features.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
	vulkan12Features.runtimeDescriptorArray = VK_TRUE;
	vulkan12Features.descriptorBindingVariableDescriptorCount = VK_TRUE;
	vulkan12Features.hostQueryReset = VK_TRUE;

	selector.add_required_extensions(
		{
			VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
			VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
			VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
		});
	selector.add_required_extension_features(accelerationStructureFeatures);
	selector.add_required_extension_features(rayTracingPipelineFeatures);
	selector.add_required_extension_features(vulkan12Features);
}

void AddMeshShaderExtensionsAndFeatures(vkb::PhysicalDeviceSelector& selector)
{
	VkPhysicalDeviceMeshShaderFeaturesEXT meshShaderFeatures{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT };
	VkPhysicalDeviceVulkan12Features vulkan12Features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };

	meshShaderFeatures.taskShader = VK_TRUE;
	meshShaderFeatures.meshShader = VK_TRUE;
	vulkan12Features.shaderInt8 = VK_TRUE;
	vulkan12Features.storageBuffer8BitAccess = VK_TRUE;
	vulkan12Features.descriptorIndexing = VK_TRUE;

	selector.add_required_extensions(
		{
			VK_EXT_MESH_SHADER_EXTENSION_NAME,
			VK_KHR_SPIRV_1_4_EXTENSION_NAME,
			VK_KHR_SHADER_FLOAT_CONTROLS_EXTENSION_NAME
		});
	selector.add_required_extension_features(meshShaderFeatures);
	selector.add_required_extension_features(vulkan12Features);
}

void AddRayQueryExtensionsAndFeatures(vkb::PhysicalDeviceSelector& selector)
{
	VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeatures{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR };

	rayQueryFeatures.rayQuery = VK_TRUE;

	selector.add_required_extension(VK_KHR_RAY_QUERY_EXTENSION_NAME);
	selector.add_required_extension_features(rayQueryFeatures);
}

void AddBindlessExtensionsAndFeatures(vkb::PhysicalDeviceSelector& selector)
{
	VkPhysicalDeviceVulkan12Features vulkan12Features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };

	vulkan12Features.runtimeDescriptorArray = VK_TRUE;
	vulkan12Features.descriptorBindingPartiallyBound = VK_TRUE;

	selector.add_required_extension_features(vulkan12Features);
}

auto SelectPhysicalDevice(const vkb::Instance& instance, VkSurfaceKHR surface) -> vkb::PhysicalDevice
{
	vkb::PhysicalDeviceSelector selector(instance);
	selector.set_surface(surface);
	AddBaseExtensionsAndFeatures(selector);
	AddMeshShaderExtensionsAndFeatures(selector);
	AddRayTracingExtensionsAndFeatures(selector);
	AddRayQueryExtensionsAndFeatures(selector);
	AddBindlessExtensionsAndFeatures(selector);

	auto selected = selector.select();
	if (!selected)
	{
		std::cout << selected.error().message() << std::endl;
		throw std::runtime_error("Failed to find a suitable GPU!");
	}
	return std::move(selected).value();
}

auto EnableClusterAccelerationStructureIfSupported(vkb::PhysicalDevice& physicalDevice) -> uint32_t
{
	constexpr uint32_t minimumExtensionRevision = 2;
	const char* extensionName = VK_NV_CLUSTER_ACCELERATION_STRUCTURE_EXTENSION_NAME;
	if (!physicalDevice.is_extension_present(extensionName))
		return 0;

	std::vector<VkExtensionProperties> extensions;
	VkResult result;
	do
	{
		uint32_t count = 0;
		if (vkEnumerateDeviceExtensionProperties(physicalDevice.physical_device, nullptr, &count, nullptr) != VK_SUCCESS || count == 0)
			return 0;
		extensions.resize(count);
		result = vkEnumerateDeviceExtensionProperties(physicalDevice.physical_device, nullptr, &count, extensions.data());
		if (result == VK_SUCCESS)
			extensions.resize(count);
	} while (result == VK_INCOMPLETE);

	if (result != VK_SUCCESS)
		return 0;
	const auto extension = std::find_if(extensions.begin(), extensions.end(), [&](const VkExtensionProperties& candidate) -> bool
		{
			return std::string_view(candidate.extensionName) == extensionName;
		});
	if (extension == extensions.end() || extension->specVersion < minimumExtensionRevision)
		return 0;

	VkPhysicalDeviceClusterAccelerationStructureFeaturesNV features{
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CLUSTER_ACCELERATION_STRUCTURE_FEATURES_NV};
	features.clusterAccelerationStructure = VK_TRUE;
	if (!physicalDevice.enable_extension_features_if_present(features) ||
		!physicalDevice.enable_extension_if_present(extensionName))
		return 0;
	return extension->specVersion;
}

auto EnablePartitionedAccelerationStructureIfSupported(vkb::PhysicalDevice& physicalDevice) -> bool
{
	const char* extension = VK_NV_PARTITIONED_ACCELERATION_STRUCTURE_EXTENSION_NAME;
	if (!physicalDevice.is_extension_present(extension)) return false;
	VkPhysicalDevicePartitionedAccelerationStructureFeaturesNV features{
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PARTITIONED_ACCELERATION_STRUCTURE_FEATURES_NV};
	features.partitionedAccelerationStructure = VK_TRUE;
	return physicalDevice.enable_extension_features_if_present(features) &&
		physicalDevice.enable_extension_if_present(extension);
}

auto CreateLogicalDevice(vkb::PhysicalDevice physicalDevice, const MyDevice::QueueFamilyIndices& families) -> vkb::Device
{
	vkb::DeviceBuilder deviceBuilder{ std::move(physicalDevice) };
	std::vector<vkb::CustomQueueDescription> queueDescription;
	const std::unordered_set<uint32_t> uniqueQueueFamilies{
		families.graphicsFamily.value(),
		families.presentFamily.value(),
		families.graphicsAndComputeFamily.value(),
		families.transferFamily.value()
	};
	for (auto family : uniqueQueueFamilies)
	{
		queueDescription.emplace_back(vkb::CustomQueueDescription{ family, {1.0f} });
	}
	deviceBuilder.custom_queue_setup(queueDescription);

	auto built = deviceBuilder.build();
	if (!built)
	{
		std::cout << built.error().message() << std::endl;
		throw std::runtime_error("Failed to create logic device!");
	}
	return std::move(built).value();
}
}

void MyDevice::CoreOwner::InitializeVolk()
{
	VK_CHECK(volkInitialize(), "Failed to initialize volk!");
}

void MyDevice::CoreOwner::Create(GLFWwindow* window)
{
	instance = CreateInstance();
	volkLoadInstance(instance.instance);

	// Save the surface for rollback before selection can fail. On success,
	// vk-bootstrap carries the same surface and selected GPU into its Device.
	VkSurfaceKHR surface = VK_NULL_HANDLE;
	VK_CHECK(glfwCreateWindowSurface(instance.instance, window, nullptr, &surface), "Failed to create window surface!");
	device.surface = surface;
	auto physicalDevice = SelectPhysicalDevice(instance, surface);

	VkPhysicalDeviceProperties2 properties{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
	properties.pNext = &rayTracingProperties;
	vkGetPhysicalDeviceProperties2(physicalDevice.physical_device, &properties);
	physicalDevice.properties = properties.properties;

	const auto clusterRevision = EnableClusterAccelerationStructureIfSupported(physicalDevice);
	const bool enablePartitioned = EnablePartitionedAccelerationStructureIfSupported(physicalDevice);
	familyIndices = FindQueueFamilies(physicalDevice.physical_device, surface);
	CHECK_TRUE(familyIndices.isComplete(), "Failed to find all queue families");

	device = CreateLogicalDevice(std::move(physicalDevice), familyIndices);
	dispatchTable = device.make_table();
	volkLoadDevice(device.device);
	vkGetDeviceQueue(device.device, familyIndices.presentFamily.value(), 0, &presentQueue);
	vkGetDeviceQueue(device.device, familyIndices.graphicsFamily.value(), 0, &graphicsQueue);
	vkGetDeviceQueue(device.device, familyIndices.graphicsAndComputeFamily.value(), 0, &computeQueue);
	vkGetDeviceQueue(device.device, familyIndices.transferFamily.value(), 0, &transferQueue);
	clusterAccelerationStructureEnabled = clusterRevision != 0;
	clusterAccelerationStructureRevision = clusterRevision;
	partitionedAccelerationStructureEnabled = enablePartitioned;
}

void MyDevice::CoreOwner::Destroy() noexcept
{
	vkb::destroy_device(device);
	vkb::destroy_surface(instance, device.surface);
	vkb::destroy_instance(instance);
	*this = {};
}
