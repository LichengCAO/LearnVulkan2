#include "my_vulkan/resource/private/buffer_storage.h"
#include "my_vulkan/resource/private/dynamic_descriptor_pool.h"
#include "my_vulkan/render_context/private/frame_slot.h"
#include "my_vulkan/resource/sampler.h"
#include "my_vulkan/command/command_buffer.h"
#include "my_vulkan/device.h"
#include "device_core_test_probe.h"
#include "my_vulkan/pipeline/framebuffer_desc.h"
#include "my_vulkan/pipeline/pipeline_layout.h"
#include "my_vulkan/pipeline/private/shader_program_reflection.h"
#include "my_vulkan/render_context/device_context.h"
#include "my_vulkan/resource/acceleration_structure.h"
#include "my_vulkan/resource/buffer.h"
#include "my_vulkan/pipeline/private/shader_reflect.h"
#if MY_VULKAN_ENABLE_RENDER_GRAPH
#include "utility/render_graph/render_graph_instance.h"
#endif
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <shaderc/shaderc.hpp>
#include <thread>

auto MakeShaderBindingTestView(uintptr_t handle, VkFormat format, VkImageUsageFlags usage) -> ImageView;

namespace
{
	void Require(bool condition, const char* message)
	{
		if (!condition)
			throw std::runtime_error(message);
	}
	template <class F> void Throws(F function, std::string_view expected)
	{
		try
		{
			function();
		}
		catch (const std::exception& error)
		{
			Require(std::string_view(error.what()).find(expected) != std::string_view::npos, error.what());
			return;
		}
		throw std::runtime_error("Expected validation error: " + std::string(expected));
	}
	auto ReflectEntry(const std::string& file, VkShaderStageFlagBits stage) -> ShaderEntryReflection
	{
		ShaderReflector reflector;
		reflector.Create(file);
		return reflector.ReflectEntry(stage);
	}
	template <class T> auto Handle(uintptr_t value) -> T
	{
		return reinterpret_cast<T>(value);
	}
	struct MockState
	{
		uintptr_t next = 100;
		uint32_t resets = 0;
		bool failShader = false;
		uint32_t shaderCreates = 0;
		uint32_t shaderDestroys = 0;
		uint32_t failShaderAt = 0;
		uint32_t handleSize = 24;
		bool failRayPipeline = false;
		bool failGroupHandles = false;
		VkImageView aliasedView = VK_NULL_HANDLE;
		VkQueueFlags queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
		std::vector<VkShaderStageFlagBits> rayStages;
		std::vector<std::string> rayEntries;
		std::vector<VkShaderModule> rayModules;
		std::vector<VkRayTracingShaderGroupCreateInfoKHR> rayGroups;
		std::vector<VkShaderStageFlagBits> graphicsStages;
		std::vector<std::string> graphicsEntries;
		std::vector<VkShaderModule> graphicsModules;
		std::string computeEntry;
		bool meshInputState = false;
		VkPipelineCache rayCache = VK_NULL_HANDLE;
		uint32_t rayDepth = 0;
		std::vector<VkPipelineBindPoint> resourcePoints;
		std::vector<VkPipelineLayout> resourceLayouts;
		std::thread::id submitThread = std::this_thread::get_id();
		std::vector<VkVertexInputAttributeDescription> attributes;
		std::vector<VkVertexInputBindingDescription> vertexBindings;
		std::vector<VkAttachmentDescription> attachments;
		std::vector<VkAttachmentReference> colors;
		uint32_t blendSlots = 0;
		bool depth = false;
		VkCompareOp compare = VK_COMPARE_OP_NEVER;
		struct Write
		{
			VkDescriptorSet set;
			uint32_t binding;
			uint32_t element;
			VkDeviceSize offset;
		};
		std::vector<Write> writes;
		std::vector<std::string> events;
		std::vector<VkDescriptorSet> boundSets;
	};
	MockState* mock = nullptr;
	template <class T> auto NextHandle() -> T
	{
		return Handle<T>(++mock->next);
	}
	struct ShaderFiles
	{
		std::filesystem::path directory =
		    std::filesystem::temp_directory_path() /
		    ("learn_vulkan_reflect_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
		ShaderFiles()
		{
			std::filesystem::create_directories(directory);
		}
		~ShaderFiles()
		{
			std::error_code error;
			std::filesystem::remove_all(directory, error);
		}
		auto Compile(std::string_view name, shaderc_shader_kind kind, const std::string& source) -> std::string
		{
			shaderc::Compiler compiler;
			shaderc::CompileOptions options;
			options.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2);
			const auto result = compiler.CompileGlslToSpv(source, kind, std::string(name).c_str(), options);
			Require(
			    result.GetCompilationStatus() == shaderc_compilation_status_success, result.GetErrorMessage().c_str());
			const std::vector<uint32_t> words(result.cbegin(), result.cend());
			const auto path = directory / (std::string(name) + ".spv");
			std::ofstream file(path, std::ios::binary);
			file.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size() * 4));
			return path.string();
		}
		auto Assemble(std::string_view name, const std::string& source) -> std::string
		{
			shaderc::Compiler compiler;
			shaderc::CompileOptions options;
			options.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_2);
			options.SetTargetSpirv(shaderc_spirv_version_1_5);
			const auto result = compiler.AssembleToSpv(source, options);
			Require(result.GetCompilationStatus() == shaderc_compilation_status_success, result.GetErrorMessage().c_str());
			// shaderc assembly emits a 1.0 header; these fixtures use 1.5 entry interfaces.
			std::vector<uint32_t> words(result.cbegin(), result.cend());
			words[1] = 0x00010500;
			const auto path = directory / (std::string(name) + ".spv");
			std::ofstream file(path, std::ios::binary);
			file.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size() * 4));
			return path.string();
		}
	};
} // namespace

// Exercise production layouts, allocator cache and serial command preparation.
struct ShaderBindingTestProbe
{
	struct TestBuffer
	{
		Buffer value;
		TestBuffer()
		{
			value.m_storage = std::make_unique<VulkanDetail::BufferStorage>();
			value.m_storage->buffer = NextHandle<VkBuffer>();
			value.m_bufferInformation.size = 1024;
		}
	};
	static void StartDevice()
	{
		auto& device = MyDevice::GetInstance();
		Require(device.GetVkDevice() == VK_NULL_HANDLE, "CPU tests require an uninitialized device");
		DeviceCoreTestProbe::Device(device) = Handle<VkDevice>(1);
		device.m_core.device.physical_device.properties.limits.maxPushConstantsSize = 256;
		auto& ray = device.m_core.rayTracingProperties;
		ray.shaderGroupHandleSize = mock->handleSize;
		ray.shaderGroupHandleAlignment = 32;
		ray.shaderGroupBaseAlignment = 64;
		ray.maxShaderGroupStride = 4096;
		ray.maxRayRecursionDepth = 4;
		device.m_core.graphicsQueue = device.m_core.computeQueue = device.m_core.transferQueue = Handle<VkQueue>(3);
		DeviceCoreTestProbe::Families(device).graphicsFamily = 0;
		DeviceCoreTestProbe::Families(device).graphicsAndComputeFamily = 0;
		DeviceCoreTestProbe::Families(device).transferFamily = 0;
		device._CreateDescriptorSetLayoutAllocator();
		device._CreateRenderTargetCache();
		device._CreateShaderModuleAllocator();
		device._CreatePipelineLayoutAllocator();
		device._CreatePipelineAllocators();
	}
	static void StartGpu(
	    VkInstance instance, VkPhysicalDevice physical, VkDevice deviceHandle,
	    VkQueue graphicsQueue, uint32_t graphicsFamily, VkQueue computeQueue, uint32_t computeFamily, bool rayTracing)
	{
		auto& device = MyDevice::GetInstance();
		DeviceCoreTestProbe::Instance(device) = instance;
		DeviceCoreTestProbe::PhysicalDevice(device) = physical;
		VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
		if (rayTracing)
			properties.pNext = &device.m_core.rayTracingProperties;
		vkGetPhysicalDeviceProperties2(physical, &properties);
		device.m_core.device.physical_device.properties = properties.properties;
		DeviceCoreTestProbe::Device(device) = deviceHandle;
		device.m_core.graphicsQueue = device.m_core.transferQueue = graphicsQueue;
		device.m_core.computeQueue = computeQueue;
		DeviceCoreTestProbe::Families(device).graphicsFamily = DeviceCoreTestProbe::Families(device).transferFamily =
		    graphicsFamily;
		DeviceCoreTestProbe::Families(device).graphicsAndComputeFamily = computeFamily;
		device._CreateDescriptorSetLayoutAllocator();
		device._CreateRenderTargetCache();
		device._CreateShaderModuleAllocator();
		device._CreatePipelineLayoutAllocator();
		device._CreatePipelineAllocators();
		device._CreateMemoryAllocator();
	}
	static void StopGpu()
	{
		auto& device = MyDevice::GetInstance();
		device._DestroyInlineExecution();
		device._DestroyMemoryAllocator();
		StopDevice();
		DeviceCoreTestProbe::Instance(device) = VK_NULL_HANDLE;
		DeviceCoreTestProbe::PhysicalDevice(device) = VK_NULL_HANDLE;
	}
	static void StopDevice()
	{
		auto& device = MyDevice::GetInstance();
		device._DestroyPipelineAllocators();
		device._DestroyPipelineLayoutAllocator();
		device._DestroyRenderTargetCache();
		device._DestroyShaderModuleAllocator();
		device._DestroyDescriptorSetLayoutAllocator();
		DeviceCoreTestProbe::Device(device) = VK_NULL_HANDLE;
		device.m_core.graphicsQueue = device.m_core.computeQueue = device.m_core.transferQueue = VK_NULL_HANDLE;
		DeviceCoreTestProbe::Families(device) = {};
		device.m_core.device.physical_device.properties = {};
		device.m_core.rayTracingProperties = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
	}
	static void CreateModule(ShaderModule& module, std::string_view file)
	{
		MyDevice::GetInstance()._GetOrCreateShaderModule(module, ShaderModuleCreateInfo{}.SetShader(file).Finalize());
	}
	static auto Resolve(const ShaderResources& resources, const PipelineLayout& layout)
	    -> std::vector<DescriptorSetDesc>
	{
		return resources._Resolve(layout);
	}
	static auto Offset(const DescriptorSetDesc& desc, uint32_t binding, uint32_t element = 0) -> VkDeviceSize
	{
		for (const auto& item : desc.m_items)
			if (item.binding == binding && item.arrayElement == element)
				return std::get<0>(item.resource).offset;
		throw std::runtime_error("Missing buffer item");
	}
	static void AddResource(
	    PipelineLayout& layout, const std::string& name, uint32_t binding, VkDescriptorType type)
	{
		layout.m_nameToSetBinding[name] = {0, binding};
		layout.m_descriptorBindings.resize(1);
		layout.m_descriptorBindings[0][binding] = {binding, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
	}
	static void Ambiguous(PipelineLayout& layout, std::string name)
	{
		layout.m_ambiguousNames.insert(std::move(name));
	}
	static void Prepare(CommandBuffer& commands, VulkanDetail::DynamicDescriptorPool& allocator, QueueFamilyType queue)
	{
		commands._PrepareRenderPassCommands();
		commands._PrepareCommands(allocator, queue);
	}
	static void Record(const CommandBuffer& commands)
	{
		for (const auto* command : commands.m_commands)
			command->Record(Handle<VkCommandBuffer>(2));
	}
	static void FrameLifecycle(CommandBuffer commands)
	{
		DeviceContext context(1);
		FrameSlot slot;
		std::vector<CommandBuffer> buffers;
		buffers.push_back(std::move(commands));
		const uint32_t resets = mock->resets;
		const auto ticket = slot.DispatchRecording(QueueFamilyType::COMPUTE, std::move(buffers));
		Throws([&]() { slot.ResetForReuse(context); }, "recording tickets");
		const auto result = slot.TakeRecordingResult(ticket);
		Require(
		    result.vkCommandBuffers.size() == 1, "Bindings and 300 commands must stay in one Vulkan command buffer");
		Require(mock->resets == resets, "Recording must not recycle descriptors");
		slot.AddCompletionCallback([=]() { Require(mock->resets == resets, "Completion must precede pool reset"); });
		slot.ResetForReuse(context);
		Require(mock->resets == resets + 1, "Completed frame must reset its descriptor pool");
	}
};

namespace
{
	class MockVulkan
	{
	private:
		std::vector<std::function<void()>> m_restore;
		template <class T> void _Replace(T& slot, T replacement)
		{
			const T old = slot;
			m_restore.push_back([&slot, old]() { slot = old; });
			slot = replacement;
		}

	public:
		MockState state;
		MockVulkan()
		{
			mock = &state;
#define REPLACE(name, ...) _Replace<PFN_##name>(name, __VA_ARGS__)
#define CREATE_HANDLE(name, Info, Out)                                                                                 \
	REPLACE(                                                                                                           \
	    name,                                                                                                          \
	    +[](VkDevice, const Info*, const VkAllocationCallbacks*, Out* out) -> VkResult                                 \
	    {                                                                                                              \
		    *out = NextHandle<Out>();                                                                                  \
		    return VK_SUCCESS;                                                                                         \
	    })
#define DESTROY_HANDLE(name, Type)                                                                                     \
	REPLACE(                                                                                                           \
	    name, +[](VkDevice, Type, const VkAllocationCallbacks*) {})
			CREATE_HANDLE(vkCreateDescriptorSetLayout, VkDescriptorSetLayoutCreateInfo, VkDescriptorSetLayout);
			DESTROY_HANDLE(vkDestroyDescriptorSetLayout, VkDescriptorSetLayout);
			CREATE_HANDLE(vkCreatePipelineLayout, VkPipelineLayoutCreateInfo, VkPipelineLayout);
			DESTROY_HANDLE(vkDestroyPipelineLayout, VkPipelineLayout);
			REPLACE(
			    vkCreateShaderModule,
			    +[](VkDevice, const VkShaderModuleCreateInfo*, const VkAllocationCallbacks*,
			         VkShaderModule* out) -> VkResult
			    {
				    if (mock->failShader || mock->shaderCreates + 1 == mock->failShaderAt)
					    return VK_ERROR_OUT_OF_HOST_MEMORY;
				    ++mock->shaderCreates;
				    *out = NextHandle<VkShaderModule>();
				    return VK_SUCCESS;
			    });
			REPLACE(vkDestroyShaderModule, +[](VkDevice, VkShaderModule, const VkAllocationCallbacks*)
			{ ++mock->shaderDestroys; });
			REPLACE(
			    vkCreateRenderPass,
			    +[](VkDevice, const VkRenderPassCreateInfo* info, const VkAllocationCallbacks*,
			         VkRenderPass* out) -> VkResult
			    {
				    mock->attachments.assign(info->pAttachments, info->pAttachments + info->attachmentCount);
				    const auto& pass = info->pSubpasses[0];
				    mock->colors.assign(pass.pColorAttachments, pass.pColorAttachments + pass.colorAttachmentCount);
				    *out = NextHandle<VkRenderPass>();
				    return VK_SUCCESS;
			    });
			DESTROY_HANDLE(vkDestroyRenderPass, VkRenderPass);
			REPLACE(
			    vkCreateGraphicsPipelines,
			    +[](VkDevice, VkPipelineCache, uint32_t count, const VkGraphicsPipelineCreateInfo* info,
			         const VkAllocationCallbacks*, VkPipeline* out) -> VkResult
			    {
				    Require(std::this_thread::get_id() == mock->submitThread, "Pipeline preparation must be serial");
				    for (uint32_t i = 0; i < count; ++i)
				    {
					    mock->graphicsStages.clear();
					    mock->graphicsEntries.clear();
					    mock->graphicsModules.clear();
					    for (uint32_t stage = 0; stage < info[i].stageCount; ++stage)
					    {
						    mock->graphicsStages.push_back(info[i].pStages[stage].stage);
						    mock->graphicsEntries.emplace_back(info[i].pStages[stage].pName);
						    mock->graphicsModules.push_back(info[i].pStages[stage].module);
					    }
					    mock->meshInputState = !info[i].pVertexInputState && !info[i].pInputAssemblyState;
					    const VkPipelineVertexInputStateCreateInfo empty{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
					    const auto& vertex = info[i].pVertexInputState ? *info[i].pVertexInputState : empty;
					    mock->attributes.clear();
					    mock->vertexBindings.clear();
					    if (vertex.vertexAttributeDescriptionCount)
						    mock->attributes.assign(vertex.pVertexAttributeDescriptions,
						        vertex.pVertexAttributeDescriptions + vertex.vertexAttributeDescriptionCount);
					    if (vertex.vertexBindingDescriptionCount)
						    mock->vertexBindings.assign(vertex.pVertexBindingDescriptions,
						        vertex.pVertexBindingDescriptions + vertex.vertexBindingDescriptionCount);
					    mock->blendSlots = info[i].pColorBlendState->attachmentCount;
					    for (uint32_t slot = 0; slot < mock->blendSlots; ++slot)
						    Require(!info[i].pColorBlendState->pAttachments[slot].blendEnable,
						        "Default blending must be disabled");
					    mock->depth = info[i].pDepthStencilState && info[i].pDepthStencilState->depthTestEnable &&
					                  info[i].pDepthStencilState->depthWriteEnable;
					    if (mock->depth)
						    mock->compare = info[i].pDepthStencilState->depthCompareOp;
					    Require(info[i].pMultisampleState->rasterizationSamples == VK_SAMPLE_COUNT_1_BIT,
					        "Default samples");
					    out[i] = NextHandle<VkPipeline>();
				    }
				    return VK_SUCCESS;
			    });
			REPLACE(
			    vkCreateComputePipelines,
			    +[](VkDevice, VkPipelineCache, uint32_t count, const VkComputePipelineCreateInfo* info,
			         const VkAllocationCallbacks*, VkPipeline* out) -> VkResult
			    {
				    for (uint32_t i = 0; i < count; ++i)
				    {
					    Require(info[i].stage.stage == VK_SHADER_STAGE_COMPUTE_BIT, "Compute stage role");
					    mock->computeEntry = info[i].stage.pName;
					    out[i] = NextHandle<VkPipeline>();
				    }
				    return VK_SUCCESS;
			    });
			DESTROY_HANDLE(vkDestroyPipeline, VkPipeline);
			REPLACE(vkCreateImageView,
			    +[](VkDevice, const VkImageViewCreateInfo*, const VkAllocationCallbacks*, VkImageView* out) -> VkResult
			    {
				    *out = mock->aliasedView ? mock->aliasedView : NextHandle<VkImageView>();
				    return VK_SUCCESS;
			    });
			DESTROY_HANDLE(vkDestroyImageView, VkImageView);
			DESTROY_HANDLE(vkDestroyImage, VkImage);
			CREATE_HANDLE(vkCreateFramebuffer, VkFramebufferCreateInfo, VkFramebuffer);
			DESTROY_HANDLE(vkDestroyFramebuffer, VkFramebuffer);
			REPLACE(vkGetPhysicalDeviceQueueFamilyProperties,
			    +[](VkPhysicalDevice, uint32_t* count, VkQueueFamilyProperties* properties)
			{
				*count = 1;
				if (properties)
				{
					properties[0] = {};
					properties[0].queueFlags = mock->queueFlags;
				}
			});
			REPLACE(vkCreateRayTracingPipelinesKHR,
			    +[](VkDevice, VkDeferredOperationKHR, VkPipelineCache cache, uint32_t count,
			        const VkRayTracingPipelineCreateInfoKHR* infos, const VkAllocationCallbacks*, VkPipeline* out) -> VkResult
			{
				if (mock->failRayPipeline)
					return VK_ERROR_OUT_OF_DEVICE_MEMORY;
				mock->rayStages.clear();
				mock->rayEntries.clear();
				mock->rayModules.clear();
				mock->rayGroups.clear();
				mock->rayCache = cache;
				for (uint32_t i = 0; i < count; ++i)
				{
					mock->rayGroups.assign(infos[i].pGroups, infos[i].pGroups + infos[i].groupCount);
					mock->rayDepth = infos[i].maxPipelineRayRecursionDepth;
					for (uint32_t s = 0; s < infos[i].stageCount; ++s)
					{
						mock->rayStages.push_back(infos[i].pStages[s].stage);
						mock->rayEntries.emplace_back(infos[i].pStages[s].pName);
						mock->rayModules.push_back(infos[i].pStages[s].module);
					}
					out[i] = NextHandle<VkPipeline>();
				}
				return VK_SUCCESS;
			});
			REPLACE(vkGetRayTracingShaderGroupHandlesKHR,
			    +[](VkDevice, VkPipeline, uint32_t first, uint32_t count, size_t size, void* data) -> VkResult
			{
				if (mock->failGroupHandles)
					return VK_ERROR_OUT_OF_HOST_MEMORY;
				Require(size == count * mock->handleSize, "Shader group handle data size");
				for (uint32_t i = 0; i < count; ++i)
					std::memset(static_cast<uint8_t*>(data) + i * mock->handleSize, first + i, mock->handleSize);
				return VK_SUCCESS;
			});
			REPLACE(
			    vkCmdNextSubpass, +[](VkCommandBuffer, VkSubpassContents) { mock->events.push_back("subpass"); });
			CREATE_HANDLE(vkCreateDescriptorPool, VkDescriptorPoolCreateInfo, VkDescriptorPool);
			DESTROY_HANDLE(vkDestroyDescriptorPool, VkDescriptorPool);
			REPLACE(
			    vkResetDescriptorPool,
			    +[](VkDevice, VkDescriptorPool, VkDescriptorPoolResetFlags) -> VkResult
			    {
				    ++mock->resets;
				    return VK_SUCCESS;
			    });
			REPLACE(
			    vkAllocateDescriptorSets,
			    +[](VkDevice, const VkDescriptorSetAllocateInfo* info, VkDescriptorSet* out) -> VkResult
			    {
				    Require(
				        std::this_thread::get_id() == mock->submitThread, "Descriptor allocation must precede workers");
				    for (uint32_t i = 0; i < info->descriptorSetCount; ++i)
					    out[i] = NextHandle<VkDescriptorSet>();
				    return VK_SUCCESS;
			    });
			REPLACE(
			    vkUpdateDescriptorSets,
			    +[](VkDevice, uint32_t count, const VkWriteDescriptorSet* writes, uint32_t, const VkCopyDescriptorSet*)
			    {
				    Require(std::this_thread::get_id() == mock->submitThread, "Descriptor writes must precede workers");
				    for (uint32_t i = 0; i < count; ++i)
					    mock->writes.push_back({writes[i].dstSet, writes[i].dstBinding, writes[i].dstArrayElement,
					        writes[i].pBufferInfo ? writes[i].pBufferInfo->offset : 0});
			    });
			REPLACE(
			    vkCmdBindPipeline,
			    +[](VkCommandBuffer, VkPipelineBindPoint point, VkPipeline)
			    { mock->events.push_back(point == VK_PIPELINE_BIND_POINT_GRAPHICS ? "graphics" :
			        point == VK_PIPELINE_BIND_POINT_COMPUTE ? "compute" : "raytracing"); });
			REPLACE(
			    vkCmdBindDescriptorSets,
			    +[](VkCommandBuffer, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t, uint32_t count,
			         const VkDescriptorSet* sets, uint32_t, const uint32_t*)
			    {
				    mock->events.push_back("resources");
				    mock->resourcePoints.push_back(point);
				    mock->resourceLayouts.push_back(layout);
				    mock->boundSets.insert(mock->boundSets.end(), sets, sets + count);
			    });
			REPLACE(
			    vkCmdBeginRenderPass, +[](VkCommandBuffer, const VkRenderPassBeginInfo*, VkSubpassContents)
			                          { mock->events.push_back("begin"); });
			REPLACE(
			    vkCmdEndRenderPass, +[](VkCommandBuffer) { mock->events.push_back("end"); });
			CREATE_HANDLE(vkCreateCommandPool, VkCommandPoolCreateInfo, VkCommandPool);
			DESTROY_HANDLE(vkDestroyCommandPool, VkCommandPool);
			REPLACE(
			    vkResetCommandPool,
			    +[](VkDevice, VkCommandPool, VkCommandPoolResetFlags) -> VkResult { return VK_SUCCESS; });
			REPLACE(
			    vkAllocateCommandBuffers,
			    +[](VkDevice, const VkCommandBufferAllocateInfo* info, VkCommandBuffer* out) -> VkResult
			    {
				    for (uint32_t i = 0; i < info->commandBufferCount; ++i)
					    out[i] = NextHandle<VkCommandBuffer>();
				    return VK_SUCCESS;
			    });
			REPLACE(
			    vkFreeCommandBuffers, +[](VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer*) {});
			REPLACE(
			    vkBeginCommandBuffer,
			    +[](VkCommandBuffer, const VkCommandBufferBeginInfo*) -> VkResult { return VK_SUCCESS; });
			REPLACE(
			    vkEndCommandBuffer, +[](VkCommandBuffer) -> VkResult { return VK_SUCCESS; });
			REPLACE(
			    vkDeviceWaitIdle, +[](VkDevice) -> VkResult { return VK_SUCCESS; });
#undef CREATE_HANDLE
#undef DESTROY_HANDLE
#undef REPLACE
			ShaderBindingTestProbe::StartDevice();
		}
		~MockVulkan()
		{
			ShaderBindingTestProbe::StopDevice();
			for (auto it = m_restore.rbegin(); it != m_restore.rend(); ++it)
				(*it)();
			mock = nullptr;
		}
	};

	const std::string vertexSource = R"(#version 450
layout(location=2) in vec2 uv;
layout(location=0) in vec3 position;
layout(set=0,binding=0) uniform Camera { mat4 transform; } camera;
layout(push_constant) uniform Push { layout(offset=16) vec4 bias; } pc;
void main() { gl_Position = camera.transform * vec4(position + vec3(uv,0),1) + pc.bias; }
)";
	const std::string fragmentSource = R"(#version 450
layout(set=0,binding=0) uniform Camera { mat4 transform; } cameraAlias;
layout(location=0) out vec4 albedo;
layout(location=2) out vec4 normal;
void main() { albedo = cameraAlias.transform[0]; normal = vec4(1); }
)";
	const std::string computeSource = R"(#version 450
layout(local_size_x=1) in;
layout(set=2,binding=3) buffer Data { uint value; } data;
void main() { data.value += 1; }
)";

	void TestReflection(
	    ShaderFiles& files, const std::string& vertex, const std::string& fragment, const std::string& compute)
	{
		auto reflect = [](const std::string& file, VkShaderStageFlagBits stage) -> ShaderEntryReflection
		{
			ShaderReflector reflector;
			reflector.Create(file);
			return reflector.ReflectEntry(stage);
		};
		ShaderProgramReflection programReflection;
		programReflection.Create({reflect(vertex, VK_SHADER_STAGE_VERTEX_BIT), reflect(fragment, VK_SHADER_STAGE_FRAGMENT_BIT)});
		const auto& names = programReflection.GetNameToSetBinding();
		const auto& sets = programReflection.GetVkDescriptorBindings();
		Require(names.at("camera") == names.at("cameraAlias"), "Cross-stage names must be aliases");
		Require(sets[0].at(0).stageFlags == (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT), "Stage flags must merge");
		const auto& inputs = programReflection.GetInput(VK_SHADER_STAGE_VERTEX_BIT);
		Require(inputs.size() == 2 && std::any_of(inputs.begin(), inputs.end(), [](const auto& input) -> bool
		    { return input.name == "position" && input.location == 0 && input.format == VK_FORMAT_R32G32B32_SFLOAT; }) &&
		    std::any_of(inputs.begin(), inputs.end(), [](const auto& input) -> bool
		    { return input.name == "uv" && input.location == 2 && input.format == VK_FORMAT_R32G32_SFLOAT; }),
		    "Vertex input records must retain names, locations and formats");
		const auto& outputs = programReflection.GetOutput(VK_SHADER_STAGE_FRAGMENT_BIT);
		Require(outputs.size() == 2 && std::any_of(outputs.begin(), outputs.end(), [](const auto& output) -> bool
		    { return output.name == "albedo" && output.location == 0 && output.format == VK_FORMAT_R32G32B32A32_SFLOAT; }) &&
		    std::any_of(outputs.begin(), outputs.end(), [](const auto& output) -> bool
		    { return output.name == "normal" && output.location == 2 && output.format == VK_FORMAT_R32G32B32A32_SFLOAT; }),
		    "Sparse fragment output records must retain names, locations and formats");
		const auto& constants = programReflection.GetVkPushConstantRanges();
		Require(constants.size() == 1 && constants[0].offset == 16 && constants[0].size == 16, "Push constant offset and extent");
		ShaderReflector reflector;
		Throws([&]() { reflector.Create((files.directory / "missing.spv").string()); }, "Cannot open");
		reflector.Create(vertex);
		const auto& cachedVertex = reflector.ReflectEntry(VK_SHADER_STAGE_VERTEX_BIT);
		const auto* cachedVertexName = cachedVertex.name.c_str();
		Require(&cachedVertex == &reflector.ReflectEntry(VK_SHADER_STAGE_VERTEX_BIT) &&
		    cachedVertexName == reflector.ReflectEntry(VK_SHADER_STAGE_VERTEX_BIT).name.c_str(),
		    "Repeated reflection queries must return the same cached entry and name storage");
		reflector.Create(compute);
		const auto& cachedCompute = reflector.ReflectEntry(VK_SHADER_STAGE_COMPUTE_BIT);
		Require(cachedCompute.stage == VK_SHADER_STAGE_COMPUTE_BIT && cachedCompute.descriptors.size() == 1 &&
		    cachedCompute.inputs.empty() && cachedCompute.outputs.empty(), "Recreation must replace cached entry data");
		Throws([&]() { reflector.ReflectEntry(VK_SHADER_STAGE_VERTEX_BIT); }, "does not match");
		const auto computeEntry = reflect(compute, VK_SHADER_STAGE_COMPUTE_BIT);
		ShaderProgramReflection computeReflection;
		computeReflection.Create({computeEntry});
		Require(computeReflection.GetVkDescriptorBindings().size() == 3 &&
		    computeReflection.GetVkDescriptorBindings()[0].empty() && computeReflection.GetNameToSetBinding().size() == 1,
		    "Sparse sets and repeated Create");
		const auto conflict = files.Compile("conflict", shaderc_fragment_shader, R"(#version 450
layout(set=0,binding=0) uniform sampler2D camera;
layout(location=0) out vec4 color;
void main() { color=texture(camera,vec2(0)); })");
		ShaderProgramReflection conflictReflection;
		Throws([&]() { conflictReflection.Create({reflect(vertex, VK_SHADER_STAGE_VERTEX_BIT), reflect(conflict, VK_SHADER_STAGE_FRAGMENT_BIT)}); }, "Incompatible descriptor");
		const auto ambiguous = files.Compile("ambiguous", shaderc_fragment_shader, R"(#version 450
layout(set=1,binding=1) uniform Camera { mat4 transform; } camera;
layout(location=0) out vec4 color;
void main() { color=camera.transform[0]; })");
		ShaderProgramReflection ambiguousReflection;
		ambiguousReflection.Create({reflect(vertex, VK_SHADER_STAGE_VERTEX_BIT), reflect(ambiguous, VK_SHADER_STAGE_FRAGMENT_BIT)});
		Require(ambiguousReflection.GetAmbiguousNames().contains("camera") && !ambiguousReflection.GetNameToSetBinding().contains("camera"), "Ambiguous names must not resolve");
		const auto invalid = files.directory / "invalid.spv";
		{
			std::ofstream file(invalid, std::ios::binary);
			const uint32_t words[5]{};
			file.write(reinterpret_cast<const char*>(words), sizeof(words));
		}
		Throws([&]() { reflector.Create(invalid.string()); }, "SPIRV-Reflect error");
		Require(&cachedCompute == &reflector.ReflectEntry(VK_SHADER_STAGE_COMPUTE_BIT) &&
		    cachedCompute.descriptors[0].name == "data", "Failed recreation must preserve the existing cache and references");
		const auto runtime = files.Compile("runtime", shaderc_compute_shader, R"(#version 450
#extension GL_EXT_nonuniform_qualifier : require
layout(local_size_x=1) in;
layout(set=0,binding=0,rgba8) uniform image2D images[];
void main() { imageStore(images[nonuniformEXT(gl_GlobalInvocationID.x)],ivec2(0),vec4(1)); })");
		Throws([&]() { ShaderProgramReflection runtimeReflection; runtimeReflection.Create({reflect(runtime, VK_SHADER_STAGE_COMPUTE_BIT)}); }, "Runtime descriptor arrays unsupported");
		reflector.Destroy();
		Throws([&]() { reflector.ReflectEntry(VK_SHADER_STAGE_COMPUTE_BIT); }, "not created");
		reflector.Destroy();
	}

	// The optional duplicate compute entry uses an incompatible descriptor and push range.
	auto MultiCompute(ShaderFiles& files, bool multiple = true) -> std::string
	{
		std::string assembly = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %chosen "increment" %data
OpEntryPoint GLCompute %discarded "main" %other %pc
OpExecutionMode %chosen LocalSize 1 1 1
OpExecutionMode %discarded LocalSize 1 1 1
OpName %data "data"
OpName %other "excluded"
OpName %pc "excludedPush"
OpDecorate %Block Block
OpMemberDecorate %Block 0 Offset 0
OpDecorate %data DescriptorSet 2
OpDecorate %data Binding 3
OpDecorate %other DescriptorSet 2
OpDecorate %other Binding 3
OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 256
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%Block = OpTypeStruct %uint
%ssbo = OpTypePointer StorageBuffer %Block
%ssboUint = OpTypePointer StorageBuffer %uint
%ubo = OpTypePointer Uniform %Block
%uboUint = OpTypePointer Uniform %uint
%Push = OpTypeStruct %uint
%push = OpTypePointer PushConstant %Push
%pushUint = OpTypePointer PushConstant %uint
%data = OpVariable %ssbo StorageBuffer
%other = OpVariable %ubo Uniform
%pc = OpVariable %push PushConstant
%chosen = OpFunction %void None %fn
%a = OpLabel
%ptr = OpAccessChain %ssboUint %data %zero
%value = OpLoad %uint %ptr
%next = OpIAdd %uint %value %one
OpStore %ptr %next
OpReturn
OpFunctionEnd
%discarded = OpFunction %void None %fn
%b = OpLabel
%badPtr = OpAccessChain %uboUint %other %zero
%bad = OpLoad %uint %badPtr
%pushPtr = OpAccessChain %pushUint %pc %zero
%pushValue = OpLoad %uint %pushPtr
OpReturn
OpFunctionEnd
)";
		if (!multiple)
		{
			for (const std::string line : {
			    "OpEntryPoint GLCompute %discarded \"main\" %other %pc\n",
			    "OpExecutionMode %discarded LocalSize 1 1 1\n"})
				assembly.erase(assembly.find(line), line.size());
		}
		return files.Assemble(multiple ? "multi_compute" : "unique_compute", assembly);
	}

	auto MultiGraphics(ShaderFiles& files, bool multiple = true) -> std::string
	{
		std::string assembly = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %vert "shared" %uv %position %camera %pc
OpEntryPoint Vertex %unusedVert "otherVertex" %unusedInput %position %excluded %excludedPush
OpEntryPoint Fragment %frag "shared" %color %camera
OpEntryPoint Fragment %unusedFrag "otherFragment" %unusedOutput %excluded
OpExecutionMode %frag OriginUpperLeft
OpExecutionMode %unusedFrag OriginUpperLeft
OpName %camera "camera"
OpName %excluded "excluded"
OpName %pc "selectedPush"
OpName %excludedPush "excludedPush"
OpName %uv "uv"
OpName %color "selectedColor"
OpDecorate %uv Location 1
OpDecorate %unusedInput Location 4
OpDecorate %position BuiltIn Position
OpDecorate %color Location 2
OpDecorate %unusedOutput Location 0
OpDecorate %Block Block
OpMemberDecorate %Block 0 Offset 0
OpDecorate %camera DescriptorSet 0
OpDecorate %camera Binding 0
OpDecorate %excluded DescriptorSet 0
OpDecorate %excluded Binding 7
OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 16
OpDecorate %BadPush Block
OpMemberDecorate %BadPush 0 Offset 256
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%vec2 = OpTypeVector %float 2
%vec3 = OpTypeVector %float 3
%vec4 = OpTypeVector %float 4
%uint = OpTypeInt 32 0
%zero = OpConstant %uint 0
%fzero = OpConstant %float 0
%vzero = OpConstantComposite %vec4 %fzero %fzero %fzero %fzero
%input2 = OpTypePointer Input %vec2
%input3 = OpTypePointer Input %vec3
%output4 = OpTypePointer Output %vec4
%outputUint = OpTypePointer Output %uint
%Block = OpTypeStruct %float
%ubo = OpTypePointer Uniform %Block
%uboFloat = OpTypePointer Uniform %float
%Push = OpTypeStruct %float
%BadPush = OpTypeStruct %float
%push = OpTypePointer PushConstant %Push
%badPush = OpTypePointer PushConstant %BadPush
%pushFloat = OpTypePointer PushConstant %float
%uv = OpVariable %input2 Input
%unusedInput = OpVariable %input3 Input
%position = OpVariable %output4 Output
%color = OpVariable %output4 Output
%unusedOutput = OpVariable %outputUint Output
%camera = OpVariable %ubo Uniform
%excluded = OpVariable %ubo Uniform
%pc = OpVariable %push PushConstant
%excludedPush = OpVariable %badPush PushConstant
%vert = OpFunction %void None %fn
%v = OpLabel
%uvValue = OpLoad %vec2 %uv
%camPtr = OpAccessChain %uboFloat %camera %zero
%cam = OpLoad %float %camPtr
%pcPtr = OpAccessChain %pushFloat %pc %zero
%pushValue = OpLoad %float %pcPtr
OpStore %position %vzero
OpReturn
OpFunctionEnd
%unusedVert = OpFunction %void None %fn
%uvLabel = OpLabel
%unusedValue = OpLoad %vec3 %unusedInput
%excludedPtr = OpAccessChain %uboFloat %excluded %zero
%excludedValue = OpLoad %float %excludedPtr
%badPushPtr = OpAccessChain %pushFloat %excludedPush %zero
%badPushValue = OpLoad %float %badPushPtr
OpStore %position %vzero
OpReturn
OpFunctionEnd
%frag = OpFunction %void None %fn
%f = OpLabel
%fragCamPtr = OpAccessChain %uboFloat %camera %zero
%fragCam = OpLoad %float %fragCamPtr
OpStore %color %vzero
OpReturn
OpFunctionEnd
%unusedFrag = OpFunction %void None %fn
%uf = OpLabel
%unusedCamPtr = OpAccessChain %uboFloat %excluded %zero
%unusedCam = OpLoad %float %unusedCamPtr
OpStore %unusedOutput %zero
OpReturn
OpFunctionEnd
)";
		if (!multiple)
		{
			for (const std::string line : {
			    "OpEntryPoint Vertex %unusedVert \"otherVertex\" %unusedInput %position %excluded %excludedPush\n",
			    "OpEntryPoint Fragment %unusedFrag \"otherFragment\" %unusedOutput %excluded\n",
			    "OpExecutionMode %unusedFrag OriginUpperLeft\n"})
				assembly.erase(assembly.find(line), line.size());
		}
		return files.Assemble(multiple ? "multi_graphics" : "unique_graphics", assembly);
	}

	void TestEntrySelection(ShaderFiles& files, const std::string& vertex, const std::string& fragment)
	{
		const auto multi = MultiGraphics(files);
		const auto unique = MultiGraphics(files, false);
		const auto createsBeforeRejection = mock->shaderCreates;
		ShaderReflector rejectedReflector;
		Throws([&]() { rejectedReflector.Create(multi); }, "multiple entries for stage");
		ShaderModule module;
		Throws([&]() { ShaderBindingTestProbe::CreateModule(module, multi); }, "multiple entries for stage");
		Require(mock->shaderCreates == createsBeforeRejection, "Duplicate stages must fail before Vulkan module creation");
		ShaderBindingTestProbe::CreateModule(module, unique);
		const auto vertexStage = module.GetShaderStageInfo(VK_SHADER_STAGE_VERTEX_BIT);
		const auto fragmentStage = module.GetShaderStageInfo(VK_SHADER_STAGE_FRAGMENT_BIT);
		const auto& cachedVertex = module.GetEntryReflection(VK_SHADER_STAGE_VERTEX_BIT);
		const auto& cachedFragment = module.GetEntryReflection(VK_SHADER_STAGE_FRAGMENT_BIT);
		Require(vertexStage.pName == cachedVertex.name.c_str() && fragmentStage.pName == cachedFragment.name.c_str() &&
		    &cachedVertex == &module.GetEntryReflection(VK_SHADER_STAGE_VERTEX_BIT) &&
		    &cachedFragment == &module.GetEntryReflection(VK_SHADER_STAGE_FRAGMENT_BIT),
		    "Vulkan stage names must use stable cached reflection strings across stage queries");
		Require(vertexStage.module == fragmentStage.module && vertexStage.stage != fragmentStage.stage,
		    "Different stages may share a module and entry name");
		Require(std::string_view(vertexStage.pName) == "shared" && std::string_view(fragmentStage.pName) == "shared",
		    "Stage lookup must preserve non-main entry names");
		Throws([&]() { module.GetShaderStageInfo(VK_SHADER_STAGE_COMPUTE_BIT); }, "does not match");
		Throws([&]() { module.GetEntryReflection(VK_SHADER_STAGE_COMPUTE_BIT); }, "does not match");
		ShaderModule badModule;
		Throws([&]() { ShaderBindingTestProbe::CreateModule(badModule, (files.directory / "absent.spv").string()); }, "Cannot open");
		Throws([&]() { ShaderBindingTestProbe::CreateModule(badModule, ""); }, "file is unset");
		const auto noEntries = files.Assemble("no_entries", R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
%void = OpTypeVoid
)");
		Throws([&]() { ShaderBindingTestProbe::CreateModule(badModule, noEntries); }, "entry");
		Throws([&]() { badModule.GetEntryReflection(VK_SHADER_STAGE_VERTEX_BIT); }, "not created");
		ShaderBindingTestProbe::CreateModule(badModule, unique);
		Require(badModule.GetShaderStageInfo(VK_SHADER_STAGE_VERTEX_BIT).module == vertexStage.module,
		    "Retry must reuse the cached module");
		PipelineLayout selectedLayout;
		ShaderProgramReflection selectedReflection;
		selectedReflection.Create({module.GetEntryReflection(VK_SHADER_STAGE_VERTEX_BIT),
		    module.GetEntryReflection(VK_SHADER_STAGE_FRAGMENT_BIT)});
		MyDevice::GetInstance().GetOrCreatePipelineLayout(selectedLayout, PipelineLayoutCreateInfo{}.SetReflection(selectedReflection).Finalize());
		const auto& bindings = selectedLayout.GetVkDescriptorBindings();
		Require(bindings.size() == 1 && bindings[0].size() == 1 && bindings[0].at(0).stageFlags ==
		    (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT), "Only selected entry descriptors/stages enter the layout");
		const auto& pushes = selectedLayout.GetVkPushConstantRanges();
		Require(pushes.size() == 1 && pushes[0].offset == 16 && pushes[0].size == 4 &&
		    pushes[0].stageFlags == VK_SHADER_STAGE_VERTEX_BIT, "Unselected push constants must not leak");

		GraphicsShaderProgramCreateInfo info;
		std::string path = unique;
		info.AddVertexShader(path).AddFragmentShader(path)
		    .SetDefaultColorAttachment(2, VK_FORMAT_R8G8B8A8_UNORM);
		path = "changed.spv";
		const auto creates = mock->shaderCreates;
		std::optional<GraphicsShaderProgram> program(std::in_place);
		MyDevice::GetInstance().CreateGraphicsShaderProgram(*program, info.Finalize());
		Require(mock->shaderCreates == creates && mock->graphicsEntries == std::vector<std::string>({"shared", "shared"}) &&
		    mock->graphicsModules[0] == mock->graphicsModules[1], "Graphics must copy strings and share one module per file");
		Require(mock->attributes.size() == 1 && mock->attributes[0].location == 1 &&
		    mock->attributes[0].format == VK_FORMAT_R32G32_SFLOAT && mock->blendSlots == 3 &&
		    program->GetLayout().GetSetBinding("camera") == std::make_pair(0u, 0u),
		    "Defaults must use only the selected inputs/outputs/resources");
		Throws([&]() { program->GetLayout().GetSetBinding("excluded"); }, "Unknown shader resource");
		program.emplace();
		GraphicsShaderProgramCreateInfo automatic;
		automatic.AddFragmentShader(unique).AddVertexShader(unique)
		    .SetDefaultColorAttachment(2, VK_FORMAT_R8G8B8A8_UNORM);
		const auto autoCreates = mock->shaderCreates;
		MyDevice::GetInstance().CreateGraphicsShaderProgram(*program, automatic.Finalize());
		Require(mock->shaderCreates == autoCreates && mock->graphicsStages ==
		    std::vector<VkShaderStageFlagBits>({VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_VERTEX_BIT}) &&
		    mock->graphicsEntries == std::vector<std::string>({"shared", "shared"}),
		    "Automatic selection must first filter stage and preserve addition order");
		program.emplace();
		GraphicsShaderProgramCreateInfo ambiguous;
		ambiguous.AddVertexShader(multi).AddFragmentShader(multi);
		Throws([&]() { MyDevice::GetInstance().CreateGraphicsShaderProgram(*program, ambiguous.Finalize()); }, "multiple entries for stage");
		Require(program->GetLayout().GetVkPipelineLayout() == VK_NULL_HANDLE, "Ambiguity must clean created modules/layout");
		MyDevice::GetInstance().CreateGraphicsShaderProgram(*program, info.Finalize());
		program.emplace();
		GraphicsShaderProgramCreateInfo invalid;
		Throws([&]() { invalid.AddVertexShader(""); }, "file is unset");
		invalid.AddVertexShader(vertex);
		Throws([&]() { invalid.AddVertexShader(vertex); }, "Duplicate");
		invalid.AddFragmentShader(fragment);
		Throws([&]() { invalid.AddFragmentShader(fragment); }, "Duplicate");
		invalid.Reset().AddTaskShader("unused");
		Throws([&]() { invalid.AddTaskShader("unused"); }, "Duplicate");
		Throws([&]() { MyDevice::GetInstance().CreateGraphicsShaderProgram(*program, invalid.Finalize()); }, "requires a mesh");
		invalid.AddMeshShader("unused");
		Throws([&]() { invalid.AddMeshShader("unused"); }, "Duplicate");
		invalid.AddVertexShader(vertex);
		Throws([&]() { MyDevice::GetInstance().CreateGraphicsShaderProgram(*program, invalid.Finalize()); }, "cannot be mixed");
		invalid.Reset().AddGeometryShader("unused");
		Throws([&]() { invalid.AddGeometryShader("unused"); }, "Duplicate");
		Throws([&]() { MyDevice::GetInstance().CreateGraphicsShaderProgram(*program, invalid.Finalize()); }, "requires a vertex or mesh");
		invalid.Reset().AddFragmentShader(fragment);
		Throws([&]() { MyDevice::GetInstance().CreateGraphicsShaderProgram(*program, invalid.Finalize()); }, "requires a vertex or mesh");
		invalid.Reset().AddVertexShader(fragment);
		Throws([&]() { MyDevice::GetInstance().CreateGraphicsShaderProgram(*program, invalid.Finalize()); }, "does not match");
		invalid.Reset().AddVertexShader(vertex).AddTaskShader("unused");
		Throws([&]() { MyDevice::GetInstance().CreateGraphicsShaderProgram(*program, invalid.Finalize()); }, "cannot be mixed");
		invalid.Reset().AddMeshShader("unused").AddGeometryShader("unused");
		Throws([&]() { MyDevice::GetInstance().CreateGraphicsShaderProgram(*program, invalid.Finalize()); }, "cannot be mixed");

		const auto geometry = files.Compile("geometry", shaderc_geometry_shader, R"(#version 450
layout(triangles) in;
layout(triangle_strip, max_vertices=3) out;
void main(){ for(int i=0;i<3;++i){gl_Position=gl_in[i].gl_Position;EmitVertex();}EndPrimitive();})");
		GraphicsShaderProgramCreateInfo traditional;
		traditional.AddVertexShader(vertex).AddGeometryShader(geometry).AddFragmentShader(fragment)
		    .SetDefaultColorAttachment(0, VK_FORMAT_R8G8B8A8_UNORM).SetDefaultColorAttachment(2, VK_FORMAT_R8G8B8A8_UNORM);
		MyDevice::GetInstance().CreateGraphicsShaderProgram(*program, traditional.Finalize());
		Require(mock->graphicsStages == std::vector<VkShaderStageFlagBits>({VK_SHADER_STAGE_VERTEX_BIT,
		    VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_FRAGMENT_BIT}), "Traditional stages must follow addition order");
		program.emplace();
		const auto task = files.Compile("task", shaderc_task_shader, R"(#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x=1) in;
void main(){EmitMeshTasksEXT(1,1,1);})");
		const auto mesh = files.Compile("mesh", shaderc_mesh_shader, R"(#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x=1) in;
layout(triangles,max_vertices=3,max_primitives=1) out;
void main(){SetMeshOutputsEXT(3,1);gl_MeshVerticesEXT[0].gl_Position=vec4(0);
gl_MeshVerticesEXT[1].gl_Position=vec4(0);gl_MeshVerticesEXT[2].gl_Position=vec4(0);
gl_PrimitiveTriangleIndicesEXT[0]=uvec3(0,1,2);})");
		GraphicsShaderProgramCreateInfo meshInfo;
		meshInfo.AddTaskShader(task).AddMeshShader(mesh).AddFragmentShader(fragment)
		    .SetDefaultColorAttachment(0, VK_FORMAT_R8G8B8A8_UNORM).SetDefaultColorAttachment(2, VK_FORMAT_R8G8B8A8_UNORM);
		MyDevice::GetInstance().CreateGraphicsShaderProgram(*program, meshInfo.Finalize());
		Require(mock->graphicsStages == std::vector<VkShaderStageFlagBits>({VK_SHADER_STAGE_TASK_BIT_EXT,
		    VK_SHADER_STAGE_MESH_BIT_EXT, VK_SHADER_STAGE_FRAGMENT_BIT}) && mock->meshInputState && mock->attributes.empty(),
		    "Mesh pipelines must omit vertex input and input assembly");
		program.emplace();
		meshInfo.Reset().AddMeshShader(mesh).SetDefaultDepthAttachment(VK_FORMAT_D32_SFLOAT);
		MyDevice::GetInstance().CreateGraphicsShaderProgram(*program, meshInfo.Finalize());
		Require(mock->graphicsStages == std::vector<VkShaderStageFlagBits>({VK_SHADER_STAGE_MESH_BIT_EXT}), "Task is optional for mesh");

		const auto compute = MultiCompute(files);
		ComputeShaderProgramCreateInfo computeInfo;
		computeInfo.SetShader(compute);
		std::optional<ComputeShaderProgram> computeProgram(std::in_place);
		Throws([&]() { MyDevice::GetInstance().CreateComputeShaderProgram(*computeProgram, computeInfo.Finalize()); }, "multiple entries for stage");
		const auto uniqueCompute = MultiCompute(files, false);
		std::string computePath = uniqueCompute;
		computeInfo.SetShader(computePath);
		computePath.clear();
		MyDevice::GetInstance().CreateComputeShaderProgram(*computeProgram, computeInfo.Finalize());
		Require(mock->computeEntry == "increment" &&
		    computeProgram->GetLayout().GetSetBinding("data") == std::make_pair(2u, 3u) &&
		    computeProgram->GetLayout().GetVkPushConstantRanges().empty(),
		    "Compute must copy paths, use the non-main entry and exclude unused resources");
		Throws([&]() { computeProgram->GetLayout().GetSetBinding("excluded"); }, "Unknown shader resource");
		computeProgram.emplace();
		computeInfo.SetShader(vertex);
		Throws([&]() { MyDevice::GetInstance().CreateComputeShaderProgram(*computeProgram, computeInfo.Finalize()); }, "does not match");
		Throws([&]() { computeInfo.SetShader(""); }, "file is unset");
		computeInfo.Reset();
		Throws([&]() { MyDevice::GetInstance().CreateComputeShaderProgram(*computeProgram, computeInfo.Finalize()); }, "file is unset");
		computeInfo.SetShader(compute);
		Throws([&]() { MyDevice::GetInstance().CreateComputeShaderProgram(*computeProgram, computeInfo.Finalize()); }, "multiple entries for stage");
		computeInfo.SetShader(uniqueCompute);
		MyDevice::GetInstance().CreateComputeShaderProgram(*computeProgram, computeInfo.Finalize());
		std::cout << "Single-entry-per-stage graphics/compute reflection tests passed.\n";
	}

	void TestGraphics(ShaderFiles& files, const std::string& vertex, const std::string& fragment)
	{
		GraphicsShaderProgramCreateInfo info;
		info.AddVertexShader(vertex);
		info.AddFragmentShader(fragment);
		info.SetDefaultColorAttachment(0, VK_FORMAT_R8G8B8A8_UNORM);
		info.SetDefaultColorAttachment(2, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_LAYOUT_GENERAL);
		info.SetDefaultDepthAttachment(VK_FORMAT_D32_SFLOAT);
		GraphicsShaderProgram program;
		MyDevice::GetInstance().CreateGraphicsShaderProgram(program, info.Finalize());
		const auto& pass = program.GetDefaultRenderPassDesc();
		Require(pass.GetAttachmentIndex("albedo") == 0 && pass.GetAttachmentIndex("normal") == 1,
		    "Default attachment names must come from fragment output records");
		Require(mock->vertexBindings.size() == 1 && mock->vertexBindings[0].stride == 20, "Packed vertex stride");
		Require(mock->attributes.size() == 2 && mock->attributes[0].location == 0 && mock->attributes[0].offset == 0 &&
		            mock->attributes[1].location == 2 && mock->attributes[1].offset == 12,
		    "Vertex attributes must sort by location");
		Require(mock->colors.size() == 3 && mock->colors[1].attachment == VK_ATTACHMENT_UNUSED && mock->blendSlots == 3,
		    "MRT slot holes must survive");
		Require(mock->depth && mock->compare == VK_COMPARE_OP_LESS_OR_EQUAL, "Default depth test/write and compare");
		Require(mock->attachments.size() == 3 &&
		            mock->attachments[0].finalLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
		            mock->attachments[1].finalLayout == VK_IMAGE_LAYOUT_GENERAL,
		    "Default attachment layouts");
		const auto& clear = pass.GetClearValues();
		Require(clear[0].color.float32[3] == 0 && clear[2].depthStencil.depth == 1, "Default clear values");
		Throws(
		    [&]()
		    {
			    CommandBuffer commands;
			    commands.BindGraphicsProgram(program);
		    },
		    "inline render pass");
		const auto albedo = MakeShaderBindingTestView(10, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
		const auto normal = MakeShaderBindingTestView(11, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
		const auto depth = MakeShaderBindingTestView(12, VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
		FramebufferDesc framebuffer;
		framebuffer.SetImageView("albedo", albedo);
		framebuffer.SetImageView("normal", normal);
		framebuffer.SetImageView("__depth", depth);
		ShaderBindingTestProbe::TestBuffer testBuffer;
		auto& buffer = testBuffer.value;
		ShaderResources resources;
		auto unrelatedView = MakeShaderBindingTestView(5, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT);
		resources.SetImage("camera", unrelatedView); // Overridden through a valid alias below.
		resources.SetBuffer("cameraAlias", buffer, 32);
		CommandBuffer commands;
		commands.BeginRenderPass(pass, framebuffer, 0, 0, 16, 16);
		commands.BindGraphicsProgram(program);
		commands.BindGraphicsShaderResource(resources);
		Throws(
		    [&]()
		    {
			    ComputeShaderProgram compute;
			    commands.BindComputeProgram(compute);
		    },
		    "no active render pass");
		commands.EndRenderPass();
		Throws([&]() { commands.BindGraphicsShaderResource(resources); }, "before shader resources");
		VulkanDetail::DynamicDescriptorPool allocator;
		allocator.Create();
		const auto first = mock->writes.size();
		ShaderBindingTestProbe::Prepare(commands, allocator, QueueFamilyType::GRAPHICS);
		Require(mock->writes.size() == first + 1 && mock->writes.back().offset == 32, "Aliases must use last setting");
		mock->events.clear();
		ShaderBindingTestProbe::Record(commands);
		Require(mock->events == std::vector<std::string>({"begin", "graphics", "resources", "end"}),
		    "Graphics binding order");
		Throws([&]() { ShaderBindingTestProbe::Prepare(commands, allocator, QueueFamilyType::COMPUTE); }, "this queue");
		GraphicsPipelineStateInfo explicitState;
		explicitState.SetRenderPassSubpass(pass, 0);
		explicitState.AddVertexAttribute(1, 0, 4, 32, VK_FORMAT_R32G32B32_SFLOAT, VK_VERTEX_INPUT_RATE_INSTANCE);
		program.GetVkPipeline(explicitState);
		Require(
		    mock->vertexBindings[0].binding == 1 && mock->vertexBindings[0].inputRate == VK_VERTEX_INPUT_RATE_INSTANCE,
		    "Explicit layout overrides defaults");
		GraphicsShaderProgram explicitOwner;
		GraphicsShaderProgramCreateInfo explicitInfo;
		explicitInfo.AddVertexShader(vertex)
		    .AddFragmentShader(fragment);
		MyDevice::GetInstance().CreateGraphicsShaderProgram(explicitOwner, explicitInfo.Finalize());
		Throws([&]() { explicitOwner.GetDefaultRenderPassDesc(); }, "No default");
		explicitOwner.GetVkPipeline(explicitState);
		info.SetDefaultColorAttachment(2, VK_FORMAT_R32_UINT);
		GraphicsShaderProgram invalid;
		Throws([&]() { MyDevice::GetInstance().CreateGraphicsShaderProgram(invalid, info.Finalize()); }, "numeric types differ");
		Require(
		    invalid.GetLayout().GetVkPipelineLayout() == VK_NULL_HANDLE, "Failed defaults must clean program");
		RenderPassDesc multiPass;
		AttachmentDescription colorAttachment;
		colorAttachment.CustomizeFormat(VK_FORMAT_R8G8B8A8_UNORM, VkClearValue{});
		multiPass.AddAttachment("target", colorAttachment);
		SubpassDescription subpass;
		subpass.AddColorAttachment(0, "target");
		multiPass.AddSubpass("first", subpass);
		multiPass.AddSubpass("second", subpass);
		multiPass.Finalize();
		FramebufferDesc multiFramebuffer;
		multiFramebuffer.SetImageView("target", albedo);
		GraphicsPipelineStateInfo subpassState;
		subpassState.SetRenderPassSubpass(multiPass, 0);
		CommandBuffer multi;
		multi.BeginRenderPass(multiPass, multiFramebuffer, 0, 0, 16, 16);
		Throws([&]() { multi.BindGraphicsProgram(program, explicitState); }, "does not match");
		multi.BindGraphicsProgram(explicitOwner, subpassState);
		multi.BindGraphicsShaderResource(resources);
		multi.NextSubpass();
		Throws([&]() { multi.BindGraphicsShaderResource(resources); }, "before shader resources");
		Throws([&]() { multi.BindGraphicsProgram(explicitOwner, subpassState); }, "does not match");
		subpassState.SetRenderPassSubpass(multiPass, 1);
		multi.BindGraphicsProgram(explicitOwner, subpassState);
		multi.BindGraphicsShaderResource(resources);
		multi.EndRenderPass();
		const auto full =
		    files.Compile("fullscreen", shaderc_vertex_shader, "#version 450\nvoid main(){gl_Position=vec4(0,0,0,1);}");
		const auto color = files.Compile("color", shaderc_fragment_shader,
		    "#version 450\nlayout(location=0) out vec4 color; void main(){color=vec4(1);}");
		GraphicsShaderProgramCreateInfo simple;
		simple.AddVertexShader(full)
		    .AddFragmentShader(color);
		simple.SetDefaultColorAttachment(0, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
		GraphicsShaderProgram fullscreen;
		MyDevice::GetInstance().CreateGraphicsShaderProgram(fullscreen, simple.Finalize());
		Require(mock->attributes.empty() && mock->vertexBindings.empty() && !mock->depth,
		    "Fullscreen layout and optional depth");
		const auto matrix = files.Compile("matrix", shaderc_vertex_shader,
		    "#version 450\nlayout(location=0) in mat4 transform; void main(){gl_Position=transform*vec4(1);}");
		GraphicsShaderProgramCreateInfo complex;
		complex.AddVertexShader(matrix)
		    .AddFragmentShader(color);
		complex.SetDefaultColorAttachment(0, VK_FORMAT_R8G8B8A8_UNORM);
		GraphicsShaderProgram matrixProgram;
		MyDevice::GetInstance().CreateGraphicsShaderProgram(matrixProgram, complex.Finalize());
		Throws([&]() { matrixProgram.GetVkPipeline({}); }, "explicit vertex layout");
		GraphicsPipelineStateInfo matrixState;
		for (uint32_t location = 0; location < 4; ++location)
			matrixState.AddVertexAttribute(0, location, 16 * location, 64, VK_FORMAT_R32G32B32A32_SFLOAT);
		matrixProgram.GetVkPipeline(matrixState);
		const auto sharedLocation = files.Compile("shared_output_location", shaderc_fragment_shader, R"(#version 450
layout(location=0, component=0) out vec2 first;
layout(location=0, component=2) out vec2 second;
void main() { first=vec2(1); second=vec2(0); })");
		const auto sharedReflection = ReflectEntry(sharedLocation, VK_SHADER_STAGE_FRAGMENT_BIT);
		Require(sharedReflection.outputs.size() == 2 &&
		    std::all_of(sharedReflection.outputs.begin(), sharedReflection.outputs.end(),
		        [](const auto& output) -> bool { return output.location == 0; }) &&
		    std::any_of(sharedReflection.outputs.begin(), sharedReflection.outputs.end(),
		        [](const auto& output) -> bool { return output.name == "first" && output.format == VK_FORMAT_R32G32_SFLOAT; }) &&
		    std::any_of(sharedReflection.outputs.begin(), sharedReflection.outputs.end(),
		        [](const auto& output) -> bool { return output.name == "second" && output.format == VK_FORMAT_UNDEFINED; }),
		    "Variables sharing a location must remain separate reflection records");
		GraphicsShaderProgramCreateInfo sharedInfo;
		sharedInfo.AddVertexShader(full).AddFragmentShader(sharedLocation)
		    .SetDefaultColorAttachment(0, VK_FORMAT_R8G8B8A8_UNORM);
		GraphicsShaderProgram sharedProgram;
		Throws([&]() { MyDevice::GetInstance().CreateGraphicsShaderProgram(sharedProgram, sharedInfo.Finalize()); }, "unique fragment output locations");
		sharedInfo.Reset().AddVertexShader(full).AddFragmentShader(sharedLocation);
		MyDevice::GetInstance().CreateGraphicsShaderProgram(sharedProgram, sharedInfo.Finalize());
		GraphicsPipelineStateInfo sharedState;
		sharedState.SetRenderPassSubpass(multiPass);
		sharedProgram.GetVkPipeline(sharedState);
	}

	auto MultiRayTracing(ShaderFiles& files, bool multiple = true) -> std::string
	{
		std::string assembly = R"(
OpCapability Shader
OpCapability RayTracingKHR
OpExtension "SPV_KHR_ray_tracing"
OpMemoryModel Logical GLSL450
OpEntryPoint RayGenerationKHR %raygen "shared" %data %pc
OpEntryPoint RayGenerationKHR %otherRaygen "otherRaygen"
OpEntryPoint MissKHR %miss "shared"
OpEntryPoint MissKHR %otherMiss "otherMiss"
OpEntryPoint ClosestHitKHR %closest "shared"
OpEntryPoint AnyHitKHR %any "shared"
OpEntryPoint IntersectionKHR %intersection "shared"
OpEntryPoint CallableKHR %callable "shared"
OpName %data "data"
OpName %pc "pc"
OpDecorate %Block Block
OpMemberDecorate %Block 0 Offset 0
OpDecorate %data DescriptorSet 2
OpDecorate %data Binding 3
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%zero = OpConstant %uint 0
%Block = OpTypeStruct %uint
%ssbo = OpTypePointer StorageBuffer %Block
%ssboUint = OpTypePointer StorageBuffer %uint
%push = OpTypePointer PushConstant %Block
%pushUint = OpTypePointer PushConstant %uint
%data = OpVariable %ssbo StorageBuffer
%pc = OpVariable %push PushConstant
%raygen = OpFunction %void None %fn
%a = OpLabel
%ptr = OpAccessChain %ssboUint %data %zero
%old = OpLoad %uint %ptr
%pushPtr = OpAccessChain %pushUint %pc %zero
%increment = OpLoad %uint %pushPtr
%next = OpIAdd %uint %old %increment
OpStore %ptr %next
OpReturn
OpFunctionEnd
%otherRaygen = OpFunction %void None %fn
%b = OpLabel
OpReturn
OpFunctionEnd
%miss = OpFunction %void None %fn
%c = OpLabel
OpReturn
OpFunctionEnd
%otherMiss = OpFunction %void None %fn
%d = OpLabel
OpReturn
OpFunctionEnd
%closest = OpFunction %void None %fn
%e = OpLabel
OpReturn
OpFunctionEnd
%any = OpFunction %void None %fn
%f = OpLabel
OpReturn
OpFunctionEnd
%intersection = OpFunction %void None %fn
%g = OpLabel
OpReturn
OpFunctionEnd
%callable = OpFunction %void None %fn
%h = OpLabel
OpReturn
OpFunctionEnd
)";
		if (!multiple)
		{
			for (const std::string line : {
			    "OpEntryPoint RayGenerationKHR %otherRaygen \"otherRaygen\"\n",
			    "OpEntryPoint MissKHR %otherMiss \"otherMiss\"\n"})
				assembly.erase(assembly.find(line), line.size());
		}
		return files.Assemble(multiple ? "multi_ray" : "unique_ray", assembly);
	}

	void TestRayEntrySelection(ShaderFiles& files, const std::string& vertex)
	{
		const auto multi = MultiRayTracing(files);
		const auto unique = MultiRayTracing(files, false);
		RayTracingShaderProgramCreateInfo builder;
		std::string path = unique;
		builder.AddMissShaderGroup("first", path)
		    .AddTriangleHitShaderGroup("alpha", path, path)
		    .AddRayGenerationShaderGroup("main", path)
		    .AddMissShaderGroup("same", path)
		    .AddMissShaderGroup("other", path)
		    .AddProceduralHitShaderGroup("volume", path, path, path)
		    .AddCallableShaderGroup("lighting", path)
		    .AddCallableShaderGroup("lighting_copy", path);
		path.clear();
		const auto creates = mock->shaderCreates;
		std::optional<RayTracingShaderProgram> program(std::in_place);
		MyDevice::GetInstance().CreateRayTracingShaderProgram(*program, builder.Finalize());
		Require(mock->shaderCreates == creates + 1 && mock->rayStages == std::vector<VkShaderStageFlagBits>({
		    VK_SHADER_STAGE_MISS_BIT_KHR, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, VK_SHADER_STAGE_ANY_HIT_BIT_KHR,
		    VK_SHADER_STAGE_RAYGEN_BIT_KHR, VK_SHADER_STAGE_INTERSECTION_BIT_KHR,
		    VK_SHADER_STAGE_CALLABLE_BIT_KHR}) &&
		    std::set<VkShaderModule>(mock->rayModules.begin(), mock->rayModules.end()).size() == 1,
		    "Ray stages must share one module and deduplicate file/stage in first-use order");
		Require(mock->rayEntries == std::vector<std::string>(6, "shared") &&
		    mock->rayGroups[3].generalShader == 0 && mock->rayGroups[5].closestHitShader == 1 &&
		    mock->rayGroups[5].anyHitShader == 2 && mock->rayGroups[5].intersectionShader == 4 &&
		    mock->rayGroups[6].generalShader == mock->rayGroups[7].generalShader,
		    "Group indices must remap deduplicated stages");
		Require(program->GetShaderGroupSet().GetGroupData("first").handle[0] == 0 &&
		    program->GetShaderGroupSet().GetGroupData("same").handle[0] == 3 &&
		    program->GetShaderGroupSet().GetGroupData("lighting_copy").handle[0] == 7,
		    "Named groups remain independent when sharing shader stages");
		program.emplace();
		const auto live = mock->shaderCreates - mock->shaderDestroys;
		RayTracingShaderProgramCreateInfo ambiguous;
		ambiguous.AddRayGenerationShaderGroup("main", multi);
		Throws([&]() { MyDevice::GetInstance().CreateRayTracingShaderProgram(*program, ambiguous.Finalize()); }, "multiple entries for stage");
		auto rejected = [&](const auto& add)
		{
			RayTracingShaderProgramCreateInfo invalid;
			invalid.AddRayGenerationShaderGroup("main", unique);
			add(invalid);
			Throws([&]() { MyDevice::GetInstance().CreateRayTracingShaderProgram(*program, invalid.Finalize()); }, "does not match");
			Require(program->GetVkPipeline() == VK_NULL_HANDLE &&
			    program->GetLayout().GetVkPipelineLayout() == VK_NULL_HANDLE &&
			    mock->shaderCreates - mock->shaderDestroys == live, "Selection failure must leave cached modules unchanged");
		};
		rejected([&](auto& bad) { bad.AddRayGenerationShaderGroup("bad", vertex); });
		rejected([&](auto& bad) { bad.AddMissShaderGroup("bad", vertex); });
		rejected([&](auto& bad) { bad.AddCallableShaderGroup("bad", vertex); });
		rejected([&](auto& bad) { bad.AddTriangleHitShaderGroup("bad", vertex); });
		rejected([&](auto& bad) { bad.AddTriangleHitShaderGroup("bad", unique, vertex); });
		rejected([&](auto& bad) { bad.AddProceduralHitShaderGroup("bad", unique, vertex); });
		Throws([&]() { builder.AddRayGenerationShaderGroup("retry", ""); }, "file is unset");
		Throws([&]() { builder.AddMissShaderGroup("retry", ""); }, "file is unset");
		Throws([&]() { builder.AddCallableShaderGroup("retry", ""); }, "file is unset");
		Throws([&]() { builder.AddProceduralHitShaderGroup("retry", std::nullopt, ""); }, "file is unset");
		Throws([&]() { builder.AddProceduralHitShaderGroup("retry", unique, unique, ""); }, "file is unset");
		builder.AddMissShaderGroup("retry", unique);
		MyDevice::GetInstance().CreateRayTracingShaderProgram(*program, builder.Finalize());
		Require(mock->rayStages.size() == 6 && mock->rayGroups.size() == 9, "Rejected additions must not reserve names or shaders");
		std::cout << "Single-entry-per-stage ray tracing sharing, group remapping and recovery tests passed.\n";
	}

	void TestRayTracing(ShaderFiles& files, const std::string& compute,
	    const std::string& vertex, const std::string& fragment)
	{
		const std::string prefix = "#version 460\n#extension GL_EXT_ray_tracing : require\n";
		const auto raygenFile = files.Compile("raygen", shaderc_raygen_shader, prefix + R"(
layout(set=2,binding=3) buffer Data { uint value; } data;
layout(push_constant) uniform Push { layout(offset=16) vec4 value; } pc;
void main(){ data.value = uint(pc.value.x); })");
		const auto missFile = files.Compile("miss", shaderc_miss_shader, prefix + R"(
layout(set=2,binding=3) buffer Data { uint value; } alias;
layout(push_constant) uniform Push { layout(offset=16) vec4 value; } pc;
void main(){ alias.value = uint(pc.value.x); })");
		const auto miss2File = files.Compile("miss2", shaderc_miss_shader, prefix + R"(
layout(set=2,binding=3) buffer Data { uint value; } secondAlias;
layout(push_constant) uniform Push { layout(offset=80) vec4 value; } pc;
void main(){ secondAlias.value = uint(pc.value.x); })");
		const auto hitFile = files.Compile("closest", shaderc_closesthit_shader, prefix + "void main(){}");
		const auto anyFile = files.Compile("any", shaderc_anyhit_shader, prefix + "void main(){}");
		const auto intersectionFile = files.Compile("intersection", shaderc_intersection_shader, prefix + "void main(){}");
		const auto callableFile = files.Compile("callable", shaderc_callable_shader, prefix + "void main(){}");
		RayTracingShaderProgramCreateInfo builder;
		auto raygen = raygenFile;
		const auto miss = missFile;
		const auto miss2 = miss2File;
		const auto hit = hitFile;
		const auto any = anyFile;
		const auto intersection = intersectionFile;
		const auto callable = callableFile;
		std::string firstName = "background";
		builder.AddMissShaderGroup(firstName, miss)
		    .AddTriangleHitShaderGroup("alpha", hit, any)
		    .AddRayGenerationShaderGroup("main", raygen)
		    .AddMissShaderGroup("background2", miss2)
		    .AddCallableShaderGroup("lighting", callable)
		    .AddProceduralHitShaderGroup("volume", hit, intersection, any)
		    .AddTriangleHitShaderGroup("opaque", hit)
		    .AddTriangleHitShaderGroup("mask", std::nullopt, any)
		    .AddTriangleHitShaderGroup("empty")
		    .AddProceduralHitShaderGroup("volume_only", std::nullopt, intersection)
		    .AddProceduralHitShaderGroup("volume_mask", std::nullopt, intersection, any)
		    .AddMissShaderGroup("background_copy", miss)
		    .AddRayGenerationShaderGroup("main_copy", raygen)
		    .AddProceduralHitShaderGroup("volume_opaque", hit, intersection)
		    .CustomizeMaxRecursionDepth(2).CustomizePipelineCache(Handle<VkPipelineCache>(77));
		firstName = "changed";
		raygen = "changed-after-registration.spv";
		RayTracingShaderProgram program;
		const auto creates = mock->shaderCreates;
		MyDevice::GetInstance().CreateRayTracingShaderProgram(program, builder.Finalize());
		Require(program.GetShaderGroupCount() == 14 && mock->rayGroups.size() == 14 &&
		    mock->shaderCreates - creates == 7, "Shared shaders must create exactly one module per configuration");
		Require(mock->rayStages == std::vector<VkShaderStageFlagBits>({VK_SHADER_STAGE_MISS_BIT_KHR,
		    VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, VK_SHADER_STAGE_ANY_HIT_BIT_KHR, VK_SHADER_STAGE_RAYGEN_BIT_KHR,
		    VK_SHADER_STAGE_MISS_BIT_KHR, VK_SHADER_STAGE_CALLABLE_BIT_KHR, VK_SHADER_STAGE_INTERSECTION_BIT_KHR}) &&
		    std::all_of(mock->rayEntries.begin(), mock->rayEntries.end(), [](const auto& entry) -> bool
		    { return entry == "main"; }) &&
		    std::set<VkShaderModule>(mock->rayModules.begin(), mock->rayModules.end()).size() == 7,
		    "Stages must follow first registration order and retain copied entries");
		Require(mock->rayDepth == 2 && mock->rayCache == Handle<VkPipelineCache>(77), "Recursion depth/cache settings");
		auto checkRecord = [&](size_t index, VkRayTracingShaderGroupTypeKHR type, uint32_t general,
		    uint32_t closest, uint32_t anyHit, uint32_t intersect)
		{
			const auto& record = mock->rayGroups.at(index);
			Require(record.type == type && record.generalShader == general && record.closestHitShader == closest &&
			    record.anyHitShader == anyHit && record.intersectionShader == intersect, "Vulkan group references");
		};
		constexpr auto unused = VK_SHADER_UNUSED_KHR;
		constexpr auto general = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
		constexpr auto triangle = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
		constexpr auto procedural = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR;
		checkRecord(0, general, 0, unused, unused, unused);
		checkRecord(1, triangle, unused, 1, 2, unused);
		checkRecord(2, general, 3, unused, unused, unused);
		checkRecord(3, general, 4, unused, unused, unused);
		checkRecord(4, general, 5, unused, unused, unused);
		checkRecord(5, procedural, unused, 1, 2, 6);
		checkRecord(6, triangle, unused, 1, unused, unused);
		checkRecord(7, triangle, unused, unused, 2, unused);
		checkRecord(8, triangle, unused, unused, unused, unused);
		checkRecord(9, procedural, unused, unused, unused, 6);
		checkRecord(10, procedural, unused, unused, 2, 6);
		checkRecord(11, general, 0, unused, unused, unused);
		checkRecord(12, general, 3, unused, unused, unused);
		checkRecord(13, procedural, unused, 1, unused, 6);
		Require(program.GetLayout().GetSetBinding("data") == program.GetLayout().GetSetBinding("alias") &&
		    program.GetLayout().GetSetBinding("alias") == program.GetLayout().GetSetBinding("secondAlias"),
		    "Multiple miss shaders must merge reflected aliases");
		const auto& ranges = program.GetLayout().GetVkPushConstantRanges();
		Require(ranges.size() == 2 && std::any_of(ranges.begin(), ranges.end(), [](const auto& range) -> bool
		    { return range.stageFlags == VK_SHADER_STAGE_MISS_BIT_KHR && range.offset == 16 && range.size == 80; }),
		    "Same-stage push constant ranges must merge");
		auto checkGroup = [&](std::string_view name, ShaderTableType type, uint8_t index)
		{
			const auto& data = program.GetShaderGroupSet().GetGroupData(name);
			Require(data.type == type && data.handle.size() == 32 &&
			    std::all_of(data.handle.begin(), data.handle.begin() + mock->handleSize,
			        [=](uint8_t byte) -> bool { return byte == index; }) &&
			    std::all_of(data.handle.begin() + mock->handleSize, data.handle.end(),
			        [](uint8_t byte) -> bool { return byte == 0; }), "Named group handle bytes and alignment");
		};
		checkGroup("background", ShaderTableType::Miss, 0);
		checkGroup("alpha", ShaderTableType::Hit, 1);
		checkGroup("main", ShaderTableType::RayGeneration, 2);
		checkGroup("background2", ShaderTableType::Miss, 3);
		checkGroup("lighting", ShaderTableType::Callable, 4);
		checkGroup("volume", ShaderTableType::Hit, 5);
		checkGroup("opaque", ShaderTableType::Hit, 6);
		checkGroup("mask", ShaderTableType::Hit, 7);
		checkGroup("empty", ShaderTableType::Hit, 8);
		checkGroup("volume_only", ShaderTableType::Hit, 9);
		checkGroup("volume_mask", ShaderTableType::Hit, 10);
		checkGroup("background_copy", ShaderTableType::Miss, 11);
		checkGroup("main_copy", ShaderTableType::RayGeneration, 12);
		checkGroup("volume_opaque", ShaderTableType::Hit, 13);
		Throws([&]() { program.GetShaderGroupSet().GetGroupData("missing"); }, "Unknown");
		Throws([&]() { program.GetShaderGroupSet().GetGroupData(""); }, "Unknown");
		const auto resourceFile = files.Compile("ray_resources", shaderc_raygen_shader, prefix + R"(
layout(set=0,binding=0) uniform accelerationStructureEXT scene;
layout(set=1,binding=2,rgba8) uniform image2D outputImage;
layout(location=0) rayPayloadEXT vec4 payload;
void main(){ traceRayEXT(scene, 0u, 255u, 0u, 0u, 0u, vec3(0), 0.01, vec3(0,0,1), 100.0, 0);
imageStore(outputImage, ivec2(0), payload); })");
		PipelineLayout resourceLayout;
		ShaderProgramReflection resourceReflection;
		resourceReflection.Create({ReflectEntry(resourceFile, VK_SHADER_STAGE_RAYGEN_BIT_KHR)});
		MyDevice::GetInstance().GetOrCreatePipelineLayout(resourceLayout, PipelineLayoutCreateInfo{}.SetReflection(resourceReflection).Finalize());
		Require(resourceLayout.GetVkDescriptorBindings()[0].at(0).descriptorType ==
		    VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR &&
		    resourceLayout.GetVkDescriptorBindings()[1].at(2).descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
		    "Ray tracing must reflect acceleration structures and storage images");
		TopLevelAccelStruct acceleration;
		auto outputView = MakeShaderBindingTestView(7, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT);
		ShaderResources specialResources;
		specialResources.SetAccelerationStructure("scene", acceleration);
		specialResources.SetImage("outputImage", outputView, VK_IMAGE_LAYOUT_GENERAL);
		const auto wanted = ShaderBindingTestProbe::Resolve(specialResources, resourceLayout);
		// The cache hashes the native image view but compares the retained resource identity.
		mock->aliasedView = outputView.GetVkImageView();
		auto otherView = MakeShaderBindingTestView(8, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT);
		mock->aliasedView = VK_NULL_HANDLE;
		specialResources.SetImage("outputImage", otherView, VK_IMAGE_LAYOUT_GENERAL);
		const auto different = ShaderBindingTestProbe::Resolve(specialResources, resourceLayout);
		VulkanDetail::DynamicDescriptorPool imagePool;
		imagePool.Create();
		const auto& imageLayout = resourceLayout.GetDescriptorSetLayout(1);
		const auto cached = imagePool.GetOrAllocateTransient(imageLayout, wanted[1]);
		Require(imagePool.GetOrAllocateTransient(imageLayout, different[1]) != cached &&
		    imagePool.GetOrAllocateTransient(imageLayout, wanted[1]) == cached,
		    "A descriptor hash collision must not merge distinct image resources");
		auto groupCopy = program.GetShaderGroupSet();
		Require(groupCopy.GetGroupData("alpha").handle.data() !=
		    program.GetShaderGroupSet().GetGroupData("alpha").handle.data(), "GroupSet copy must own its handles");
		auto secondCopy = groupCopy;
		groupCopy.Reset();
		Throws([&]() { groupCopy.GetGroupData("main"); }, "Unknown");
		Require(secondCopy.GetGroupData("main").handle[0] == 2, "Reset must not invalidate other copies");
		ShaderBindingTableCreateInfo sbtInfo;
		sbtInfo.SetShaderGroupSet(secondCopy)
		    .SetTableCapacity(ShaderTableType::RayGeneration, 1, 0);
		Throws([&]() { sbtInfo.SetTableCapacity(ShaderTableType::Max, 1, 0); }, "Invalid shader table type");
		Throws([&]() { MyDevice::GetInstance().CreateRayTracingShaderProgram(program, builder.Finalize()); }, "already created");
		ComputeShaderProgramCreateInfo computeInfo;
		computeInfo.SetShader(compute);
		ComputeShaderProgram computeProgram;
		MyDevice::GetInstance().CreateComputeShaderProgram(computeProgram, computeInfo.Finalize());
		GraphicsShaderProgramCreateInfo graphicsInfo;
		graphicsInfo.AddVertexShader(vertex)
		    .AddFragmentShader(fragment);
		graphicsInfo.SetDefaultColorAttachment(0, VK_FORMAT_R8G8B8A8_UNORM);
		graphicsInfo.SetDefaultColorAttachment(2, VK_FORMAT_R8G8B8A8_UNORM);
		GraphicsShaderProgram graphicsProgram;
		MyDevice::GetInstance().CreateGraphicsShaderProgram(graphicsProgram, graphicsInfo.Finalize());
		ShaderBindingTestProbe::TestBuffer buffer;
		ShaderResources resources;
		resources.SetBuffer("data", buffer.value, 0, 16);
		ShaderResources graphicsResources;
		graphicsResources.SetBuffer("camera", buffer.value, 0, 64);
		CommandBuffer commands;
		Throws([&]() { commands.BindGraphicsShaderResource(resources); }, "graphics program before");
		Throws([&]() { commands.BindComputeShaderResource(resources); }, "compute program before");
		Throws([&]() { commands.BindRayTracingShaderResource(resources); }, "ray tracing program before");
		commands.BindComputeProgram(computeProgram);
		commands.BindRayTracingProgram(program);
		commands.BindComputeShaderResource(resources);
		commands.BindRayTracingShaderResource(resources);
		resources.SetBuffer("data", buffer.value, 16, 16);
		commands.BindRayTracingShaderResource(resources);
		const auto& pass = graphicsProgram.GetDefaultRenderPassDesc();
		const auto albedo = MakeShaderBindingTestView(13, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
		const auto normal = MakeShaderBindingTestView(14, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
		FramebufferDesc framebuffer;
		framebuffer.SetImageView("albedo", albedo);
		framebuffer.SetImageView("normal", normal);
		commands.BeginRenderPass(pass, framebuffer, 0, 0, 16, 16);
		commands.BindGraphicsProgram(graphicsProgram);
		commands.BindGraphicsShaderResource(graphicsResources);
		Throws([&]() { commands.BindRayTracingProgram(program); }, "no active render pass");
		Throws([&]() { commands.BindRayTracingShaderResource(resources); }, "no active render pass");
		Throws([&]() { commands.BindComputeShaderResource(resources); }, "no active render pass");
		commands.EndRenderPass();
		commands.BindComputeShaderResource(resources);
		commands.BindRayTracingShaderResource(resources);
		resources.SetBuffer("data", buffer.value, 32, 16);
		VulkanDetail::DynamicDescriptorPool allocator;
		allocator.Create();
		mock->queueFlags = VK_QUEUE_GRAPHICS_BIT;
		Throws([&]() { ShaderBindingTestProbe::Prepare(commands, allocator, QueueFamilyType::GRAPHICS); },
		    "compute-capable");
		mock->queueFlags |= VK_QUEUE_COMPUTE_BIT;
		ShaderBindingTestProbe::Prepare(commands, allocator, QueueFamilyType::GRAPHICS);
		mock->events.clear();
		mock->boundSets.clear();
		mock->resourcePoints.clear();
		mock->resourceLayouts.clear();
		ShaderBindingTestProbe::Record(commands);
		Require(mock->events == std::vector<std::string>({"compute", "raytracing", "resources", "resources",
		    "resources", "begin", "graphics", "resources", "end", "resources", "resources"}),
		    "Bind points must preserve independent program state and command order");
		Require(mock->resourcePoints == std::vector<VkPipelineBindPoint>({VK_PIPELINE_BIND_POINT_COMPUTE,
		    VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
		    VK_PIPELINE_BIND_POINT_GRAPHICS, VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR}),
		    "Resource entry points must target their own bind point");
		Require(mock->resourceLayouts[0] == computeProgram.GetLayout().GetVkPipelineLayout() &&
		    mock->resourceLayouts[1] == program.GetLayout().GetVkPipelineLayout() &&
		    mock->boundSets[1] != mock->boundSets[2] && mock->boundSets[2] == mock->boundSets[5],
		    "Resource targets and snapshots must remain independent");
		CommandBuffer computeQueue;
		computeQueue.BindRayTracingProgram(program);
		computeQueue.BindRayTracingShaderResource(resources);
		ShaderBindingTestProbe::Prepare(computeQueue, allocator, QueueFamilyType::COMPUTE);
		Throws([&]() { ShaderBindingTestProbe::Prepare(computeQueue, allocator, QueueFamilyType::TRANSFER); }, "this queue");
		ShaderBindingTestProbe::FrameLifecycle(std::move(computeQueue));
		RayTracingShaderProgram secondProgram;
		MyDevice::GetInstance().CreateRayTracingShaderProgram(secondProgram, builder.Finalize());
		CommandBuffer switchCommands;
		switchCommands.BindRayTracingProgram(program);
		switchCommands.BindRayTracingShaderResource(resources);
		switchCommands.BindRayTracingProgram(secondProgram);
		switchCommands.BindComputeProgram(computeProgram);
		switchCommands.BindRayTracingShaderResource(resources);
		ShaderBindingTestProbe::Prepare(switchCommands, allocator, QueueFamilyType::COMPUTE);
		mock->events.clear();
		ShaderBindingTestProbe::Record(switchCommands);
		Require(mock->events == std::vector<std::string>({"raytracing", "resources", "raytracing", "compute", "resources"}),
		    "Switching ray tracing programs must preserve typed binding order");
		RayTracingShaderProgramCreateInfo badEntry;
		badEntry.AddRayGenerationShaderGroup("main", raygenFile);
		badEntry.AddMissShaderGroup("background", miss).AddMissShaderGroup("wrong_stage", raygenFile);
		RayTracingShaderProgram entryProgram;
		Throws([&]() { MyDevice::GetInstance().CreateRayTracingShaderProgram(entryProgram, badEntry.Finalize()); }, "does not match SPIR-V");
		RayTracingShaderProgramCreateInfo badSpirvStage;
		badSpirvStage.AddMissShaderGroup("background", miss)
		    .AddRayGenerationShaderGroup("main", missFile);
		Throws([&]() { MyDevice::GetInstance().CreateRayTracingShaderProgram(entryProgram, badSpirvStage.Finalize()); }, "does not match SPIR-V");
		const auto oversized = files.Compile("ray_push_limit", shaderc_raygen_shader, prefix + R"(
layout(push_constant) uniform Push { layout(offset=256) vec4 value; } pc;
void main(){ if (pc.value.x > 0) return; })");
		RayTracingShaderProgramCreateInfo oversizedBuilder;
		oversizedBuilder.AddRayGenerationShaderGroup("main", oversized);
		Throws([&]() { MyDevice::GetInstance().CreateRayTracingShaderProgram(entryProgram, oversizedBuilder.Finalize()); }, "exceeds device limits");
		RayTracingShaderProgramCreateInfo invalid;
		Throws([&]() { invalid.AddMissShaderGroup("", miss); }, "name is empty");
		Throws([&]() { invalid.AddTriangleHitShaderGroup(""); }, "name is empty");
		Throws([&]() { invalid.AddTriangleHitShaderGroup("retry", ""); }, "file is unset");
		Throws([&]() { invalid.AddTriangleHitShaderGroup("retry", hit, ""); }, "file is unset");
		Throws([&]() { invalid.AddTriangleHitShaderGroup("retry", std::nullopt, ""); }, "file is unset");
		Throws([&]() { invalid.AddProceduralHitShaderGroup("retry", hit, intersection, ""); }, "file is unset");
		// Failed hit registrations must not retain their valid closest/intersection shaders or names.
		invalid.AddRayGenerationShaderGroup("main", raygenFile)
		    .AddMissShaderGroup("retry", miss);
		Throws([&]() { invalid.AddMissShaderGroup("main", miss); }, "Duplicate");
		Throws([&]() { invalid.AddTriangleHitShaderGroup("retry", hit); }, "Duplicate");
		Throws([&]() { invalid.AddCallableShaderGroup("retry", callable); }, "Duplicate");
		std::optional<RayTracingShaderProgram> failed(std::in_place);
		MyDevice::GetInstance().CreateRayTracingShaderProgram(*failed, invalid.Finalize());
		Require(mock->rayStages == std::vector<VkShaderStageFlagBits>({VK_SHADER_STAGE_RAYGEN_BIT_KHR, VK_SHADER_STAGE_MISS_BIT_KHR}) &&
		    mock->rayGroups.size() == 2 && mock->rayGroups[1].generalShader == 1,
		    "Rejected groups must leave no partial shaders, groups or reserved names");
		failed.emplace();
		RayTracingShaderProgramCreateInfo missingRaygen;
		missingRaygen.AddMissShaderGroup("background", miss);
		Throws([&]() { MyDevice::GetInstance().CreateRayTracingShaderProgram(*failed, missingRaygen.Finalize()); }, "ray generation group");
		RayTracingShaderProgramCreateInfo empty;
		Throws([&]() { MyDevice::GetInstance().CreateRayTracingShaderProgram(*failed, empty.Finalize()); }, "ray generation group");
		auto badDepth = builder;
		badDepth.CustomizeMaxRecursionDepth(0);
		Throws([&]() { MyDevice::GetInstance().CreateRayTracingShaderProgram(*failed, badDepth.Finalize()); }, "recursion depth");
		badDepth.CustomizeMaxRecursionDepth(5);
		Throws([&]() { MyDevice::GetInstance().CreateRayTracingShaderProgram(*failed, badDepth.Finalize()); }, "recursion depth");
		auto checkClean = [&]()
		{
			Require(failed->GetVkPipeline() == VK_NULL_HANDLE &&
			    failed->GetLayout().GetVkPipelineLayout() == VK_NULL_HANDLE &&
			    failed->GetShaderGroupCount() == 0,
			    "Failed creation must clean pipeline, reflection and group state");
			Throws([&]() { failed->GetLayout().GetSetBinding("data"); }, "Unknown shader resource");
			Throws([&]() { failed->GetShaderGroupSet().GetGroupData("main"); }, "Unknown");
		};
		// Use uncached SPIR-V so the injected failure reaches native creation.
		RayTracingShaderProgramCreateInfo retry;
		retry.AddRayGenerationShaderGroup("main", files.Compile("retry_ray", shaderc_raygen_shader, prefix + "void main(){}"))
		    .AddMissShaderGroup("retry", files.Compile("retry_miss", shaderc_miss_shader, prefix + "void main(){}"));
		mock->failShaderAt = mock->shaderCreates + 2;
		const auto liveModules = mock->shaderCreates - mock->shaderDestroys;
		Throws([&]() { MyDevice::GetInstance().CreateRayTracingShaderProgram(*failed, retry.Finalize()); }, "Failed to create shader module");
		mock->failShaderAt = 0;
		checkClean();
		Require(mock->shaderCreates - mock->shaderDestroys == liveModules + 1, "The first module remains cached after partial creation");
		mock->failRayPipeline = true;
		Throws([&]() { MyDevice::GetInstance().CreateRayTracingShaderProgram(*failed, retry.Finalize()); }, "Failed to allocate ray tracing pipeline");
		mock->failRayPipeline = false;
		checkClean();
		mock->failGroupHandles = true;
		Throws([&]() { MyDevice::GetInstance().CreateRayTracingShaderProgram(*failed, retry.Finalize()); }, "Failed to get group handle");
		mock->failGroupHandles = false;
		checkClean();
		Require(mock->shaderCreates - mock->shaderDestroys == liveModules + 2, "Pipeline/handle failures must preserve cached modules");
		MyDevice::GetInstance().CreateRayTracingShaderProgram(*failed, builder.Finalize());
		failed.emplace();
		checkClean();
		MyDevice::GetInstance().CreateRayTracingShaderProgram(*failed, builder.Finalize());
		Require(failed->GetShaderGroupSet().GetGroupData("main").handle[0] == 2, "Recreation must rebuild named handles");
		// Exact file strings are keys, even when two strings resolve to the same file/contents.
		const auto aliasFile = (std::filesystem::path(missFile).parent_path() / "." /
		    std::filesystem::path(missFile).filename()).string();
		Require(aliasFile != missFile, "Distinct shader path spelling");
		RayTracingShaderProgramCreateInfo pathBuilder;
		pathBuilder.AddRayGenerationShaderGroup("main", raygenFile)
		    .AddMissShaderGroup("first", miss).AddMissShaderGroup("alias", aliasFile);
		RayTracingShaderProgram pathProgram;
		MyDevice::GetInstance().CreateRayTracingShaderProgram(pathProgram, pathBuilder.Finalize());
		Require(mock->rayStages.size() == 3 && mock->rayGroups[1].generalShader != mock->rayGroups[2].generalShader,
		    "Deduplication must compare file strings without path normalization or content hashing");
	}

	void TestPushConstantLimits(ShaderFiles& files)
	{
		// The mock device supports 256 bytes; ranges beyond 128 bytes must remain usable.
		const std::string pushBlock = "layout(push_constant) uniform Push { layout(offset=128) vec4 value[8]; } pc;\n";
		const auto compute = files.Compile("compute_large_push", shaderc_compute_shader,
		    "#version 450\nlayout(local_size_x=1) in;\n" + pushBlock +
		    "layout(set=0,binding=0) buffer Data { vec4 value; } data;\nvoid main() { data.value = pc.value[7]; }");
		ComputeShaderProgramCreateInfo computeInfo;
		computeInfo.SetShader(compute);
		std::optional<ComputeShaderProgram> computeProgram(std::in_place);
		MyDevice::GetInstance().CreateComputeShaderProgram(*computeProgram, computeInfo.Finalize());
		const auto& computeRanges = computeProgram->GetLayout().GetVkPushConstantRanges();
		Require(computeRanges.size() == 1 && computeRanges[0].offset == 128 && computeRanges[0].size == 128,
		    "Compute push constants must use the device limit instead of a fixed 128-byte limit");

		const auto vertex = files.Compile("vertex_large_push", shaderc_vertex_shader,
		    "#version 450\n" + pushBlock + "void main() { gl_Position = pc.value[7]; }");
		GraphicsShaderProgramCreateInfo graphicsInfo;
		graphicsInfo.AddVertexShader(vertex);
		GraphicsShaderProgram graphicsProgram;
		MyDevice::GetInstance().CreateGraphicsShaderProgram(graphicsProgram, graphicsInfo.Finalize());
		const auto& graphicsRanges = graphicsProgram.GetLayout().GetVkPushConstantRanges();
		Require(graphicsRanges.size() == 1 && graphicsRanges[0].offset == 128 && graphicsRanges[0].size == 128,
		    "Graphics push constants must use the device limit instead of a fixed 128-byte limit");

		const auto oversized = files.Compile("compute_oversized_push", shaderc_compute_shader,
		    "#version 450\nlayout(local_size_x=1) in;\n"
		    "layout(push_constant) uniform Push { layout(offset=256) uint value; } pc;\n"
		    "layout(set=0,binding=0) buffer Data { uint value; } data;\nvoid main() { data.value = pc.value; }");
		computeProgram.emplace();
		computeInfo.SetShader(oversized);
		Throws([&]() { MyDevice::GetInstance().CreateComputeShaderProgram(*computeProgram, computeInfo.Finalize()); }, "exceeds device limits");
		Require(computeProgram->GetLayout().GetVkPipelineLayout() == VK_NULL_HANDLE,
		    "Oversized push constants must leave no program layout after failure");
	}

	void TestResourceTypes()
	{
		PipelineLayout layout;
		ShaderBindingTestProbe::AddResource(layout, "image", 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
		ShaderBindingTestProbe::AddResource(layout, "combined", 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
		ShaderBindingTestProbe::AddResource(layout, "storage", 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
		ShaderBindingTestProbe::AddResource(layout, "sampler", 3, VK_DESCRIPTOR_TYPE_SAMPLER);
		ShaderBindingTestProbe::AddResource(layout, "texel", 4, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER);
		ShaderBindingTestProbe::AddResource(layout, "acceleration", 5, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR);
		auto view = MakeShaderBindingTestView(6, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
		Sampler sampler;
		BufferView texel;
		TopLevelAccelStruct acceleration;
		ShaderResources resources;
		resources.SetImage("image", view);
		resources.SetCombinedImageSampler("combined", view, sampler);
		resources.SetImage("storage", view, VK_IMAGE_LAYOUT_GENERAL);
		resources.SetSampler("sampler", sampler);
		resources.SetBufferView("texel", texel);
		resources.SetAccelerationStructure("acceleration", acceleration);
		ShaderBindingTestProbe::Resolve(resources, layout);
		resources.SetImage("storage", view);
		Throws([&]() { ShaderBindingTestProbe::Resolve(resources, layout); }, "mismatch");
		resources.SetImage("storage", view, VK_IMAGE_LAYOUT_GENERAL);
		resources.SetImage("image", view, VK_IMAGE_LAYOUT_UNDEFINED);
		Throws([&]() { ShaderBindingTestProbe::Resolve(resources, layout); }, "mismatch");
		resources.SetImage("image", view);
		resources.SetCombinedImageSampler("image", view, sampler);
		Throws([&]() { ShaderBindingTestProbe::Resolve(resources, layout); }, "mismatch");
		resources.SetImage("image", view);
		resources.SetBufferView("sampler", texel);
		Throws([&]() { ShaderBindingTestProbe::Resolve(resources, layout); }, "mismatch");
	}

	void TestResourcesAndCommands(ShaderFiles& files, const std::string& compute)
	{
		ComputeShaderProgramCreateInfo info;
		info.SetShader(compute);
		ComputeShaderProgram first;
		MyDevice::GetInstance().CreateComputeShaderProgram(first, info.Finalize());
		ComputeShaderProgram second;
		MyDevice::GetInstance().CreateComputeShaderProgram(second, info.Finalize());
		ShaderBindingTestProbe::TestBuffer testBuffer;
		auto& buffer = testBuffer.value;
		ShaderResources resources;
		CommandBuffer commands;
		Throws([&]() { commands.BindComputeShaderResource(resources); }, "before shader resources");
		commands.BindComputeProgram(first);
		Throws([&]() { commands.BindComputeShaderResource(resources); }, "Missing shader resource");
		resources.SetBuffer("unknown", buffer);
		Throws([&]() { commands.BindComputeShaderResource(resources); }, "Unknown shader resource");
		resources.Clear();
		auto unrelatedView = MakeShaderBindingTestView(5, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT);
		resources.SetImage("data", unrelatedView);
		Throws([&]() { commands.BindComputeShaderResource(resources); }, "mismatch");
		resources.Clear();
		resources.SetBuffer("data", buffer, 0, 16, 1);
		Throws([&]() { commands.BindComputeShaderResource(resources); }, "out of range");
		resources.Clear();
		resources.SetBuffer("data", buffer, 0, 16);
		commands.BindComputeShaderResource(resources);
		resources.SetBuffer("data", buffer, 16, 16);
		commands.BindComputeShaderResource(resources);
		commands.BindComputeProgram(second);
		commands.BindComputeShaderResource(resources);
		resources.SetBuffer("data", buffer, 32, 16);
		VulkanDetail::DynamicDescriptorPool allocator;
		allocator.Create();
		const auto start = mock->writes.size();
		ShaderBindingTestProbe::Prepare(commands, allocator, QueueFamilyType::COMPUTE);
		Require(
		    mock->writes.size() == start + 2 && mock->writes[start].offset == 0 && mock->writes[start + 1].offset == 16,
		    "Snapshots and content cache");
		mock->events.clear();
		mock->boundSets.clear();
		ShaderBindingTestProbe::Record(commands);
		Require(mock->events == std::vector<std::string>({"compute", "resources", "resources", "compute", "resources"}),
		    "Independent binding order");
		Require(mock->boundSets[0] != mock->boundSets[1] && mock->boundSets[1] == mock->boundSets[2],
		    "Changed snapshots need distinct live sets");
		Throws(
		    [&]() { ShaderBindingTestProbe::Prepare(commands, allocator, QueueFamilyType::TRANSFER); }, "this queue");
		PipelineLayout layout;
		ShaderProgramReflection computeReflection;
		computeReflection.Create({ReflectEntry(compute, VK_SHADER_STAGE_COMPUTE_BIT)});
		MyDevice::GetInstance().GetOrCreatePipelineLayout(layout, PipelineLayoutCreateInfo{}.SetReflection(computeReflection).Finalize());
		const std::string resourceName = "_data_";
		const auto [resourceSet, resourceBinding] = layout.GetSetBinding(std::string_view(resourceName).substr(1, 4));
		Require(resourceSet == 2 && resourceBinding == 3, "Name queries must return the reflected set and binding");
		Throws([&]() { layout.GetSetBinding(""); }, "Unknown shader resource");
		Throws([&]() { layout.GetSetBinding("missing"); }, "Unknown shader resource");
		ShaderBindingTestProbe::Ambiguous(layout, "data");
		Throws([&]() { layout.GetSetBinding("data"); }, "Ambiguous shader resource");
		Throws([&]() { ShaderBindingTestProbe::Resolve(resources, layout); }, "Ambiguous shader resource");
		layout = {};
		Require(layout.GetVkPipelineLayout() == VK_NULL_HANDLE && layout.GetVkDescriptorBindings().empty() &&
		    layout.GetVkPushConstantRanges().empty(), "Clearing a layout must clear both Vulkan and resource layout data");
		Throws([&]() { layout.GetSetBinding("data"); }, "Unknown shader resource");
		DescriptorSetLayoutCreateInfo manualBindings;
		manualBindings.SetBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT, 2);
		DescriptorSetLayout manualSet;
		MyDevice::GetInstance().GetOrCreateDescriptorSetLayout(manualSet, manualBindings);
		PipelineLayoutCreateInfo manualInfo;
		manualInfo.AddDescriptorSetLayout(manualBindings).AddPushConstantRange(VK_SHADER_STAGE_COMPUTE_BIT, 16, 16);
		MyDevice::GetInstance().GetOrCreatePipelineLayout(layout, manualInfo.Finalize());
		Require(layout.GetVkPipelineLayout() != VK_NULL_HANDLE &&
		    layout.GetDescriptorSetLayout(0).GetVkDescriptorSetLayout() == manualSet.GetVkDescriptorSetLayout() &&
		    layout.GetVkDescriptorBindings().size() == 1 &&
		    layout.GetVkDescriptorBindings()[0].at(4).descriptorCount == 2 &&
		    layout.GetVkPushConstantRanges().size() == 1 && layout.GetVkPushConstantRanges()[0].offset == 16,
		    "Manual creation must retain layout data without stale reflected names");
		Throws([&]() { layout.GetSetBinding("data"); }, "Unknown shader resource");
		Throws([&]() { MyDevice::GetInstance().GetOrCreatePipelineLayout(layout, PipelineLayoutCreateInfo{}.SetReflection(computeReflection).Finalize()); }, "already created");
		layout = {};
		MyDevice::GetInstance().GetOrCreatePipelineLayout(layout, PipelineLayoutCreateInfo{}.SetReflection(computeReflection).Finalize());
		Require(layout.GetSetBinding("data") == std::make_pair(2u, 3u) &&
		    layout.GetVkDescriptorBindings().size() == 3 && layout.GetVkPushConstantRanges().empty(),
		    "Reflection creation must replace manual layout data after clearing");
		const auto arrayShader = files.Compile("array", shaderc_compute_shader, R"(#version 450
layout(local_size_x=1) in;
layout(set=0,binding=0) buffer Data { uint value; } data[2];
void main() { data[0].value = data[1].value; })");
		PipelineLayout arrays;
		ShaderProgramReflection arrayReflection;
		arrayReflection.Create({ReflectEntry(arrayShader, VK_SHADER_STAGE_COMPUTE_BIT)});
		MyDevice::GetInstance().GetOrCreatePipelineLayout(arrays, PipelineLayoutCreateInfo{}.SetReflection(arrayReflection).Finalize());
		resources.Clear();
		resources.SetBuffer("data", buffer, 0, 16);
		Throws([&]() { ShaderBindingTestProbe::Resolve(resources, arrays); }, "Missing shader resource");
		resources.SetBuffer("data", buffer, 16, 16, 1);
		resources.SetBuffer("data", buffer, 64, 16, 0);
		const auto resolved = ShaderBindingTestProbe::Resolve(resources, arrays);
		Require(ShaderBindingTestProbe::Offset(resolved[0], 0) == 64 &&
		            ShaderBindingTestProbe::Offset(resolved[0], 0, 1) == 16,
		    "Fixed arrays and repeated settings");
		resources.Clear();
		resources.SetBuffer("data", buffer, 1024, 4);
		Throws([&]() { commands.BindComputeShaderResource(resources); }, "out of bounds");
		resources.SetBuffer("data", buffer, 1000, 64);
		Throws([&]() { commands.BindComputeShaderResource(resources); }, "out of bounds");
		ComputeShaderProgramCreateInfo wrongEntry;
		wrongEntry.SetShader(MultiCompute(files));
		ComputeShaderProgram invalidEntry;
		Throws([&]() { MyDevice::GetInstance().CreateComputeShaderProgram(invalidEntry, wrongEntry.Finalize()); }, "multiple entries for stage");
		const auto emptyShader =
		    files.Compile("empty", shaderc_compute_shader, "#version 450\nlayout(local_size_x=1) in; void main(){}");
		ComputeShaderProgramCreateInfo emptyInfo;
		emptyInfo.SetShader(emptyShader);
		ComputeShaderProgram emptyProgram;
		MyDevice::GetInstance().CreateComputeShaderProgram(emptyProgram, emptyInfo.Finalize());
		CommandBuffer emptyCommands;
		emptyCommands.BindComputeProgram(emptyProgram);
		resources.Clear();
		emptyCommands.BindComputeShaderResource(resources);
		ShaderBindingTestProbe::Prepare(emptyCommands, allocator, QueueFamilyType::COMPUTE);
		ShaderBindingTestProbe::Record(emptyCommands);
		ComputeShaderProgramCreateInfo retry;
		retry.SetShader(files.Compile("retry_compute", shaderc_compute_shader,
		    "#version 450\nlayout(local_size_x=2) in; void main(){}"));
		mock->failShader = true;
		ComputeShaderProgram failed;
		Throws([&]() { MyDevice::GetInstance().CreateComputeShaderProgram(failed, retry.Finalize()); }, "Failed to create shader module");
		Require(failed.GetLayout().GetVkPipelineLayout() == VK_NULL_HANDLE,
		    "Shader creation failure must clean program");
		mock->failShader = false;
		MyDevice::GetInstance().CreateComputeShaderProgram(failed, retry.Finalize());
		CommandBuffer large;
		resources.Clear();
		resources.SetBuffer("data", buffer, 0, 16);
		large.BindComputeProgram(first);
		large.BindComputeShaderResource(resources);
		for (uint32_t i = 0; i < 300; ++i)
			large.AppendCommand([](VkCommandBuffer) { mock->events.push_back("draw"); });
		ShaderBindingTestProbe::FrameLifecycle(std::move(large));
	}
} // namespace

namespace
{
	uint32_t validationErrors = 0;
	auto VKAPI_CALL ValidationMessage(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
	    const VkDebugUtilsMessengerCallbackDataEXT* data, void*) -> VkBool32
	{
		if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
		{
			++validationErrors;
			std::cerr << "Vulkan validation: " << data->pMessage << '\n';
		}
		return VK_FALSE;
	}
	class GpuDevice
	{
	private:
		VkInstance m_instance = VK_NULL_HANDLE;
		VkDevice m_device = VK_NULL_HANDLE;
		VkDebugUtilsMessengerEXT m_debug = VK_NULL_HANDLE;
		bool m_attached = false;

	public:
		VkPhysicalDevice physical = VK_NULL_HANDLE;
		bool rayTracing = false;
		explicit GpuDevice(bool preferSeparateComputeFamily = false)
		{
			VK_CHECK(volkInitialize(), "Shader GPU tests require a Vulkan loader and a Vulkan 1.3 driver");
			uint32_t count = 0;
			VK_CHECK(vkEnumerateInstanceLayerProperties(&count, nullptr));
			std::vector<VkLayerProperties> layers(count);
			VK_CHECK(vkEnumerateInstanceLayerProperties(&count, layers.data()));
			const bool validation = std::any_of(layers.begin(), layers.end(),
			    [](const auto& layer) -> bool
			    { return std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0; });
			const char* layerName = "VK_LAYER_KHRONOS_validation";
			const char* extension = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
			VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
			app.apiVersion = VK_API_VERSION_1_3;
			VkDebugUtilsMessengerCreateInfoEXT debug{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
			debug.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
			debug.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
			                    VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
			                    VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
			debug.pfnUserCallback = ValidationMessage;
			VkInstanceCreateInfo instance{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
			instance.pApplicationInfo = &app;
			if (validation)
			{
				instance.enabledLayerCount = 1;
				instance.ppEnabledLayerNames = &layerName;
				instance.enabledExtensionCount = 1;
				instance.ppEnabledExtensionNames = &extension;
				instance.pNext = &debug;
			}
			VK_CHECK(vkCreateInstance(&instance, nullptr, &m_instance),
			    "Shader GPU tests could not create a Vulkan 1.3 instance. Check the driver and validation layer installation");
			volkLoadInstance(m_instance);
			if (validation)
				VK_CHECK(vkCreateDebugUtilsMessengerEXT(m_instance, &debug, nullptr, &m_debug));
			VK_CHECK(vkEnumeratePhysicalDevices(m_instance, &count, nullptr));
			std::vector<VkPhysicalDevice> devices(count);
			VK_CHECK(vkEnumeratePhysicalDevices(m_instance, &count, devices.data()));
			uint32_t graphicsFamily = UINT32_MAX;
			uint32_t computeFamily = UINT32_MAX;
			for (const auto candidate : devices)
			{
				VkPhysicalDeviceProperties properties;
				vkGetPhysicalDeviceProperties(candidate, &properties);
				if (properties.apiVersion < VK_API_VERSION_1_3)
					continue;
				vkGetPhysicalDeviceQueueFamilyProperties(candidate, &count, nullptr);
				std::vector<VkQueueFamilyProperties> families(count);
				vkGetPhysicalDeviceQueueFamilyProperties(candidate, &count, families.data());
				for (uint32_t i = 0; i < count; ++i)
					if ((families[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
					    (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))
					{
						physical = candidate;
						graphicsFamily = computeFamily = i;
						break;
					}
				if (physical != VK_NULL_HANDLE)
				{
					if (preferSeparateComputeFamily)
						for (uint32_t i = 0; i < count; ++i)
							if (i != graphicsFamily && (families[i].queueFlags & VK_QUEUE_COMPUTE_BIT))
							{
								computeFamily = i;
								break;
							}
					break;
				}
			}
			Require(physical != VK_NULL_HANDLE, "GPU tests require Vulkan 1.3 graphics/compute device");
			const float priority = 1;
			std::array<VkDeviceQueueCreateInfo, 2> queues{};
			queues[0] = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, graphicsFamily, 1, &priority};
			queues[1] = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, computeFamily, 1, &priority};
			VkPhysicalDeviceVulkan13Features features13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
			features13.synchronization2 = VK_TRUE;
			VkPhysicalDeviceVulkan12Features features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
			features12.bufferDeviceAddress = VK_TRUE;
			features12.pNext = &features13;
			const std::vector<const char*> rayExtensions = {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
			    VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
			VK_CHECK(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr));
			std::vector<VkExtensionProperties> extensions(count);
			VK_CHECK(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data()));
			rayTracing = std::all_of(rayExtensions.begin(), rayExtensions.end(), [&](const char* name) -> bool
			{
				return std::any_of(extensions.begin(), extensions.end(), [&](const auto& extension) -> bool
				    { return std::strcmp(name, extension.extensionName) == 0; });
			});
			VkPhysicalDeviceRayTracingPipelineFeaturesKHR rayFeatures{
			    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
			VkPhysicalDeviceAccelerationStructureFeaturesKHR accelerationFeatures{
			    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
			if (rayTracing)
			{
				VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
				query.pNext = &rayFeatures;
				rayFeatures.pNext = &accelerationFeatures;
				vkGetPhysicalDeviceFeatures2(physical, &query);
				rayTracing = rayFeatures.rayTracingPipeline && accelerationFeatures.accelerationStructure;
			}
			if (rayTracing)
			{
				rayFeatures = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
				rayFeatures.rayTracingPipeline = VK_TRUE;
				rayFeatures.pNext = &accelerationFeatures;
				accelerationFeatures = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
				accelerationFeatures.accelerationStructure = VK_TRUE;
				features13.pNext = &rayFeatures;
			}
			VkDeviceCreateInfo device{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
			device.queueCreateInfoCount = graphicsFamily == computeFamily ? 1u : 2u;
			device.pQueueCreateInfos = queues.data();
			device.pNext = &features12;
			if (rayTracing)
			{
				device.enabledExtensionCount = static_cast<uint32_t>(rayExtensions.size());
				device.ppEnabledExtensionNames = rayExtensions.data();
			}
			VK_CHECK(vkCreateDevice(physical, &device, nullptr, &m_device),
			    "Shader GPU tests require a Vulkan 1.3 graphics/compute device with synchronization2 and bufferDeviceAddress");
			volkLoadDevice(m_device);
			VkQueue graphicsQueue, computeQueue;
			vkGetDeviceQueue(m_device, graphicsFamily, 0, &graphicsQueue);
			vkGetDeviceQueue(m_device, computeFamily, 0, &computeQueue);
			ShaderBindingTestProbe::StartGpu(m_instance, physical, m_device,
			    graphicsQueue, graphicsFamily, computeQueue, computeFamily, rayTracing);
			m_attached = true;
			VkPhysicalDeviceProperties properties;
			vkGetPhysicalDeviceProperties(physical, &properties);
			std::cout << "GPU smoke device: " << properties.deviceName
			          << (validation ? " (validation enabled)\n" : "\n");
		}
		~GpuDevice()
		{
			if (m_device)
				vkDeviceWaitIdle(m_device);
			if (m_attached)
				ShaderBindingTestProbe::StopGpu();
			if (m_device)
				vkDestroyDevice(m_device, nullptr);
			if (m_debug)
				vkDestroyDebugUtilsMessengerEXT(m_instance, m_debug, nullptr);
			if (m_instance)
				vkDestroyInstance(m_instance, nullptr);
		}
	};
	void ShaderBarrier(VkCommandBuffer buffer, VkPipelineStageFlags destination = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
	    VkAccessFlags access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT)
	{
		VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
		barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
		barrier.dstAccessMask = access;
		vkCmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, destination, 0,
		    1, &barrier, 0, nullptr, 0, nullptr);
	}

#if MY_VULKAN_ENABLE_RENDER_GRAPH
	void TestGpuRenderGraphFrames(ShaderFiles& files)
	{
		const auto& device = MyDevice::GetInstance();
		const auto graphicsFamily = device.GetQueueFamilyIndexOfType(QueueFamilyType::GRAPHICS);
		const auto computeFamily = device.GetQueueFamilyIndexOfType(QueueFamilyType::COMPUTE);
		const bool aliasesQueue = device.GetQueueOfType(QueueFamilyType::GRAPHICS) ==
		    device.GetQueueOfType(QueueFamilyType::COMPUTE);

		const auto writeShader = files.Compile("gpu_render_graph_write", shaderc_compute_shader, R"(#version 450
layout(local_size_x=1) in;
layout(set=0,binding=0) writeonly buffer Scratch { uint value; } scratch;
layout(push_constant) uniform Seed { uint value; } seed;
void main() { scratch.value = seed.value; })");
		const auto copyShader = files.Compile("gpu_render_graph_copy", shaderc_compute_shader, R"(#version 450
layout(local_size_x=1) in;
layout(set=0,binding=0) readonly buffer Scratch { uint value; } scratch;
layout(set=0,binding=1) writeonly buffer Result { uint value; } result;
void main() { result.value = scratch.value + 1u; })");
		ComputeShaderProgram writer, reader;
		ComputeShaderProgramCreateInfo writerInfo, readerInfo;
		writerInfo.SetShader(writeShader);
		readerInfo.SetShader(copyShader);
		MyDevice::GetInstance().CreateComputeShaderProgram(writer, writerInfo.Finalize());
		MyDevice::GetInstance().CreateComputeShaderProgram(reader, readerInfo.Finalize());

		auto snapshot = []
		{
			RenderGraph graph;
			RenderGraph::BufferInfo scratch;
			scratch.SetSize(sizeof(uint32_t));
			scratch.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
			graph.AddBuffer("scratch", scratch);
			RenderGraph::BufferInfo output;
			output.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
			graph.AddBuffer("output", output);

			RenderGraph::ComputePassInfo write;
			write.AddDescriptorStorageBuffer("scratch", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, RenderGraph::AccessMode::Write);
			graph.AddPass("write", write);
			// The fixture's graphics queue also supports compute dispatch outside a render pass.
			RenderGraph::GraphicsPassInfo copy;
			copy.AddDescriptorStorageBuffer("scratch", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, RenderGraph::AccessMode::Read);
			copy.AddDescriptorStorageBuffer("output", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, RenderGraph::AccessMode::Write);
			graph.AddPass("copy", copy);
			return graph.Build();
		}();

		struct Frame
		{
			Buffer output;
			HostFence graphicsFence, computeFence;
			VkBuffer scratch = VK_NULL_HANDLE;
			RenderGraphInstance instance;
			DeviceContext context{1};

			explicit Frame(const RenderGraph::BuildSnapshot& snapshot) : instance(snapshot)
			{
				BufferCreateInfo info;
				info.SetBufferSize(sizeof(uint32_t)).SetBufferUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
				    .CustomizeMemoryProperty(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
				output.Create(info);
				const uint32_t initial = 0;
				Buffer::UploadToDeviceInline(output, 0, &initial, sizeof(initial));
			}
		};
		Frame first(snapshot), second(snapshot);
		const auto scratchHandle = snapshot->GetBufferHandle("scratch");
		const auto outputHandle = snapshot->GetBufferHandle("output");
		snapshot.reset();
		const auto submitFrame = [&](Frame& frame, uint32_t seed)
		{
			RenderGraphInstance::ExecuteInfo execute;
			execute.SetDeviceContext(frame.context);
			execute.SetGraphicsCompletionFence(frame.graphicsFence);
			execute.SetComputeCompletionFence(frame.computeFence);
			execute.SetUpExternalBuffer("output", {.pBuffer = &frame.output,
			    .enteringStage = VK_PIPELINE_STAGE_2_HOST_BIT, .enteringAccess = VK_ACCESS_2_HOST_WRITE_BIT,
			    .leavingStage = VK_PIPELINE_STAGE_2_HOST_BIT, .leavingAccess = VK_ACCESS_2_HOST_READ_BIT});

			RenderGraphInstance::PassInfo write;
			write.SetProcess([&, seed](RenderGraphInstance::ExecutionContext& context)
			{
				const Buffer& scratch = *context.ResolveBuffer(scratchHandle);
				frame.scratch = scratch.GetVkBuffer();
				context.RecordCommands([&](CommandBuffer& commands)
				{
					ShaderResources resources;
					resources.SetBuffer("scratch", scratch, 0, sizeof(seed));
					commands.BindComputeProgram(writer);
					commands.BindComputeShaderResource(resources);
					commands.PushConstants(writer.GetLayout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(seed), &seed);
					commands.Dispatch(1);
				});
			});
			execute.SetUpPass("write", write);

			RenderGraphInstance::PassInfo copy;
			copy.SetProcess([&](RenderGraphInstance::ExecutionContext& context)
			{
				const Buffer& scratch = *context.ResolveBuffer(scratchHandle);
				const Buffer& output = *context.ResolveBuffer(outputHandle);
				context.RecordCommands([&](CommandBuffer& commands)
				{
					ShaderResources resources;
					resources.SetBuffer("scratch", scratch, 0, sizeof(uint32_t));
					resources.SetBuffer("result", output, 0, sizeof(uint32_t));
					commands.BindComputeProgram(reader);
					commands.BindComputeShaderResource(resources);
					commands.Dispatch(1);
				});
			});
			execute.SetUpPass("copy", copy);
			frame.context.StartFrame();
			frame.instance.Execute(execute);
			frame.context.EndFrame();
		};

		submitFrame(first, 17);
		submitFrame(second, 43);
		Require(first.computeFence.HasUnconsumedSubmission() && first.graphicsFence.HasUnconsumedSubmission() &&
		        second.computeFence.HasUnconsumedSubmission() && second.graphicsFence.HasUnconsumedSubmission(),
		    "Both RenderGraph frames must submit before either frame's completion is consumed");
		Throws([&] { (void)second.context.Poll(first.computeFence); }, "another submission manager");
		Throws([&] { first.context.Wait(second.graphicsFence); }, "another submission manager");
		Require(first.scratch && second.scratch && first.scratch != second.scratch,
		    "Instances sharing a snapshot must own distinct scratch buffers");

		const auto readFrame = [](Frame& frame) -> uint32_t
		{
			frame.context.Wait(frame.graphicsFence);
			frame.context.Wait(frame.computeFence);
			uint32_t value = 0;
			Buffer::DownloadFromDeviceInline(frame.output, 0, &value, sizeof(value));
			return value;
		};
		Require(readFrame(second) == 44 && readFrame(first) == 18,
		    "Independent RenderGraph frames must publish their own scratch results to their own output bindings");
		std::cout << "GPU RenderGraph shared snapshot: both frames submitted before either completion was consumed, "
		          << "graphics family " << graphicsFamily << ", compute family " << computeFamily
		          << (aliasesQueue ? " (one native queue)," : " (distinct native queues),")
		          << " readbacks 18 and 44 passed.\n";
	}
#endif

	void TestGpuCompute(ShaderFiles& files)
	{
		const auto shader = MultiCompute(files, false);
		ComputeShaderProgramCreateInfo info;
		info.SetShader(shader);
		ComputeShaderProgram program;
		MyDevice::GetInstance().CreateComputeShaderProgram(program, info.Finalize());
		ComputeShaderProgram second;
		MyDevice::GetInstance().CreateComputeShaderProgram(second, info.Finalize());
		BufferCreateInfo bufferInfo;
		bufferInfo.Reset()
		    .SetBufferSize(256)
		    .SetBufferUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
		    .CustomizeMemoryProperty(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
		Buffer firstBuffer;
		firstBuffer.Create(bufferInfo);
		Buffer secondBuffer;
		secondBuffer.Create(bufferInfo);
		uint32_t initial = 1;
		Buffer::UploadToDeviceInline(firstBuffer, 0, &initial, sizeof(initial));
		initial = 5;
		Buffer::UploadToDeviceInline(secondBuffer, 0, &initial, sizeof(initial));
		std::function<void(VkCommandBuffer)> dispatch([](VkCommandBuffer buffer) { vkCmdDispatch(buffer, 1, 1, 1); });
		std::function<void(VkCommandBuffer)> barrier([](VkCommandBuffer buffer) { ShaderBarrier(buffer); });
		std::function<void(VkCommandBuffer)> host(
		    [](VkCommandBuffer buffer) { ShaderBarrier(buffer, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT); });
		DeviceContext context(2);
		for (uint32_t frame = 0; frame < 5; ++frame)
		{
			CommandBuffer commands;
			commands.AppendCommand(barrier);
			ShaderResources resources;
			resources.SetBuffer("data", firstBuffer, 0, 4);
			commands.BindComputeProgram(program);
			commands.BindComputeShaderResource(resources);
			commands.AppendCommand(dispatch);
			commands.AppendCommand(barrier);
			resources.SetBuffer("data", secondBuffer, 0, 4);
			commands.BindComputeShaderResource(resources);
			commands.AppendCommand(dispatch);
			commands.AppendCommand(barrier);
			commands.BindComputeProgram(second);
			resources.SetBuffer("data", firstBuffer, 0, 4);
			commands.BindComputeShaderResource(resources);
			commands.AppendCommand(dispatch);
			commands.AppendCommand(host);
			resources.Clear(); // All three queued snapshots must remain intact.
			std::vector<CommandBuffer> buffers;
			buffers.push_back(std::move(commands));
			context.StartFrame();
			context.CommitCommandsToQueue(QueueFamilyType::COMPUTE, std::move(buffers));
			context.SubmitQueue(QueueFamilyType::COMPUTE, {});
			context.EndFrame();
		}
		MyDevice::GetInstance().WaitIdle();
		uint32_t result = 0;
		Buffer::DownloadFromDeviceInline(firstBuffer, 0, &result, sizeof(result));
		Require(result == 11, "GPU compute first-buffer snapshots/program switches");
		Buffer::DownloadFromDeviceInline(secondBuffer, 0, &result, sizeof(result));
		Require(result == 10, "GPU compute independent resource rebinding");
	}

	void TestGpuRayTracing(ShaderFiles& files)
	{
		const auto raygenFile = files.Compile("gpu_raygen_sbt", shaderc_raygen_shader, R"(#version 460
#extension GL_EXT_ray_tracing : require
layout(set=2,binding=3) buffer Data { uint value; } data;
layout(push_constant) uniform Push { uint increment; } pc;
layout(shaderRecordEXT, std430) buffer Record { uint value; } recordData;
void main() { data.value += pc.increment + recordData.value; }
)");
		RayTracingShaderProgramCreateInfo builder;
		builder.AddRayGenerationShaderGroup("main", raygenFile);
		RayTracingShaderProgram program;
		MyDevice::GetInstance().CreateRayTracingShaderProgram(program, builder.Finalize());
		auto groupSet = program.GetShaderGroupSet();
		ShaderBindingTableCreateInfo sbtInfo;
		sbtInfo.SetShaderGroupSet(groupSet)
		    .SetTableCapacity(ShaderTableType::RayGeneration, 2, sizeof(uint32_t))
		    .SetTableCapacity(ShaderTableType::Miss, 1, 0);
		groupSet.Reset();
		ShaderBindingTable sbt;
		sbt.Create(sbtInfo);
		const uint32_t firstRecord = 1;
		const uint32_t secondRecord = 2;
		sbt.SetShaderTableBinding(ShaderTableType::RayGeneration, 0, "main", firstRecord)
		    .SetShaderTableBinding(ShaderTableType::RayGeneration, 1, "main", secondRecord);
		sbt.Commit();
		const auto raygenRegion = sbt.GetShaderTableRegion(ShaderTableType::RayGeneration);
		const auto secondRaygenRegion = sbt.GetShaderTableRegion(ShaderTableType::RayGeneration, 1);
		Require(secondRaygenRegion.deviceAddress == raygenRegion.deviceAddress + raygenRegion.stride &&
		    raygenRegion.size == raygenRegion.stride && secondRaygenRegion.size == secondRaygenRegion.stride,
		    "Raygen offsets must select one aligned record");
		const auto emptyHitRegion = sbt.GetShaderTableRegion(ShaderTableType::Hit);
		Require(emptyHitRegion.deviceAddress == 0 && emptyHitRegion.stride == 0 && emptyHitRegion.size == 0,
		    "Unconfigured shader table regions must be empty");
		Throws([&]() { sbt.GetShaderTableRegion(ShaderTableType::RayGeneration, 2); }, "out of range");
		Throws([&]() { sbt.GetShaderTableRegion(ShaderTableType::Miss, 1); }, "only supported for ray generation");
		std::array<uint8_t, sizeof(uint32_t) + 1> oversizedPayload{};
		Throws([&]()
		    { sbt.SetShaderTableBinding(ShaderTableType::RayGeneration, 0, "main", oversizedPayload.data(), oversizedPayload.size()); },
		    "configured capacity");
		Throws([&]() { sbt.SetShaderTableBinding(ShaderTableType::RayGeneration, 2, "main"); }, "index out of range");
		const auto initialAddress = raygenRegion.deviceAddress;
		const auto initialStride = raygenRegion.stride;
		const VkStridedDeviceAddressRegionKHR empty{};
		const auto computeFile = files.Compile("gpu_ray_compute", shaderc_compute_shader, computeSource);
		ComputeShaderProgramCreateInfo computeInfo;
		computeInfo.SetShader(computeFile);
		ComputeShaderProgram compute;
		MyDevice::GetInstance().CreateComputeShaderProgram(compute, computeInfo.Finalize());
		BufferCreateInfo bufferInfo;
		bufferInfo.Reset().SetBufferSize(4).SetBufferUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
		    .CustomizeMemoryProperty(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
		Buffer first;
		Buffer second;
		first.Create(bufferInfo);
		second.Create(bufferInfo);
		uint32_t initial = 1;
		Buffer::UploadToDeviceInline(first, 0, &initial, sizeof(initial));
		initial = 5;
		Buffer::UploadToDeviceInline(second, 0, &initial, sizeof(initial));
		std::function<void(VkCommandBuffer)> barrier([](VkCommandBuffer command)
		{
			VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
			memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
			memory.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
			vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
			    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			    0, 1, &memory, 0, nullptr, 0, nullptr);
		});
		std::function<void(VkCommandBuffer)> dispatch([](VkCommandBuffer command) { vkCmdDispatch(command, 1, 1, 1); });
		std::function<void(VkCommandBuffer)> push([&](VkCommandBuffer command)
		{
			const uint32_t increment = 7;
			vkCmdPushConstants(command, program.GetLayout().GetVkPipelineLayout(),
			    VK_SHADER_STAGE_RAYGEN_BIT_KHR, 0, sizeof(increment), &increment);
		});
		std::function<void(VkCommandBuffer)> trace([&](VkCommandBuffer command)
		    { vkCmdTraceRaysKHR(command, &raygenRegion, &empty, &empty, &empty, 1, 1, 1); });
		std::function<void(VkCommandBuffer)> traceSecond([&](VkCommandBuffer command)
		    { vkCmdTraceRaysKHR(command, &secondRaygenRegion, &empty, &empty, &empty, 1, 1, 1); });
		std::function<void(VkCommandBuffer)> host([](VkCommandBuffer command)
		{
			VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
			memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
			memory.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
			vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_HOST_BIT,
			    0, 1, &memory, 0, nullptr, 0, nullptr);
		});
		DeviceContext context(2);
		for (uint32_t frame = 0; frame < 5; ++frame)
		{
			CommandBuffer commands;
			commands.AppendCommand(barrier);
			commands.BindComputeProgram(compute);
			commands.BindRayTracingProgram(program);
			ShaderResources resources;
			resources.SetBuffer("data", first, 0, 4);
			commands.BindComputeShaderResource(resources);
			commands.BindRayTracingShaderResource(resources);
			commands.AppendCommand(push);
			commands.AppendCommand(dispatch);
			commands.AppendCommand(barrier);
			commands.AppendCommand(trace);
			commands.AppendCommand(barrier);
			resources.SetBuffer("data", second, 0, 4);
			commands.BindRayTracingShaderResource(resources);
			commands.AppendCommand(traceSecond);
			commands.AppendCommand(host);
			resources.Clear();
			std::vector<CommandBuffer> buffers;
			buffers.push_back(std::move(commands));
			context.StartFrame();
			context.CommitCommandsToQueue(QueueFamilyType::COMPUTE, std::move(buffers));
			context.SubmitQueue(QueueFamilyType::COMPUTE, {});
			context.EndFrame();
		}
		MyDevice::GetInstance().WaitIdle();
		uint32_t result = 0;
		Buffer::DownloadFromDeviceInline(first, 0, &result, sizeof(result));
		Require(result == 46, "GPU raygen record payload must upload and select correctly");
		Buffer::DownloadFromDeviceInline(second, 0, &result, sizeof(result));
		Require(result == 50, "GPU raygen offset must select the second record");
		const uint32_t updatedRecord = 3;
		sbt.SetShaderTableBinding(ShaderTableType::RayGeneration, 1, "main", updatedRecord);
		sbt.Commit();
		const auto updatedRaygenRegion = sbt.GetShaderTableRegion(ShaderTableType::RayGeneration, 1);
		Require(updatedRaygenRegion.deviceAddress == initialAddress + initialStride &&
		    updatedRaygenRegion.stride == initialStride,
		    "Committing record updates must preserve the fixed SBT allocation");
		std::cout << "GPU ray tracing readback and interleaved compute over five frames passed.\n";
	}

	void TestGpuGraphics(ShaderFiles& files)
	{
		const auto vertex = files.Compile("gpu_vertex", shaderc_vertex_shader, R"(#version 450
const vec2 p[6] = vec2[](vec2(-1,-1),vec2(3,-1),vec2(-1,3),vec2(-1,-1),vec2(-1,3),vec2(3,-1));
void main() { gl_Position=vec4(p[gl_VertexIndex],0.5,1); })");
		const auto fragment = files.Compile("gpu_fragment", shaderc_fragment_shader,
		    "#version 450\nlayout(location=0) out vec4 color; void main(){color=vec4(1,0.25,0.5,1);}");
		GraphicsShaderProgramCreateInfo info;
		info.AddVertexShader(vertex)
		    .AddFragmentShader(fragment);
		info.SetDefaultColorAttachment(0, VK_FORMAT_R8G8B8A8_UNORM).SetDefaultDepthAttachment(VK_FORMAT_D32_SFLOAT);
		GraphicsShaderProgram program;
		MyDevice::GetInstance().CreateGraphicsShaderProgram(program, info.Finalize());
		const auto& pass = program.GetDefaultRenderPassDesc();
		ImageCreateInfo colorInfo;
		colorInfo.SetUsage(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
		colorInfo.CustomizeSize2D(16, 16);
		colorInfo.CustomizeFormat(VK_FORMAT_R8G8B8A8_UNORM);
		Image color;
		color.Create(colorInfo);
		ImageCreateInfo depthInfo;
		depthInfo.SetUsage(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
		depthInfo.CustomizeSize2D(16, 16);
		depthInfo.CustomizeFormat(VK_FORMAT_D32_SFLOAT);
		Image depth;
		depth.Create(depthInfo);
		const auto colorView = color.View();
		const auto depthView = depth.View();
		FramebufferDesc framebuffer;
		framebuffer.SetImageView("color", colorView);
		framebuffer.SetImageView("__depth", depthView);
		BufferCreateInfo readInfo;
		readInfo.Reset()
		    .SetBufferSize(16 * 16 * 4)
		    .SetBufferUsage(VK_BUFFER_USAGE_TRANSFER_DST_BIT)
		    .CustomizeMemoryProperty(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
		Buffer readback;
		readback.Create(readInfo);
		std::function<void(VkCommandBuffer)> draw(
		    [](VkCommandBuffer buffer)
		    {
			    VkViewport viewport{0, 0, 16, 16, 0, 1};
			    VkRect2D scissor{{0, 0}, {16, 16}};
			    vkCmdSetViewport(buffer, 0, 1, &viewport);
			    vkCmdSetScissor(buffer, 0, 1, &scissor);
			    vkCmdDraw(buffer, 6, 1, 0, 0);
		    });
		std::function<void(VkCommandBuffer)> copy(
		    [&](VkCommandBuffer buffer)
		    {
			    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
			    barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
			    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
			    barrier.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
			    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
			    barrier.image = color.GetVkImage();
			    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
			    vkCmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
			        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
			    VkBufferImageCopy region{};
			    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
			    region.imageExtent = {16, 16, 1};
			    vkCmdCopyImageToBuffer(buffer, color.GetVkImage(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			        readback.GetVkBuffer(), 1, &region);
			    VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
			    host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
			    host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
			    vkCmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0,
			        nullptr, 0, nullptr);
		    });
		CommandBuffer commands;
		commands.BeginRenderPass(pass, framebuffer, 0, 0, 16, 16);
		commands.BindGraphicsProgram(program);
		commands.AppendCommand(draw);
		commands.EndRenderPass();
		commands.AppendCommand(copy);
		std::vector<CommandBuffer> buffers;
		buffers.push_back(std::move(commands));
		DeviceContext context(1);
		context.ExecuteCommandsAndWait(QueueFamilyType::GRAPHICS, std::move(buffers));
		std::array<uint8_t, 4> pixel{};
		Buffer::DownloadFromDeviceInline(readback, 4 * (8 * 16 + 8), pixel.data(), pixel.size());
		Require(pixel[0] == 255 && pixel[1] >= 63 && pixel[1] <= 64 && pixel[2] >= 127 && pixel[2] <= 128 &&
		            pixel[3] == 255,
		    "GPU offscreen draw/depth/readback mismatch");
	}
} // namespace

void RunShaderBindingTests()
{
	ShaderFiles files;
	const auto vertex = files.Compile("vertex", shaderc_vertex_shader, vertexSource);
	const auto fragment = files.Compile("fragment", shaderc_fragment_shader, fragmentSource);
	const auto compute = files.Compile("compute", shaderc_compute_shader, computeSource);
	TestReflection(files, vertex, fragment, compute);
	MyTaskScheduler::GetInstance().Create();
	{
		MockVulkan vulkan;
		TestPushConstantLimits(files);
		TestResourceTypes();
		TestEntrySelection(files, vertex, fragment);
		TestGraphics(files, vertex, fragment);
		TestResourcesAndCommands(files, compute);
		TestRayEntrySelection(files, vertex);
		TestRayTracing(files, compute, vertex, fragment);
	}
	std::cout << "Shader reflection, defaults, snapshots and frame lifecycle tests passed.\n";
#if defined(_WIN32)
	char* gpu = nullptr;
	size_t length = 0;
	Require(_dupenv_s(&gpu, &length, "LEARN_VULKAN_GPU_TESTS") == 0,
	    "Could not read the shader binding smoke-test environment");
	const std::unique_ptr<char, decltype(&std::free)> owner(gpu, &std::free);
#else
	const auto* gpu = std::getenv("LEARN_VULKAN_GPU_TESTS");
#endif
	if (gpu && std::string_view(gpu) == "1")
	{
		{
			GpuDevice device;
			TestGpuCompute(files);
			TestGpuGraphics(files);
#if MY_VULKAN_ENABLE_RENDER_GRAPH
			TestGpuRenderGraphFrames(files);
#endif
			if (device.rayTracing)
				TestGpuRayTracing(files);
			else
				std::cout << "GPU ray tracing smoke skipped: required extensions/features unavailable.\n";
		}
#if MY_VULKAN_ENABLE_RENDER_GRAPH
		{
			GpuDevice device(/*preferSeparateComputeFamily=*/true);
			const auto& owner = MyDevice::GetInstance();
			if (owner.GetQueueFamilyIndexOfType(QueueFamilyType::COMPUTE) !=
			    owner.GetQueueFamilyIndexOfType(QueueFamilyType::GRAPHICS))
				TestGpuRenderGraphFrames(files);
			else
				std::cout << "GPU RenderGraph distinct-family run skipped. No separate compute family on this device.\n";
		}
#endif
		Require(validationErrors == 0, "GPU smoke tests reported Vulkan validation errors");
		std::cout << "GPU compute readback, five-frame recycling and offscreen depth draw passed.\n";
	}
	else
		std::cout << "Shader binding GPU smoke skipped. Set LEARN_VULKAN_GPU_TESTS=1 for Vulkan 1.3 graphics/compute.\n";
	MyTaskScheduler::GetInstance().Destroy();
}
