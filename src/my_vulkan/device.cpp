#include "device.h"
#include <cstdint>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>
#include <limits>
#include <utility>
#include <type_traits>
#include "image.h"
#include "resource/descriptor.h"
#include "pipeline/pipeline_layout.h"
#include "pipeline/compute_shader_program.h"
#include "pipeline/graphics_shader_program.h"
#include "pipeline/ray_tracing_shader_program.h"
#include "allocator/private/memory_allocator.h"
#include "allocator/private/descriptor_set_layout_allocator.h"
#include "allocator/private/render_target_cache.h"
#include "pipeline/private/render_target_description.h"
#include "allocator/private/pipeline_layout_allocator.h"
#include "allocator/private/pipeline_allocator.h"
#include "allocator/private/sampler_allocator.h"
#include "allocator/private/shader_module_allocator.h"
#define VOLK_IMPLEMENTATION
#include <volk.h>

std::unique_ptr<MyDevice> MyDevice::s_uptrInstance = nullptr;

struct MyDevice::InlineExecution
{
	VkDevice device = VK_NULL_HANDLE;
	VkCommandPool pool = VK_NULL_HANDLE;
	VkCommandBuffer command = VK_NULL_HANDLE;
	VkFence fence = VK_NULL_HANDLE;

	~InlineExecution()
	{
		if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, nullptr);
		if (pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, pool, nullptr);
	}
};

MyDevice::MyDevice()
{
}

MyDevice::~MyDevice()
{
	if (m_initialized) Destroy();
}

void MyDevice::_CreateSwapchain()
{
	m_swapchain.Replace(*this);
	m_window.framebufferResized = false;
}

void MyDevice::RecreateSwapchain()
{
	for (;;)
	{
		const auto [width, height] = m_window.GetFramebufferSize();
		if (width != 0 && height != 0) break;
		if (m_window.ShouldClose()) return;
		m_window.WaitEvents();
	}
	WaitIdle();
	_CreateSwapchain();
}

auto MyDevice::GetNextAvailableSwapchainImage(VkSemaphore acquireSemaphore) -> SwapchainImage*
{
	return m_swapchain.Acquire(GetVkDevice(), acquireSemaphore);
}

void MyDevice::PresentSwapchainImage(const SwapchainImage& image)
{
	m_swapchain.Present(*this, image);
}

auto MyDevice::NeedRecreateSwapchain() const -> bool
{
	return m_window.framebufferResized || m_swapchain.needRecreate;
}

void MyDevice::_DestroySwapchain() noexcept
{
	m_swapchain.Reset();
}

void MyDevice::_CreateMemoryAllocator()
{
	m_uptrMemoryAllocator = std::move(std::unique_ptr<MemoryAllocator>{ new MemoryAllocator() });
}

void MyDevice::_DestroyMemoryAllocator()
{
	m_uptrMemoryAllocator.reset();
}

auto MyDevice::GetSwapchainExtent() const -> VkExtent2D
{
	return m_swapchain.extent;
}

auto MyDevice::GetDepthFormat() const -> VkFormat
{
	return FindSupportFormat(
		{ VK_FORMAT_D32_SFLOAT, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT },
		VK_IMAGE_TILING_OPTIMAL,
		VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT
	);
}

auto MyDevice::GetSwapchainFormat() const -> VkFormat
{
	return m_swapchain.format;
}

auto MyDevice::FindSupportFormat(const std::vector<VkFormat>& candidates, VkImageTiling tilling, VkFormatFeatureFlags features) const -> VkFormat
{
	for (auto format : candidates)
	{
		VkFormatProperties props;
		vkGetPhysicalDeviceFormatProperties(GetVkPhysicalDevice(), format, &props);
		if (tilling == VK_IMAGE_TILING_LINEAR && (props.linearTilingFeatures & features) == features)
		{
			return format;
		}
		else if (tilling == VK_IMAGE_TILING_OPTIMAL && (props.optimalTilingFeatures & features) == features)
		{
			return format;
		}
	}
	throw std::runtime_error("Failed to find supported format!");
}

void MyDevice::_CreateDescriptorSetLayoutAllocator()
{
	m_uptrDescriptorSetLayoutAllocator = std::make_unique<DescriptorSetLayoutAllocator>();
	m_uptrDescriptorSetLayoutAllocator->Create(GetVkDevice());
}

void MyDevice::_DestroyDescriptorSetLayoutAllocator()
{
	if (m_uptrDescriptorSetLayoutAllocator != nullptr)
	{
		m_uptrDescriptorSetLayoutAllocator->Destroy();
		m_uptrDescriptorSetLayoutAllocator.reset();
	}
}

void MyDevice::_CreateRenderTargetCache()
{
	std::lock_guard lock(m_renderTargetCacheMutex);
	m_uptrRenderTargetCache = std::make_unique<VulkanDetail::RenderTargetCache>();
	m_uptrRenderTargetCache->Create(GetVkDevice());
}

void MyDevice::_DestroyRenderTargetCache()
{
	std::lock_guard lock(m_renderTargetCacheMutex);
	if (m_uptrRenderTargetCache != nullptr)
	{
		m_uptrRenderTargetCache->Destroy();
		m_uptrRenderTargetCache.reset();
	}
}

void MyDevice::_CreatePipelineLayoutAllocator()
{
	m_uptrPipelineLayoutAllocator = std::make_unique<PipelineLayoutAllocator>();
	m_uptrPipelineLayoutAllocator->Create(GetVkDevice());
}

void MyDevice::_DestroyPipelineLayoutAllocator()
{
	if (m_uptrPipelineLayoutAllocator != nullptr)
	{
		m_uptrPipelineLayoutAllocator->Destroy();
		m_uptrPipelineLayoutAllocator.reset();
	}
}

void MyDevice::_CreateShaderModuleAllocator()
{
    m_uptrShaderModuleAllocator = std::make_unique<VulkanDetail::ShaderModuleAllocator>();
    m_uptrShaderModuleAllocator->Create(GetVkDevice());
}
void MyDevice::_DestroyShaderModuleAllocator()
{
    m_uptrShaderModuleAllocator.reset();
}
void MyDevice::_GetOrCreateShaderModule(ShaderModule& target, const ShaderModuleCreateInfo& info)
{
    CHECK_TRUE(info.IsFinalized(), "ShaderModuleCreateInfo must be finalized before creation!");
    CHECK_TRUE(target.m_vkShaderModule == VK_NULL_HANDLE && target.m_reflector == nullptr,
        "Shader module is already created!");
    CHECK_TRUE(GetVkDevice() != VK_NULL_HANDLE, "Shader module creation requires a live device!");
    CHECK_TRUE(m_uptrShaderModuleAllocator != nullptr && m_uptrShaderModuleAllocator->IsCreated(),
        "Shader module allocator is not created!");
    CHECK_TRUE(vkCreateShaderModule != nullptr && vkDestroyShaderModule != nullptr,
        "Shader module native entrypoints are unavailable!");
    auto snapshot = info.m_finalized;
    const auto module = m_uptrShaderModuleAllocator->GetOrCreate(info.GetCode());
    target.m_reflector = std::move(snapshot);
    target.m_vkShaderModule = module;
}

void MyDevice::_CreatePipelineAllocators()
{
	m_uptrGraphicsPipelineAllocator = std::make_unique<GraphicsPipelineAllocator>();
	m_uptrGraphicsPipelineAllocator->Create(GetVkDevice());

	m_uptrComputePipelineAllocator = std::make_unique<ComputePipelineAllocator>();
	m_uptrComputePipelineAllocator->Create(GetVkDevice());

	m_uptrRayTracingPipelineAllocator = std::make_unique<RayTracingPipelineAllocator>();
	m_uptrRayTracingPipelineAllocator->Create(GetVkDevice());
}

void MyDevice::_DestroyPipelineAllocators()
{
	if (m_uptrRayTracingPipelineAllocator != nullptr)
	{
		m_uptrRayTracingPipelineAllocator->Destroy();
		m_uptrRayTracingPipelineAllocator.reset();
	}

	if (m_uptrComputePipelineAllocator != nullptr)
	{
		m_uptrComputePipelineAllocator->Destroy();
		m_uptrComputePipelineAllocator.reset();
	}

	if (m_uptrGraphicsPipelineAllocator != nullptr)
	{
		m_uptrGraphicsPipelineAllocator->Destroy();
		m_uptrGraphicsPipelineAllocator.reset();
	}
}

void MyDevice::_CreateSamplerAllocator()
{
	m_uptrSamplerAllocator = std::make_unique<SamplerAllocator>();
	m_uptrSamplerAllocator->Create();
}

void MyDevice::_DestroySamplerAllocator()
{
	if (m_uptrSamplerAllocator != nullptr)
	{
		m_uptrSamplerAllocator->Destroy();
		m_uptrSamplerAllocator.reset();
	}
}

void MyDevice::Create()
{
	if (m_initialized) return;

	CoreOwner::InitializeVolk();
	m_window.Create();
	try
	{
		m_core.Create(GetWindow());
		_CreateMemoryAllocator();
		_CreateSamplerAllocator();
		_CreateRenderTargetCache();
		_CreatePipelineLayoutAllocator();
		_CreatePipelineAllocators();
		_CreateShaderModuleAllocator();
		_CreateDescriptorSetLayoutAllocator();
		_CreateSwapchain();
		m_initialized = true;
	}
	catch (...)
	{
		// A partially initialized surface must also be released before its window.
		Destroy();
		throw;
	}
}

void MyDevice::Destroy()
{
	_DestroyInlineExecution();
	_DestroyDescriptorSetLayoutAllocator();
	_DestroySwapchain();
	_DestroyPipelineAllocators();
	_DestroyShaderModuleAllocator();
	_DestroyPipelineLayoutAllocator();
	_DestroyRenderTargetCache();
	_DestroySamplerAllocator();
	_DestroyMemoryAllocator();
	m_core.Destroy();
	m_window.Destroy();
	m_initialized = false;
}

auto MyDevice::_GetNativeQueues() const -> std::array<VkQueue, 4>
{
	return {m_core.graphicsQueue, m_core.computeQueue, m_core.transferQueue, m_core.presentQueue};
}

auto MyDevice::_AcquireQueueHostLock(VkQueue inQueue) const -> std::unique_lock<std::mutex>
{
	const auto queues = _GetNativeQueues();
	const auto first = std::find(queues.begin(), queues.end(), inQueue);
	CHECK_TRUE(inQueue != VK_NULL_HANDLE && first != queues.end(), "Queue does not belong to this Device!");
	return std::unique_lock(m_queueHostMutexes[first - queues.begin()]);
}

void MyDevice::_ExecuteInlineAndWait(std::function<void(VkCommandBuffer)> inRecord)
{
	std::lock_guard executorLock(m_inlineExecutionMutex);
	CHECK_TRUE(GetVkDevice() != VK_NULL_HANDLE && inRecord, "Inline execution requires a device and a recording callback!");
	const VkQueue queue = GetQueueOfType(QueueFamilyType::COMPUTE);
	if (!m_inlineExecution)
	{
		auto execution = std::make_unique<InlineExecution>();
		execution->device = GetVkDevice();
		VkCommandPoolCreateInfo info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
		info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
		info.queueFamilyIndex = GetQueueFamilyIndexOfType(QueueFamilyType::COMPUTE);
		execution->pool = CreateCommandPool(info);
		execution->command = AllocateCommandBuffer(execution->pool);
		execution->fence = CreateVkFence(0);
		m_inlineExecution = std::move(execution);
	}

	const auto& execution = *m_inlineExecution;
	VK_CHECK(vkResetCommandPool(execution.device, execution.pool, 0), "Failed to reset the inline command pool!");
	VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
	begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	VK_CHECK(vkBeginCommandBuffer(execution.command, &begin), "Failed to begin inline recording!");
	inRecord(execution.command);
	VK_CHECK(vkEndCommandBuffer(execution.command), "Failed to end inline recording!");

	VkCommandBufferSubmitInfo commandInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
	commandInfo.commandBuffer = execution.command;
	commandInfo.deviceMask = 1;
	VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
	submit.commandBufferInfoCount = 1;
	submit.pCommandBufferInfos = &commandInfo;
	VK_CHECK(vkResetFences(execution.device, 1, &execution.fence), "Failed to reset the inline fence!");
	VkResult submitResult;
	{
		auto queueLock = _AcquireQueueHostLock(queue);
		submitResult = vkQueueSubmit2(queue, 1, &submit, execution.fence);
	}
	// A device-lost submission can still make the command buffer pending.
	if (submitResult != VK_ERROR_DEVICE_LOST)
		VK_CHECK(submitResult, "Failed to submit inline work!");

	const VkResult wait = _WaitForFenceCompletion(execution.device, execution.fence);
	VK_CHECK(submitResult, "Device lost during inline submission!");
	VK_CHECK(wait, "Failed to wait for inline work!");
}

auto MyDevice::_WaitForFenceCompletion(VkDevice inDevice, VkFence inFence) -> VkResult
{
	const VkResult wait = vkWaitForFences(inDevice, 1, &inFence, VK_TRUE, UINT64_MAX);
	if (wait != VK_SUCCESS && wait != VK_ERROR_DEVICE_LOST)
	{
		// The submission still owns GPU access to the caller's temporaries. A failed
		// host wait can only unwind once the fence signals or the device is lost.
		VkResult status = vkGetFenceStatus(inDevice, inFence);
		bool reportedStatusError = false;
		while (status != VK_SUCCESS && status != VK_ERROR_DEVICE_LOST)
		{
			if (status != VK_NOT_READY && !reportedStatusError)
			{
				std::fprintf(stderr, "Fence status query failed (VkResult %d), waiting for completion or device loss.\n",
					static_cast<int>(status));
				reportedStatusError = true;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(1));
			status = vkGetFenceStatus(inDevice, inFence);
		}
	}
	return wait;
}

void MyDevice::_DestroyInlineExecution() noexcept
{
	m_inlineExecution.reset();
}

void MyDevice::WaitIdle() const
{
	const auto queues = _GetNativeQueues();
	std::array<std::unique_lock<std::mutex>, 4> locks;
	for (size_t index = 0; index < queues.size(); ++index)
	{
		const auto current = queues.begin() + index;
		if (*current != VK_NULL_HANDLE && std::find(queues.begin(), current, *current) == current)
			locks[index] = std::unique_lock(m_queueHostMutexes[index]);
	}
	VK_CHECK(vkDeviceWaitIdle(GetVkDevice()), "Failed to wait for device idle!");
}

auto MyDevice::GetMemoryAllocator() -> MemoryAllocator*
{
	return m_uptrMemoryAllocator.get();
}

auto MyDevice::GetOrCreateRenderPass(const RenderPassDesc& inDescription) -> VkRenderPass
{
	CHECK_TRUE(inDescription.IsFinalized(), "Render pass description must be finalized before creation!");
	return _GetOrCreateRenderPass(inDescription._GetSnapshot());
}

auto MyDevice::GetOrCreateFramebuffer(const RenderPassDesc& inRenderPass,
	const FramebufferDesc& inDescription) -> VkFramebuffer
{
	CHECK_TRUE(inRenderPass.IsFinalized(), "Render pass description must be finalized before framebuffer creation!");
	const auto snapshot = inRenderPass._GetSnapshot();
	const auto resolved = inDescription._Resolve(*snapshot.description);
	return _GetOrCreateFramebuffer(snapshot, resolved);
}

auto MyDevice::_GetOrCreateRenderPass(const VulkanDetail::RenderPassSnapshot& inSnapshot) -> VkRenderPass
{
	std::lock_guard lock(m_renderTargetCacheMutex);
	CHECK_TRUE(inSnapshot.description, "Render pass description must be finalized before creation!");
	CHECK_TRUE(GetVkDevice() != VK_NULL_HANDLE, "Render pass creation requires a live device!");
	CHECK_TRUE(m_uptrRenderTargetCache != nullptr && m_uptrRenderTargetCache->IsCreated(),
		"Render target cache is not created!");
	return m_uptrRenderTargetCache->GetOrCreateRenderPass(inSnapshot);
}

auto MyDevice::_GetOrCreateFramebuffer(const VulkanDetail::RenderPassSnapshot& inSnapshot,
	const VulkanDetail::ResolvedFramebufferDesc& inDescription) -> VkFramebuffer
{
	std::lock_guard lock(m_renderTargetCacheMutex);
	CHECK_TRUE(inSnapshot.description, "Render pass description must be finalized before framebuffer creation!");
	CHECK_TRUE(GetVkDevice() != VK_NULL_HANDLE, "Framebuffer creation requires a live device!");
	CHECK_TRUE(m_uptrRenderTargetCache != nullptr && m_uptrRenderTargetCache->IsCreated(),
		"Render target cache is not created!");
	const auto renderPass = m_uptrRenderTargetCache->GetOrCreateRenderPass(inSnapshot);
	return m_uptrRenderTargetCache->GetOrCreateFramebuffer(renderPass, inDescription);
}

void MyDevice::GetOrCreateDescriptorSetLayout(DescriptorSetLayout& outLayout,
	const DescriptorSetLayoutCreateInfo& inCreateInfo)
{
	CHECK_TRUE(outLayout.m_vkDescriptorSetLayout == VK_NULL_HANDLE, "Descriptor set layout is already created!");
	CHECK_TRUE(GetVkDevice() != VK_NULL_HANDLE, "Descriptor set layout creation requires a live device!");
	CHECK_TRUE(m_uptrDescriptorSetLayoutAllocator != nullptr, "Descriptor set layout allocator is not created!");
	auto bindings = inCreateInfo.m_descriptorBindings;
	std::vector<VkDescriptorSetLayoutBinding> sorted;
	const auto* nativeBindings = inCreateInfo.m_finalizedBindings.get();
	if (nativeBindings == nullptr)
	{
		sorted.reserve(bindings.size());
		for (const auto& [index, binding] : bindings) sorted.push_back(binding);
		std::sort(sorted.begin(), sorted.end(), [](const auto& lhs, const auto& rhs) -> bool { return lhs.binding < rhs.binding; });
		nativeBindings = &sorted;
	}
	const auto handle = m_uptrDescriptorSetLayoutAllocator->GetOrCreate(*nativeBindings);
	outLayout.m_descriptorBindings.swap(bindings);
	outLayout.m_vkDescriptorSetLayout = handle;
}

void MyDevice::GetOrCreatePipelineLayout(PipelineLayout& outLayout,
	const PipelineLayoutCreateInfo& inCreateInfo)
{
	CHECK_TRUE(inCreateInfo.IsFinalized(), "Pipeline layout create info must be finalized!");
	CHECK_TRUE(outLayout.m_vkPipelineLayout == VK_NULL_HANDLE, "Pipeline layout already created!");
	CHECK_TRUE(GetVkDevice() != VK_NULL_HANDLE, "Pipeline layout creation requires a live device!");
	CHECK_TRUE(m_uptrPipelineLayoutAllocator != nullptr && m_uptrPipelineLayoutAllocator->IsCreated(),
		"Pipeline layout allocator is not created!");
	const auto& data = *inCreateInfo.m_finalized;
	CHECK_TRUE(data.layouts.empty() || (m_uptrDescriptorSetLayoutAllocator != nullptr &&
		m_uptrDescriptorSetLayoutAllocator->IsCreated()), "Descriptor set layout allocator is not created!");
	for (const auto& range : data.pushConstants)
	{
		CHECK_TRUE(range.offset <= GetCachedPhysicalDeviceProperties().limits.maxPushConstantsSize &&
			range.size <= GetCachedPhysicalDeviceProperties().limits.maxPushConstantsSize - range.offset,
			"Push constant range exceeds device limits!");
	}

	PipelineLayout layout;
	layout.m_pushConstantRanges = data.pushConstants;
	layout.m_descriptorBindings = data.bindings;
	layout.m_nameToSetBinding = data.names;
	layout.m_ambiguousNames = data.ambiguousNames;
	layout.m_descriptorSetLayouts.resize(data.layouts.size());
	std::vector<VkDescriptorSetLayout> nativeLayouts(data.layouts.size());
	for (size_t index = 0; index < data.layouts.size(); ++index)
	{
		// Empty layouts preserve sparse set indices. Already cached children remain
		// owned by their cache if a later creation fails.
		GetOrCreateDescriptorSetLayout(layout.m_descriptorSetLayouts[index], data.layouts[index]);
		nativeLayouts[index] = layout.m_descriptorSetLayouts[index].GetVkDescriptorSetLayout();
	}
	VkPipelineLayoutCreateInfo info{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	info.setLayoutCount = static_cast<uint32_t>(nativeLayouts.size());
	info.pSetLayouts = nativeLayouts.data();
	info.pushConstantRangeCount = static_cast<uint32_t>(layout.m_pushConstantRanges.size());
	info.pPushConstantRanges = layout.m_pushConstantRanges.data();
	layout.m_vkPipelineLayout = m_uptrPipelineLayoutAllocator->GetOrCreate(info);
	outLayout = std::move(layout);
}

void MyDevice::CreateComputeShaderProgram(ComputeShaderProgram& outProgram,
	const ComputeShaderProgramCreateInfo& inCreateInfo)
{
	CHECK_TRUE(inCreateInfo.IsFinalized(), "ComputeShaderProgramCreateInfo must be finalized before creation!");
	CHECK_TRUE(outProgram.m_vkPipeline == VK_NULL_HANDLE && outProgram.m_uptrShaderModule == nullptr &&
		outProgram.GetLayout().GetVkPipelineLayout() == VK_NULL_HANDLE, "Compute shader program already created!");
	CHECK_TRUE(GetVkDevice() != VK_NULL_HANDLE, "Compute shader program creation requires a live device!");
    CHECK_TRUE(m_uptrShaderModuleAllocator != nullptr && m_uptrShaderModuleAllocator->IsCreated(),
        "Shader module allocator is not created!");
	CHECK_TRUE(m_uptrDescriptorSetLayoutAllocator != nullptr && m_uptrDescriptorSetLayoutAllocator->IsCreated(),
		"Descriptor set layout allocator is not created!");
	CHECK_TRUE(m_uptrPipelineLayoutAllocator != nullptr && m_uptrPipelineLayoutAllocator->IsCreated(),
		"Pipeline layout allocator is not created!");
	CHECK_TRUE(m_uptrComputePipelineAllocator != nullptr && m_uptrComputePipelineAllocator->IsCreated(),
		"Compute pipeline allocator is not created!");
	// Validate device limits before even creating a shader module. Finalize owns
	// the layout snapshot; the normal layout entry checks these limits again.
	for (const auto& range : inCreateInfo.m_finalized->layout.m_finalized->pushConstants)
	{
		CHECK_TRUE(range.offset <= GetCachedPhysicalDeviceProperties().limits.maxPushConstantsSize &&
			range.size <= GetCachedPhysicalDeviceProperties().limits.maxPushConstantsSize - range.offset,
			"Push constant range exceeds device limits!");
	}

	ComputeShaderProgram program;
	program._Create(inCreateInfo);
	// All potentially failing work is complete. Transfer ownership without
	// enabling public moves of a Program or releasing any cached native object.
	static_assert(std::is_nothrow_move_assignable_v<PipelineLayout>);
	static_assert(std::is_nothrow_move_assignable_v<std::unique_ptr<ShaderModule>>);
	outProgram.m_uptrShaderModule = std::move(program.m_uptrShaderModule);
	outProgram.m_pipelineLayout = std::move(program.m_pipelineLayout);
	outProgram.m_vkPipeline = std::exchange(program.m_vkPipeline, VK_NULL_HANDLE);
}

void MyDevice::CreateGraphicsShaderProgram(GraphicsShaderProgram& outProgram,
	const GraphicsShaderProgramCreateInfo& inCreateInfo)
{
	CHECK_TRUE(inCreateInfo.IsFinalized(), "GraphicsShaderProgramCreateInfo must be finalized before creation!");
	CHECK_TRUE(outProgram.m_shaderModules.empty() && outProgram.m_shaderStages.empty() &&
		outProgram.m_cachedGraphicsPipelines.empty() && outProgram.m_defaultRenderPass == nullptr &&
		outProgram.GetLayout().GetVkPipelineLayout() == VK_NULL_HANDLE,
		"Graphics shader program already created!");
	CHECK_TRUE(GetVkDevice() != VK_NULL_HANDLE, "Graphics shader program creation requires a live device!");
    CHECK_TRUE(m_uptrShaderModuleAllocator != nullptr && m_uptrShaderModuleAllocator->IsCreated(),
        "Shader module allocator is not created!");
	CHECK_TRUE(m_uptrDescriptorSetLayoutAllocator != nullptr && m_uptrDescriptorSetLayoutAllocator->IsCreated(),
		"Descriptor set layout allocator is not created!");
	CHECK_TRUE(m_uptrPipelineLayoutAllocator != nullptr && m_uptrPipelineLayoutAllocator->IsCreated(),
		"Pipeline layout allocator is not created!");
	CHECK_TRUE(m_uptrGraphicsPipelineAllocator != nullptr && m_uptrGraphicsPipelineAllocator->IsCreated(),
		"Graphics pipeline allocator is not created!");
	const auto& data = *inCreateInfo.m_finalized;
	if (data.defaultRenderPass != nullptr)
	{
		std::lock_guard lock(m_renderTargetCacheMutex);
		CHECK_TRUE(m_uptrRenderTargetCache != nullptr && m_uptrRenderTargetCache->IsCreated(),
			"Render target cache is not created!");
	}
	for (const auto& range : data.layout.m_finalized->pushConstants)
	{
		CHECK_TRUE(range.offset <= GetCachedPhysicalDeviceProperties().limits.maxPushConstantsSize &&
			range.size <= GetCachedPhysicalDeviceProperties().limits.maxPushConstantsSize - range.offset,
			"Push constant range exceeds device limits!");
	}

	GraphicsShaderProgram program;
	program._Create(inCreateInfo);
	static_assert(std::is_nothrow_move_assignable_v<PipelineLayout>);
	static_assert(std::is_nothrow_move_assignable_v<std::vector<std::unique_ptr<ShaderModule>>>);
	static_assert(std::is_nothrow_move_assignable_v<std::vector<VkPipelineShaderStageCreateInfo>>);
	static_assert(std::is_nothrow_move_assignable_v<decltype(program.m_cachedGraphicsPipelines)>);
	static_assert(std::is_nothrow_move_assignable_v<decltype(program.m_defaultRenderPass)>);
	static_assert(std::is_nothrow_move_assignable_v<GraphicsPipelineStateInfo>);
	outProgram.m_shaderModules = std::move(program.m_shaderModules);
	outProgram.m_shaderStages = std::move(program.m_shaderStages);
	outProgram.m_pipelineLayout = std::move(program.m_pipelineLayout);
	outProgram.m_cachedGraphicsPipelines = std::move(program.m_cachedGraphicsPipelines);
	outProgram.m_defaultRenderPass = std::move(program.m_defaultRenderPass);
	outProgram.m_defaultState = std::move(program.m_defaultState);
	outProgram.m_automaticVertexInputSupported = program.m_automaticVertexInputSupported;
}

void MyDevice::CreateRayTracingShaderProgram(RayTracingShaderProgram& outProgram,
	const RayTracingShaderProgramCreateInfo& inCreateInfo)
{
	CHECK_TRUE(inCreateInfo.IsFinalized(), "RayTracingShaderProgramCreateInfo must be finalized before creation!");
	CHECK_TRUE(outProgram.m_shaderModules.empty() && outProgram.m_vkPipeline == VK_NULL_HANDLE &&
		outProgram.m_shaderGroupCount == 0 && outProgram.m_groupSet.m_groups.empty() &&
		outProgram.GetLayout().GetVkPipelineLayout() == VK_NULL_HANDLE,
		"Ray tracing program already created!");
	CHECK_TRUE(GetVkDevice() != VK_NULL_HANDLE, "Ray tracing program creation requires a live device!");
    CHECK_TRUE(m_uptrShaderModuleAllocator != nullptr && m_uptrShaderModuleAllocator->IsCreated(),
        "Shader module allocator is not created!");
	CHECK_TRUE(m_uptrDescriptorSetLayoutAllocator != nullptr && m_uptrDescriptorSetLayoutAllocator->IsCreated(),
		"Descriptor set layout allocator is not created!");
	CHECK_TRUE(m_uptrPipelineLayoutAllocator != nullptr && m_uptrPipelineLayoutAllocator->IsCreated(),
		"Pipeline layout allocator is not created!");
	CHECK_TRUE(m_uptrRayTracingPipelineAllocator != nullptr && m_uptrRayTracingPipelineAllocator->IsCreated(),
		"Ray tracing pipeline allocator is not created!");
	CHECK_TRUE(vkCreateRayTracingPipelinesKHR != nullptr && vkGetRayTracingShaderGroupHandlesKHR != nullptr,
		"Ray tracing pipeline extension is unavailable!");
	const auto& finalized = *inCreateInfo.m_finalized;
	CHECK_TRUE(finalized.recursionDepth <= m_core.rayTracingProperties.maxRayRecursionDepth,
		"Ray tracing recursion depth exceeds device limits!");
	const uint32_t handleSize = m_core.rayTracingProperties.shaderGroupHandleSize;
	const uint32_t handleAlignment = m_core.rayTracingProperties.shaderGroupHandleAlignment;
	CHECK_TRUE(handleSize > 0 && handleAlignment > 0 && (handleAlignment & (handleAlignment - 1)) == 0,
		"Invalid ray tracing shader group handle properties!");
	CHECK_TRUE(handleSize <= std::numeric_limits<uint32_t>::max() - (handleAlignment - 1),
		"Ray tracing shader group handle size overflows!");
	CHECK_TRUE(finalized.groups.size() <= std::numeric_limits<uint32_t>::max() &&
		finalized.groups.size() <= std::numeric_limits<size_t>::max() / handleSize,
		"Ray tracing shader group data size overflows!");
	for (const auto& range : finalized.layout.m_finalized->pushConstants)
	{
		CHECK_TRUE(range.offset <= GetCachedPhysicalDeviceProperties().limits.maxPushConstantsSize &&
			range.size <= GetCachedPhysicalDeviceProperties().limits.maxPushConstantsSize - range.offset,
			"Push constant range exceeds device limits!");
	}

	RayTracingShaderProgram program;
	program._Create(inCreateInfo);
	static_assert(std::is_nothrow_move_assignable_v<PipelineLayout>);
	static_assert(std::is_nothrow_move_assignable_v<std::vector<std::unique_ptr<ShaderModule>>>);
	static_assert(std::is_nothrow_move_assignable_v<RayTracingShaderGroupSet>);
	outProgram.m_shaderModules = std::move(program.m_shaderModules);
	outProgram.m_pipelineLayout = std::move(program.m_pipelineLayout);
	outProgram.m_vkPipeline = std::exchange(program.m_vkPipeline, VK_NULL_HANDLE);
	outProgram.m_shaderGroupCount = std::exchange(program.m_shaderGroupCount, 0);
	outProgram.m_groupSet = std::move(program.m_groupSet);
	outProgram.m_allowClusterAccelerationStructure = finalized.allowClusterAccelerationStructure;
}

void MyDevice::GetOrCreateSampler(Sampler& outSampler, const SamplerCreateInfo& inCreateInfo)
{
	CHECK_TRUE(outSampler.m_vkSampler == VK_NULL_HANDLE, "Sampler already created!");
	CHECK_TRUE(GetVkDevice() != VK_NULL_HANDLE, "Sampler creation requires a live device!");
	CHECK_TRUE(m_uptrSamplerAllocator != nullptr, "Sampler allocator is not created!");
	outSampler.m_vkSampler = m_uptrSamplerAllocator->AllocateSampler(inCreateInfo);
}

auto MyDevice::CreateVkFence(
	VkFenceCreateFlags inFlags, 
	const void* inNextPtr, 
	const VkAllocationCallbacks* inCallbacks) -> VkFence
{
	VkFenceCreateInfo fenceInfo{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	VkFence result = VK_NULL_HANDLE;

	fenceInfo.flags = inFlags;
	fenceInfo.pNext = inNextPtr;

	VK_CHECK(vkCreateFence(GetVkDevice(), &fenceInfo, inCallbacks, &result), "Failed to create the availability fence!");

	return result;
}

void MyDevice::DestroyVkFence(VkFence& _fence)
{
	vkDestroyFence(GetVkDevice(), _fence, nullptr);
	_fence = VK_NULL_HANDLE;
}

auto MyDevice::CreateVkSemaphore(const VkSemaphoreCreateInfo* _pCreateInfo) -> VkSemaphore
{
	VkSemaphore vkSemaphore = VK_NULL_HANDLE;
	if (_pCreateInfo)
	{
		VK_CHECK(vkCreateSemaphore(GetVkDevice(), _pCreateInfo, nullptr, &vkSemaphore), "Failed to create the signal semaphore!");
	}
	else
	{
		VkSemaphoreCreateInfo semaphoreInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
		VK_CHECK(vkCreateSemaphore(GetVkDevice(), &semaphoreInfo, nullptr, &vkSemaphore), "Failed to create the signal semaphore!");
	}
	return vkSemaphore;
}

void MyDevice::DestroyVkSemaphore(VkSemaphore& _semaphore)
{
	vkDestroySemaphore(GetVkDevice(), _semaphore, nullptr);
	_semaphore = VK_NULL_HANDLE;
}

auto MyDevice::GetQueueFamilyIndexOfType(QueueFamilyType inType) const -> uint32_t
{
	uint32_t result = ~0;

	switch (inType)
	{
	case QueueFamilyType::COMPUTE:
	{
		result = GetQueueFamilyIndices().graphicsAndComputeFamily.value_or(~0);
	}
	break;
	case QueueFamilyType::GRAPHICS:
	{
		result = GetQueueFamilyIndices().graphicsFamily.value_or(~0);
	}
	break;
	case QueueFamilyType::TRANSFER:
	{
		result = GetQueueFamilyIndices().transferFamily.value_or(~0);
	}
	break;
	}
	CHECK_TRUE(result != ~0);

	return result;
}

auto MyDevice::GetQueueOfType(QueueFamilyType inType) const -> VkQueue
{
	VkQueue result = VK_NULL_HANDLE;

	switch (inType)
	{
	case QueueFamilyType::GRAPHICS:
		result = m_core.graphicsQueue;
		break;
	case QueueFamilyType::COMPUTE:
		result = m_core.computeQueue;
		break;
	case QueueFamilyType::TRANSFER:
		result = m_core.transferQueue;
		break;
	default:
		break;
	}

	CHECK_TRUE(result != VK_NULL_HANDLE);

	return result;
}

auto MyDevice::GetQueueByQueueFamilyIndex(uint32_t inQueueFamilyIndex) const -> VkQueue
{
	if (inQueueFamilyIndex == ~0u) return VK_NULL_HANDLE;
	const auto& families = GetQueueFamilyIndices();
	if (families.graphicsFamily == inQueueFamilyIndex) return m_core.graphicsQueue;
	if (families.graphicsAndComputeFamily == inQueueFamilyIndex) return m_core.computeQueue;
	if (families.transferFamily == inQueueFamilyIndex) return m_core.transferQueue;
	return VK_NULL_HANDLE;
}

auto MyDevice::IsPipelineCacheValid(const VkPipelineCacheHeaderVersionOne& inCacheHeader) const -> bool
{
	const auto& properties = GetCachedPhysicalDeviceProperties();
	return properties.deviceID == inCacheHeader.deviceID &&
		properties.vendorID == inCacheHeader.vendorID &&
		memcmp(inCacheHeader.pipelineCacheUUID, properties.pipelineCacheUUID, VK_UUID_SIZE) == 0;
}

void MyDevice::GetPhysicalDeviceRayTracingProperties(VkPhysicalDeviceRayTracingPipelinePropertiesKHR& outProperties) const
{
	outProperties = m_core.rayTracingProperties;
}

auto MyDevice::GetCachedPhysicalDeviceProperties() const -> const VkPhysicalDeviceProperties&
{
	return m_core.device.physical_device.properties;
}

auto MyDevice::AllocateCommandBuffer(VkCommandPool inCommandPool, VkCommandBufferLevel inBufferLevel, const void* inNextPtr) -> VkCommandBuffer
{
	VkCommandBufferAllocateInfo allocateInfo{};
	VkCommandBuffer result = VK_NULL_HANDLE;

	allocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	allocateInfo.pNext = inNextPtr;
	allocateInfo.commandBufferCount = 1;
	allocateInfo.commandPool = inCommandPool;
	allocateInfo.level = inBufferLevel;

	VK_CHECK(vkAllocateCommandBuffers(GetVkDevice(), &allocateInfo, &result), "Failed to allocate command buffer!");
	return result;
}

void MyDevice::FreeCommandBuffer(VkCommandPool inCommandPool, VkCommandBuffer inCommandBuffer)
{
	vkFreeCommandBuffers(GetVkDevice(), inCommandPool, 1, &inCommandBuffer);
}

auto MyDevice::CreateDescriptorSetLayout(const VkDescriptorSetLayoutCreateInfo& inCreateInfo, const VkAllocationCallbacks* inCallbacks) -> VkDescriptorSetLayout
{
	VkDescriptorSetLayout result = VK_NULL_HANDLE;

	VK_CHECK(vkCreateDescriptorSetLayout(GetVkDevice(), &inCreateInfo, inCallbacks, &result), "Failed to create descriptor set layout!");

	return result;
}

void MyDevice::DestroyDescriptorSetLayout(VkDescriptorSetLayout inDescriptorSetLayout, const VkAllocationCallbacks* inCallbacks)
{
	vkDestroyDescriptorSetLayout(GetVkDevice(), inDescriptorSetLayout, inCallbacks);
}

auto MyDevice::CreateDescriptorPool(
	const VkDescriptorPoolCreateInfo& inCreateInfo,
	const VkAllocationCallbacks* inCallbacks) -> VkDescriptorPool
{
	VkDescriptorPool result;
	VkResult processResult;

	result = CreateDescriptorPool(inCreateInfo, processResult, inCallbacks);
	VK_CHECK(processResult);

	return result;
}

auto MyDevice::CreateDescriptorPool(
	const VkDescriptorPoolCreateInfo& inCreateInfo, 
	VkResult& outResult, 
	const VkAllocationCallbacks* inCallbacks) -> VkDescriptorPool
{
	VkDescriptorPool result = VK_NULL_HANDLE;

	outResult = vkCreateDescriptorPool(GetVkDevice(), &inCreateInfo, inCallbacks, &result);

	return result;
}

void MyDevice::DestroyDescriptorPool(VkDescriptorPool inPoolToDestroy, const VkAllocationCallbacks* pCallbacks)
{
	vkDestroyDescriptorPool(GetVkDevice(), inPoolToDestroy, pCallbacks);
}

auto MyDevice::AllocateDescriptorSet(VkDescriptorSetLayout inLayout, VkDescriptorPool inPool, const void* inNextPtr) -> VkDescriptorSet
{
	VkDescriptorSet result;
	VkResult processResult;

	result = AllocateDescriptorSet(inLayout, inPool, processResult, inNextPtr);
	VK_CHECK(processResult);

	return result;
}

auto MyDevice::AllocateDescriptorSet(VkDescriptorSetLayout inLayout, VkDescriptorPool inPool, VkResult& outResult, const void* inNextPtr) -> VkDescriptorSet
{
	VkDescriptorSet result = VK_NULL_HANDLE;
	VkDescriptorSetAllocateInfo allocInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };

	allocInfo.descriptorPool = inPool;
	allocInfo.descriptorSetCount = 1;
	allocInfo.pNext = inNextPtr;
	allocInfo.pSetLayouts = &inLayout;

	outResult = vkAllocateDescriptorSets(GetVkDevice(), &allocInfo, &result);

	return result;
}

auto MyDevice::ResetDescriptorPool(VkDescriptorPool inDescriptorPool, VkDescriptorPoolResetFlags inFlags) -> VkResult
{
	return vkResetDescriptorPool(GetVkDevice(), inDescriptorPool, inFlags);
}

auto MyDevice::FreeDescriptorSet(VkDescriptorPool inPool, VkDescriptorSet inSet) -> VkResult
{
	return vkFreeDescriptorSets(GetVkDevice(), inPool, 1, &inSet);
}

void MyDevice::UpdateDescriptorSets(const std::vector<VkWriteDescriptorSet>& inWriteUpdates, const std::vector<VkCopyDescriptorSet>& inCopyUpdates)
{
	vkUpdateDescriptorSets(
		GetVkDevice(),
		static_cast<uint32_t>(inWriteUpdates.size()), 
		inWriteUpdates.data(), 
		static_cast<uint32_t>(inCopyUpdates.size()), 
		inCopyUpdates.data());
}

void MyDevice::UpdateDescriptorSets(const std::vector<VkWriteDescriptorSet>& inWriteUpdates)
{
	UpdateDescriptorSets(inWriteUpdates, {});
}

void MyDevice::UpdateDescriptorSets(const std::vector<VkCopyDescriptorSet>& inCopyUpdates)
{
	UpdateDescriptorSets({}, inCopyUpdates);
}

auto MyDevice::CreatePipelineCache(const VkPipelineCacheCreateInfo& inCreateInfo, const VkAllocationCallbacks* pCallbacks) -> VkPipelineCache
{
	VkResult processResult;
	VkPipelineCache result;

	result = CreatePipelineCache(inCreateInfo, processResult, pCallbacks);

	VK_CHECK(processResult);

	return result;
}

auto MyDevice::CreatePipelineCache(const VkPipelineCacheCreateInfo& inCreateInfo, VkResult& outResult, const VkAllocationCallbacks* pCallbacks) -> VkPipelineCache
{
	VkPipelineCache result = VK_NULL_HANDLE;
	
	outResult = vkCreatePipelineCache(GetVkDevice(), &inCreateInfo, pCallbacks, &result);
	
	return result;
}

void MyDevice::DestroyPipelineCache(VkPipelineCache inPipelineCache, const VkAllocationCallbacks* pCallback)
{
	vkDestroyPipelineCache(GetVkDevice(), inPipelineCache, pCallback);
}

auto MyDevice::GetPipelineCacheData(VkPipelineCache inPipelineCache, std::vector<char>& outCacheData) -> VkResult
{
	VkResult result;
	size_t dataSize;

	result = vkGetPipelineCacheData(GetVkDevice(), inPipelineCache, &dataSize, nullptr);
	if (result == VK_SUCCESS)
	{
		outCacheData.clear();
		outCacheData.resize(dataSize);
		result = vkGetPipelineCacheData(GetVkDevice(), inPipelineCache, &dataSize, outCacheData.data());
	}

	return result;
}

auto MyDevice::CreateGraphicsPipeline(const VkGraphicsPipelineCreateInfo& inCreateInfo, VkPipelineCache inCache, const VkAllocationCallbacks* pAllocator) -> VkPipeline
{
	VkPipeline result = VK_NULL_HANDLE;

	if (pAllocator == nullptr)
	{
		CHECK_TRUE(m_uptrGraphicsPipelineAllocator != nullptr, "Graphics pipeline allocator is not created!");
		result = m_uptrGraphicsPipelineAllocator->AllocateGraphicsPipeline(inCreateInfo, inCache);
	}
	else
	{
		VK_CHECK(vkCreateGraphicsPipelines(GetVkDevice(), inCache, 1, &inCreateInfo, pAllocator, &result), "Failed to create graphics pipeline!");
	}

    return result;
}

auto MyDevice::CreateComputePipeline(const VkComputePipelineCreateInfo& inCreateInfo, VkPipelineCache inCache, const VkAllocationCallbacks* pAllocator) -> VkPipeline
{
	VkPipeline result = VK_NULL_HANDLE;

	if (pAllocator == nullptr)
	{
		CHECK_TRUE(m_uptrComputePipelineAllocator != nullptr, "Compute pipeline allocator is not created!");
		result = m_uptrComputePipelineAllocator->AllocateComputePipeline(inCreateInfo, inCache);
	}
	else
	{
		VK_CHECK(vkCreateComputePipelines(GetVkDevice(), inCache, 1, &inCreateInfo, pAllocator, &result), "Failed to create compute pipeline!");
	}

	return result;
}

auto MyDevice::CreateRayTracingPipeline(const VkRayTracingPipelineCreateInfoKHR& inCreateInfo, VkPipelineCache inCache, VkDeferredOperationKHR inDeferredOperation, const VkAllocationCallbacks* pAllocator) -> VkPipeline
{
	CHECK_TRUE(inDeferredOperation == VK_NULL_HANDLE, "Synchronous ray tracing pipeline creation requires a null deferred operation!");
	VkPipeline result = VK_NULL_HANDLE;

	if (pAllocator == nullptr)
	{
		CHECK_TRUE(m_uptrRayTracingPipelineAllocator != nullptr, "Ray tracing pipeline allocator is not created!");
		result = m_uptrRayTracingPipelineAllocator->AllocateRayTracingPipeline(inCreateInfo, inCache);
	}
	else
	{
		VK_CHECK(
			vkCreateRayTracingPipelinesKHR(GetVkDevice(), VK_NULL_HANDLE, inCache, 1, &inCreateInfo, pAllocator, &result),
			"Failed to create ray tracing pipeline!");
	}

	return result;
}

void MyDevice::DestroyPipeline(VkPipeline inPipeline, const VkAllocationCallbacks* pAllocator)
{
	if (inPipeline == VK_NULL_HANDLE)
	{
		return;
	}

	if (pAllocator == nullptr)
	{
		VkPipeline pipelineToFree = inPipeline;
		if (m_uptrGraphicsPipelineAllocator != nullptr && m_uptrGraphicsPipelineAllocator->FreeGraphicsPipeline(pipelineToFree))
		{
			return;
		}
		if (m_uptrComputePipelineAllocator != nullptr && m_uptrComputePipelineAllocator->FreeComputePipeline(pipelineToFree))
		{
			return;
		}
		if (m_uptrRayTracingPipelineAllocator != nullptr && m_uptrRayTracingPipelineAllocator->FreeRayTracingPipeline(pipelineToFree))
		{
			return;
		}
	}

	vkDestroyPipeline(GetVkDevice(), inPipeline, pAllocator);
}

auto MyDevice::GetRayTracingShaderGroupHandles(VkPipeline inPipeline, uint32_t inFirstGroup, uint32_t inGroupCount, size_t inDataSize, void* outDataPtr) -> VkResult
{
	return vkGetRayTracingShaderGroupHandlesKHR(GetVkDevice(), inPipeline, inFirstGroup, inGroupCount, inDataSize, outDataPtr);
}

auto MyDevice::GetFenceStatus(VkFence inFence) -> VkResult
{
	return vkGetFenceStatus(GetVkDevice(), inFence);
}

auto MyDevice::WaitForFences(const std::vector<VkFence>& inFencesToWait, bool inWaitAll, uint64_t inTimeout) -> VkResult
{
	return vkWaitForFences(
		GetVkDevice(),
		static_cast<uint32_t>(inFencesToWait.size()), 
		inFencesToWait.data(), 
		inWaitAll ? VK_TRUE : VK_FALSE, 
		inTimeout);
}

auto MyDevice::CreateCommandPool(const VkCommandPoolCreateInfo& inCreateInfo, const VkAllocationCallbacks* pAllocator) -> VkCommandPool
{
	VkCommandPool result = VK_NULL_HANDLE;

	VK_CHECK(vkCreateCommandPool(GetVkDevice(), &inCreateInfo, pAllocator, &result));


	return result;
}

auto MyDevice::ResetCommandPool(VkCommandPool inCommandPool, VkCommandPoolResetFlags inFlags) -> VkResult
{
	return vkResetCommandPool(GetVkDevice(), inCommandPool, inFlags);
}

void MyDevice::DestroyCommandPool(VkCommandPool inCommandPoolToDestroy, const VkAllocationCallbacks* pAllocator)
{

	vkDestroyCommandPool(GetVkDevice(), inCommandPoolToDestroy, pAllocator);
}

auto MyDevice::CreateBuffer(const VkBufferCreateInfo& inCreateInfo, const VkAllocationCallbacks* pAllocator) -> VkBuffer
{
	VkBuffer result = VK_NULL_HANDLE;

	VK_CHECK(vkCreateBuffer(GetVkDevice(), &inCreateInfo, pAllocator, &result), "Failed to create a VkBuffer!");

	return result;
}

auto MyDevice::GetBufferDeviceAddress(const VkBufferDeviceAddressInfo& inAddrInfo) -> VkDeviceAddress
{
	return vkGetBufferDeviceAddress(GetVkDevice(), &inAddrInfo);
}

void MyDevice::DestroyBuffer(VkBuffer inBufferToDestroy, const VkAllocationCallbacks* pAllocator)
{
	vkDestroyBuffer(GetVkDevice(), inBufferToDestroy, pAllocator);
}

auto MyDevice::CreateBufferView(const VkBufferViewCreateInfo& inCreateInfo, const VkAllocationCallbacks* pAllocator) -> VkBufferView
{
	VkBufferView result = VK_NULL_HANDLE;

	VK_CHECK(vkCreateBufferView(GetVkDevice(), &inCreateInfo, pAllocator, &result));

	return result;
}

void MyDevice::DestroyBufferView(VkBufferView inBufferView, const VkAllocationCallbacks* pAllocator)
{
	vkDestroyBufferView(GetVkDevice(), inBufferView, pAllocator);
}

auto MyDevice::CreateImage(const VkImageCreateInfo& inCreateInfo, const VkAllocationCallbacks* pAllocator) -> VkImage
{
	VkImage result = VK_NULL_HANDLE;

	VK_CHECK(vkCreateImage(GetVkDevice(), &inCreateInfo, pAllocator, &result));

	return result;
}

void MyDevice::DestroyImage(VkImage image, const VkAllocationCallbacks* pAllocator)
{
	vkDestroyImage(GetVkDevice(), image, pAllocator);
}

auto MyDevice::CreateImageView(const VkImageViewCreateInfo& inCreateInfo, const VkAllocationCallbacks* pAllocator) -> VkImageView
{
	VkImageView result = VK_NULL_HANDLE;

	VK_CHECK(vkCreateImageView(GetVkDevice(), &inCreateInfo, pAllocator, &result), "Failed to create image view!");

    return result;
}

void MyDevice::DestroyImageView(VkImageView inView, const VkAllocationCallbacks* pAllocator)
{
	vkDestroyImageView(GetVkDevice(), inView, pAllocator);
}

void MyDevice::GetAccelerationStructureBuildSizes(VkAccelerationStructureBuildTypeKHR inBuildType, const VkAccelerationStructureBuildGeometryInfoKHR& inBuildInfo, const std::vector<uint32_t>& inMaxPrimitiveCounts, VkAccelerationStructureBuildSizesInfoKHR& outSizeInfo)
{
	vkGetAccelerationStructureBuildSizesKHR(GetVkDevice(), inBuildType, &inBuildInfo, inMaxPrimitiveCounts.data(), &outSizeInfo);
}

auto MyDevice::CreateAccelerationStructure(const VkAccelerationStructureCreateInfoKHR& inCreateInfo, const VkAllocationCallbacks* pAllocator) -> VkAccelerationStructureKHR
{
	VkAccelerationStructureKHR result = VK_NULL_HANDLE;

	VK_CHECK(vkCreateAccelerationStructureKHR(GetVkDevice(), &inCreateInfo, pAllocator, &result), "Failed to create acceleration structure!");
	
	return result;
}

auto MyDevice::GetAccelerationStructureDeviceAddress(const VkAccelerationStructureDeviceAddressInfoKHR& inInfo) -> VkDeviceAddress
{
	// Provided by VK_KHR_acceleration_structure
	return vkGetAccelerationStructureDeviceAddressKHR(GetVkDevice(), &inInfo);
}

auto MyDevice::GetInstance() -> MyDevice&
{
	if (s_uptrInstance.get() == nullptr)
	{
		s_uptrInstance = std::make_unique<MyDevice>();
	}
	return *s_uptrInstance;
}

void MyDevice::_RequireComputeBuildQueue(QueueFamilyType inQueue) const
{
    CHECK_TRUE(GetVkPhysicalDevice() != VK_NULL_HANDLE && vkGetPhysicalDeviceQueueFamilyProperties != nullptr,
        "Acceleration structure builds require initialized physical device queue properties!");
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(GetVkPhysicalDevice(), &count, nullptr);
    std::vector<VkQueueFamilyProperties> properties(count);
    vkGetPhysicalDeviceQueueFamilyProperties(GetVkPhysicalDevice(), &count, properties.data());
    const auto family = GetQueueFamilyIndexOfType(inQueue);
    CHECK_TRUE(family < count && (properties[family].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0,
        "Acceleration structure builds require a compute-capable queue family!");
}
