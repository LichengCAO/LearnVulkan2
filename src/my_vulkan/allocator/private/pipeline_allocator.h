#pragma once
#include <common.h>

namespace VulkanDetail
{
	struct PipelineCacheEntry final
	{
		std::string key;
		VkPipeline pipeline;
	};
	using PipelineEntries = std::unordered_multimap<uint64_t, PipelineCacheEntry>;
}

class GraphicsPipelineAllocator final
{
private:
	VkDevice m_vkDevice = VK_NULL_HANDLE;
	VulkanDetail::PipelineEntries m_entries;

	// Only tests override the mask, before the first lookup, to force hash collisions.
	friend struct GraphicsPipelineAllocatorTestAccess;
	uint64_t m_hashMask = UINT64_MAX;

public:
	GraphicsPipelineAllocator() = default;
	GraphicsPipelineAllocator(const GraphicsPipelineAllocator&) = delete;
	auto operator=(const GraphicsPipelineAllocator&) -> GraphicsPipelineAllocator& = delete;
	~GraphicsPipelineAllocator();

	void Create(VkDevice inDevice);
	auto IsCreated() const noexcept -> bool { return m_vkDevice != VK_NULL_HANDLE; }
	// Callers synchronize all accesses to this cache and the supplied VkPipelineCache.
	// Creation is synchronous. Returned handles are borrowed until Destroy().
	auto AllocateGraphicsPipelineWithResult(
		const VkGraphicsPipelineCreateInfo& inCreateInfo,
		VkPipelineCache inCache) -> std::pair<VkPipeline, VkResult>;
	auto AllocateGraphicsPipeline(
		const VkGraphicsPipelineCreateInfo& inCreateInfo,
		VkPipelineCache inCache) -> VkPipeline;
	auto FreeGraphicsPipeline(VkPipeline& inoutPipeline) -> bool;
	auto HasGraphicsPipeline(VkPipeline inPipeline) const -> bool;
	void Destroy();
};

class ComputePipelineAllocator final
{
private:
	VkDevice m_vkDevice = VK_NULL_HANDLE;
	VulkanDetail::PipelineEntries m_entries;

	// Only tests override the mask, before the first lookup, to force hash collisions.
	friend struct ComputePipelineAllocatorTestAccess;
	uint64_t m_hashMask = UINT64_MAX;

public:
	ComputePipelineAllocator() = default;
	ComputePipelineAllocator(const ComputePipelineAllocator&) = delete;
	auto operator=(const ComputePipelineAllocator&) -> ComputePipelineAllocator& = delete;
	~ComputePipelineAllocator();

	void Create(VkDevice inDevice);
	auto IsCreated() const noexcept -> bool { return m_vkDevice != VK_NULL_HANDLE; }
	// Callers synchronize all accesses to this cache and the supplied VkPipelineCache.
	// Creation is synchronous. Returned handles are borrowed until Destroy().
	auto AllocateComputePipelineWithResult(
		const VkComputePipelineCreateInfo& inCreateInfo,
		VkPipelineCache inCache) -> std::pair<VkPipeline, VkResult>;
	auto AllocateComputePipeline(
		const VkComputePipelineCreateInfo& inCreateInfo,
		VkPipelineCache inCache) -> VkPipeline;
	auto FreeComputePipeline(VkPipeline& inoutPipeline) -> bool;
	auto HasComputePipeline(VkPipeline inPipeline) const -> bool;
	void Destroy();
};

class RayTracingPipelineAllocator final
{
private:
	VkDevice m_vkDevice = VK_NULL_HANDLE;
	VulkanDetail::PipelineEntries m_entries;

	// Only tests override the mask, before the first lookup, to force hash collisions.
	friend struct RayTracingPipelineAllocatorTestAccess;
	uint64_t m_hashMask = UINT64_MAX;

public:
	RayTracingPipelineAllocator() = default;
	RayTracingPipelineAllocator(const RayTracingPipelineAllocator&) = delete;
	auto operator=(const RayTracingPipelineAllocator&) -> RayTracingPipelineAllocator& = delete;
	~RayTracingPipelineAllocator();

	void Create(VkDevice inDevice);
	auto IsCreated() const noexcept -> bool { return m_vkDevice != VK_NULL_HANDLE; }
	// Callers synchronize all accesses to this cache and the supplied VkPipelineCache.
	// Use a null deferred operation for synchronous creation.
	// Returned handles are borrowed until Destroy().
	auto AllocateRayTracingPipelineWithResult(
		const VkRayTracingPipelineCreateInfoKHR& inCreateInfo,
		VkPipelineCache inCache,
		VkDeferredOperationKHR inDeferredOperation) -> std::pair<VkPipeline, VkResult>;
	auto AllocateRayTracingPipeline(
		const VkRayTracingPipelineCreateInfoKHR& inCreateInfo,
		VkPipelineCache inCache,
		VkDeferredOperationKHR inDeferredOperation) -> VkPipeline;
	auto FreeRayTracingPipeline(VkPipeline& inoutPipeline) -> bool;
	auto HasRayTracingPipeline(VkPipeline inPipeline) const -> bool;
	void Destroy();
};
