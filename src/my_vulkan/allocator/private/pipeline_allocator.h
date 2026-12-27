#pragma once
#include <common.h>

class GraphicsPipelineAllocator final
{
private:
	struct CacheEntry final
	{
		std::string key;
		VkPipeline pipeline;
	};

	VkDevice m_vkDevice = VK_NULL_HANDLE;
	std::unordered_multimap<uint64_t, CacheEntry> m_entries;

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
	std::unordered_map<uint64_t, VkPipeline> m_mapHashToVkPipeline;

public:
	ComputePipelineAllocator() = default;
	ComputePipelineAllocator(const ComputePipelineAllocator&) = delete;
	ComputePipelineAllocator& operator=(const ComputePipelineAllocator&) = delete;
	~ComputePipelineAllocator();

	void Create(VkDevice inDevice);
	auto IsCreated() const noexcept -> bool { return m_vkDevice != VK_NULL_HANDLE; }
	auto AllocateComputePipelineWithResult(
		const VkComputePipelineCreateInfo& inCreateInfo,
		VkPipelineCache inCache) -> std::pair<VkPipeline, VkResult>;
	auto AllocateComputePipeline(
		const VkComputePipelineCreateInfo& inCreateInfo,
		VkPipelineCache inCache) -> VkPipeline;
	bool FreeComputePipeline(VkPipeline& inoutPipeline);
	bool HasComputePipeline(VkPipeline inPipeline) const;
	void Destroy();
};

class RayTracingPipelineAllocator final
{
private:
	VkDevice m_vkDevice = VK_NULL_HANDLE;
	std::unordered_map<uint64_t, VkPipeline> m_mapHashToVkPipeline;

public:
	RayTracingPipelineAllocator() = default;
	RayTracingPipelineAllocator(const RayTracingPipelineAllocator&) = delete;
	RayTracingPipelineAllocator& operator=(const RayTracingPipelineAllocator&) = delete;
	~RayTracingPipelineAllocator();

	void Create(VkDevice inDevice);
	auto IsCreated() const noexcept -> bool { return m_vkDevice != VK_NULL_HANDLE; }
	auto AllocateRayTracingPipelineWithResult(
		const VkRayTracingPipelineCreateInfoKHR& inCreateInfo,
		VkPipelineCache inCache,
		VkDeferredOperationKHR inDeferredOperation) -> std::pair<VkPipeline, VkResult>;
	auto AllocateRayTracingPipeline(
		const VkRayTracingPipelineCreateInfoKHR& inCreateInfo,
		VkPipelineCache inCache,
		VkDeferredOperationKHR inDeferredOperation) -> VkPipeline;
	bool FreeRayTracingPipeline(VkPipeline& inoutPipeline);
	bool HasRayTracingPipeline(VkPipeline inPipeline) const;
	void Destroy();
};
