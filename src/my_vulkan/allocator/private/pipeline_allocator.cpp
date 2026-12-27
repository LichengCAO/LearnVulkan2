#include "pipeline_allocator.h"
#include "utility/hash_util.h"

#include <algorithm>
#include <cstring>
#include <span>
#include <type_traits>

namespace
{
	template <class Enum>
	void HashEnum(size_t& seed, Enum value)
	{
		hash_combine(seed, static_cast<std::underlying_type_t<Enum>>(value));
	}

	void HashBool(size_t& seed, VkBool32 value)
	{
		hash_combine(seed, value == VK_TRUE);
	}

	void HashPNext(size_t& seed, const void* pNext, const char* ownerName)
	{
		const auto* current = static_cast<const VkBaseInStructure*>(pNext);
		while (current != nullptr)
		{
			HashEnum(seed, current->sType);
			CHECK_TRUE(false, std::string("Unsupported ") + ownerName + " pNext!");
			current = current->pNext;
		}
	}

	void HashSpecializationInfo(size_t& seed, const VkSpecializationInfo* info)
	{
		hash_combine(seed, info != nullptr);
		if (info == nullptr)
		{
			return;
		}

		hash_combine(seed, info->mapEntryCount);
		for (uint32_t i = 0; i < info->mapEntryCount; i++)
		{
			const VkSpecializationMapEntry& entry = info->pMapEntries[i];
			hash_combine(seed, entry.constantID);
			hash_combine(seed, entry.offset);
			hash_combine(seed, entry.size);
		}

		hash_combine(seed, info->dataSize);
		const auto* data = static_cast<const uint8_t*>(info->pData);
		for (size_t i = 0; i < info->dataSize; i++)
		{
			hash_combine(seed, data[i]);
		}
	}

	void HashShaderStageCreateInfo(size_t& seed, const VkPipelineShaderStageCreateInfo& stage)
	{
		HashEnum(seed, stage.sType);
		HashPNext(seed, stage.pNext, "shader stage create info");
		hash_combine(seed, stage.flags);
		HashEnum(seed, stage.stage);
		hash_combine(seed, stage.module);
		hash_combine(seed, std::string(stage.pName != nullptr ? stage.pName : ""));
		HashSpecializationInfo(seed, stage.pSpecializationInfo);
	}

	// This binary key is local to the Device. Encode individual scalar values, never
	// a struct's padding or its temporary pointers. Prefix each variable-length part
	// with its count, and mark optional values so distinct inputs cannot concatenate
	// to the same key. Native handle values belong to the Device's caches.
	struct GraphicsKey
	{
		std::string bytes;

		template<class... T>
		void Add(const T&... values)
		{
			static_assert(((std::is_arithmetic_v<T> || std::is_enum_v<T> ||
				std::is_same_v<T, VkShaderModule> || std::is_same_v<T, VkPipelineLayout> ||
				std::is_same_v<T, VkRenderPass> || std::is_same_v<T, VkPipeline>) && ...));
			(bytes.append(reinterpret_cast<const char*>(&values), sizeof(T)), ...);
		}

		template<class T>
		void Header(const T& info)
		{
			CHECK_TRUE(info.pNext == nullptr, "Unsupported graphics pipeline pNext!");
			Add(info.sType, info.flags);
		}

		template<class T>
		auto State(const T* info) -> bool
		{
			Add(info != nullptr);
			if (!info) return false;
			Header(*info);
			return true;
		}

		template<class T>
		auto Array(uint32_t count, const T* data) -> std::span<const T>
		{
			CHECK_TRUE(!count || data, "Missing graphics pipeline array!");
			Add(count);
			return {data, count};
		}

		void Blob(const void* data, size_t size)
		{
			CHECK_TRUE(!size || data, "Missing graphics pipeline data!");
			Add(size);
			if (size) bytes.append(static_cast<const char*>(data), size);
		}

		void Stage(const VkPipelineShaderStageCreateInfo& stage)
		{
			Header(stage);
			Add(stage.stage, stage.module);
			CHECK_TRUE(stage.pName != nullptr, "Missing graphics shader entry point!");
			Blob(stage.pName, std::strlen(stage.pName));

			const auto* spec = stage.pSpecializationInfo;
			Add(spec != nullptr);
			if (spec)
			{
				for (const auto& entry : Array(spec->mapEntryCount, spec->pMapEntries))
					Add(entry.constantID, entry.offset, entry.size);
				Blob(spec->pData, spec->dataSize);
			}
		}

		void Stencil(const VkStencilOpState& stencil)
		{
			Add(stencil.failOp, stencil.passOp, stencil.depthFailOp, stencil.compareOp,
				stencil.compareMask, stencil.writeMask, stencil.reference);
		}
	};

	auto MakeGraphicsKey(const VkGraphicsPipelineCreateInfo& info) -> std::string
	{
		GraphicsKey key;
		key.bytes.reserve(512);
		key.Header(info);
		for (const auto& stage : key.Array(info.stageCount, info.pStages))
			key.Stage(stage);

		std::span<const VkDynamicState> dynamicStates;
		if (const auto* state = info.pDynamicState; key.State(state))
		{
			dynamicStates = key.Array(state->dynamicStateCount, state->pDynamicStates);
			for (auto dynamicState : dynamicStates)
				key.Add(dynamicState);
		}
		const auto dynamic = [dynamicStates](VkDynamicState value) -> bool
		{
			return std::find(dynamicStates.begin(), dynamicStates.end(), value) != dynamicStates.end();
		};

		if (const auto* state = info.pVertexInputState; key.State(state))
		{
			for (const auto& b : key.Array(state->vertexBindingDescriptionCount, state->pVertexBindingDescriptions))
				key.Add(b.binding, b.stride, b.inputRate);
			for (const auto& a : key.Array(state->vertexAttributeDescriptionCount, state->pVertexAttributeDescriptions))
				key.Add(a.location, a.binding, a.format, a.offset);
		}
		if (const auto* state = info.pInputAssemblyState; key.State(state))
			key.Add(state->topology, state->primitiveRestartEnable);
		if (const auto* state = info.pTessellationState; key.State(state))
			key.Add(state->patchControlPoints);

		if (const auto* state = info.pViewportState; key.State(state))
		{
			// With dynamic viewport/scissor only the counts are required.
			if (dynamic(VK_DYNAMIC_STATE_VIEWPORT) || dynamic(VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT))
				key.Add(state->viewportCount);
			else
				for (const auto& v : key.Array(state->viewportCount, state->pViewports))
					key.Add(v.x, v.y, v.width, v.height, v.minDepth, v.maxDepth);

			if (dynamic(VK_DYNAMIC_STATE_SCISSOR) || dynamic(VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT))
				key.Add(state->scissorCount);
			else
				for (const auto& s : key.Array(state->scissorCount, state->pScissors))
					key.Add(s.offset.x, s.offset.y, s.extent.width, s.extent.height);
		}
		if (const auto* state = info.pRasterizationState; key.State(state))
		{
			key.Add(state->depthClampEnable, state->rasterizerDiscardEnable, state->polygonMode,
				state->cullMode, state->frontFace, state->depthBiasEnable, state->depthBiasConstantFactor,
				state->depthBiasClamp, state->depthBiasSlopeFactor, state->lineWidth);
		}
		if (const auto* state = info.pMultisampleState; key.State(state))
		{
			key.Add(state->rasterizationSamples, state->sampleShadingEnable, state->minSampleShading,
				state->alphaToCoverageEnable, state->alphaToOneEnable);
			if (!dynamic(VK_DYNAMIC_STATE_SAMPLE_MASK_EXT))
			{
				key.Add(state->pSampleMask != nullptr);
				if (state->pSampleMask)
				{
					const auto words = (static_cast<uint32_t>(state->rasterizationSamples) + 31u) / 32u;
					for (auto mask : key.Array(words, state->pSampleMask))
						key.Add(mask);
				}
			}
		}
		if (const auto* state = info.pDepthStencilState; key.State(state))
		{
			key.Add(state->depthTestEnable, state->depthWriteEnable, state->depthCompareOp,
				state->depthBoundsTestEnable, state->stencilTestEnable);
			key.Stencil(state->front);
			key.Stencil(state->back);
			key.Add(state->minDepthBounds, state->maxDepthBounds);
		}
		if (const auto* state = info.pColorBlendState; key.State(state))
		{
			key.Add(state->logicOpEnable, state->logicOp);
			if (dynamic(VK_DYNAMIC_STATE_COLOR_BLEND_ADVANCED_EXT) && dynamic(VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT) &&
				dynamic(VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT) && dynamic(VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT))
			{
				key.Add(state->attachmentCount);
			}
			else
			{
				for (const auto& a : key.Array(state->attachmentCount, state->pAttachments))
				{
					key.Add(a.blendEnable, a.srcColorBlendFactor, a.dstColorBlendFactor, a.colorBlendOp,
						a.srcAlphaBlendFactor, a.dstAlphaBlendFactor, a.alphaBlendOp, a.colorWriteMask);
				}
			}
			for (float constant : state->blendConstants)
				key.Add(constant);
		}

		key.Add(info.layout, info.renderPass, info.subpass, info.basePipelineHandle, info.basePipelineIndex);
		return std::move(key.bytes);
	}

	void HashDynamicStateCreateInfo(size_t& seed, const VkPipelineDynamicStateCreateInfo* state)
	{
		hash_combine(seed, state != nullptr);
		if (state == nullptr)
		{
			return;
		}

		HashEnum(seed, state->sType);
		HashPNext(seed, state->pNext, "dynamic state create info");
		hash_combine(seed, state->flags);
		hash_combine(seed, state->dynamicStateCount);
		for (uint32_t i = 0; i < state->dynamicStateCount; i++)
		{
			HashEnum(seed, state->pDynamicStates[i]);
		}
	}

	uint64_t HashComputePipelineCreateInfo(const VkComputePipelineCreateInfo& createInfo)
	{
		size_t result = 0;

		HashEnum(result, createInfo.sType);
		HashPNext(result, createInfo.pNext, "compute pipeline create info");
		hash_combine(result, createInfo.flags);
		HashShaderStageCreateInfo(result, createInfo.stage);
		hash_combine(result, createInfo.layout);
		hash_combine(result, createInfo.basePipelineHandle);
		hash_combine(result, createInfo.basePipelineIndex);

		return static_cast<uint64_t>(result);
	}

	void HashRayTracingShaderGroupCreateInfo(size_t& seed, const VkRayTracingShaderGroupCreateInfoKHR& group)
	{
		HashEnum(seed, group.sType);
		HashPNext(seed, group.pNext, "ray tracing shader group create info");
		HashEnum(seed, group.type);
		hash_combine(seed, group.generalShader);
		hash_combine(seed, group.closestHitShader);
		hash_combine(seed, group.anyHitShader);
		hash_combine(seed, group.intersectionShader);
		CHECK_TRUE(group.pShaderGroupCaptureReplayHandle == nullptr, "Unsupported ray tracing shader group capture replay handle!");
	}

	void HashPipelineLibraryCreateInfo(size_t& seed, const VkPipelineLibraryCreateInfoKHR* libraryInfo)
	{
		hash_combine(seed, libraryInfo != nullptr);
		if (libraryInfo == nullptr)
		{
			return;
		}

		HashEnum(seed, libraryInfo->sType);
		HashPNext(seed, libraryInfo->pNext, "pipeline library create info");
		hash_combine(seed, libraryInfo->libraryCount);
		for (uint32_t i = 0; i < libraryInfo->libraryCount; i++)
		{
			hash_combine(seed, libraryInfo->pLibraries[i]);
		}
	}

	void HashRayTracingPipelineInterfaceCreateInfo(size_t& seed, const VkRayTracingPipelineInterfaceCreateInfoKHR* interfaceInfo)
	{
		hash_combine(seed, interfaceInfo != nullptr);
		if (interfaceInfo == nullptr)
		{
			return;
		}

		HashEnum(seed, interfaceInfo->sType);
		HashPNext(seed, interfaceInfo->pNext, "ray tracing pipeline interface create info");
		hash_combine(seed, interfaceInfo->maxPipelineRayPayloadSize);
		hash_combine(seed, interfaceInfo->maxPipelineRayHitAttributeSize);
	}

	auto GetRayTracingClusterPermission(const void* pNext) -> std::optional<VkBool32>
	{
		if (pNext == nullptr)
			return std::nullopt;

		const auto* node = static_cast<const VkBaseInStructure*>(pNext);
		CHECK_TRUE(node->sType == VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CLUSTER_ACCELERATION_STRUCTURE_CREATE_INFO_NV,
			"Unsupported ray tracing pipeline create info pNext!");
		CHECK_TRUE(node->pNext == nullptr, "Unsupported or duplicate ray tracing pipeline create info pNext!");
		return reinterpret_cast<const VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV*>(node)
			->allowClusterAccelerationStructure;
	}

	auto HashRayTracingPipelineCreateInfo(const VkRayTracingPipelineCreateInfoKHR& createInfo) -> uint64_t
	{
		const auto allowClusterAccelerationStructure = GetRayTracingClusterPermission(createInfo.pNext);
		size_t result = 0;

		HashEnum(result, createInfo.sType);
		hash_combine(result, createInfo.flags);

		hash_combine(result, createInfo.stageCount);
		for (uint32_t i = 0; i < createInfo.stageCount; i++)
		{
			HashShaderStageCreateInfo(result, createInfo.pStages[i]);
		}

		hash_combine(result, createInfo.groupCount);
		for (uint32_t i = 0; i < createInfo.groupCount; i++)
		{
			HashRayTracingShaderGroupCreateInfo(result, createInfo.pGroups[i]);
		}

		hash_combine(result, createInfo.maxPipelineRayRecursionDepth);
		HashPipelineLibraryCreateInfo(result, createInfo.pLibraryInfo);
		HashRayTracingPipelineInterfaceCreateInfo(result, createInfo.pLibraryInterface);
		HashDynamicStateCreateInfo(result, createInfo.pDynamicState);
		hash_combine(result, createInfo.layout);
		hash_combine(result, createInfo.basePipelineHandle);
		hash_combine(result, createInfo.basePipelineIndex);
		// The node's presence affects CLAS build validation for a bound ray tracing pipeline.
		hash_combine(result, allowClusterAccelerationStructure.has_value());
		HashBool(result, allowClusterAccelerationStructure.value_or(VK_FALSE));

		return static_cast<uint64_t>(result);
	}
}

GraphicsPipelineAllocator::~GraphicsPipelineAllocator()
{
	Destroy();
}

void GraphicsPipelineAllocator::Create(VkDevice inDevice)
{
	CHECK_TRUE(inDevice != VK_NULL_HANDLE, "Invalid graphics pipeline allocator device!");
	CHECK_TRUE(m_vkDevice == VK_NULL_HANDLE || m_vkDevice == inDevice, "Graphics pipeline allocator already uses another device!");

	m_vkDevice = inDevice;
}

auto GraphicsPipelineAllocator::AllocateGraphicsPipelineWithResult(
	const VkGraphicsPipelineCreateInfo& inCreateInfo,
	VkPipelineCache inCache) -> std::pair<VkPipeline, VkResult>
{
	CHECK_TRUE(m_vkDevice != VK_NULL_HANDLE, "Graphics pipeline allocator is not created!");
	auto key = MakeGraphicsKey(inCreateInfo);
	const uint64_t hash = std::hash<std::string>{}(key) & m_hashMask;
	const auto [first, last] = m_entries.equal_range(hash);
	for (auto it = first; it != last; ++it)
	{
		if (it->second.key == key)
			return { it->second.pipeline, VK_SUCCESS };
	}

	VkPipeline pipeline = VK_NULL_HANDLE;
	const VkResult result = vkCreateGraphicsPipelines(m_vkDevice, inCache, 1, &inCreateInfo, nullptr, &pipeline);
	if (result != VK_SUCCESS)
	{
		return { VK_NULL_HANDLE, result };
	}

	try
	{
		m_entries.emplace(hash, CacheEntry{ std::move(key), pipeline });
	}
	catch (...)
	{
		vkDestroyPipeline(m_vkDevice, pipeline, nullptr);
		throw;
	}
	return { pipeline, VK_SUCCESS };
}

auto GraphicsPipelineAllocator::AllocateGraphicsPipeline(
	const VkGraphicsPipelineCreateInfo& inCreateInfo,
	VkPipelineCache inCache) -> VkPipeline
{
	auto [pipeline, result] = AllocateGraphicsPipelineWithResult(inCreateInfo, inCache);
	VK_CHECK(result, "Failed to allocate graphics pipeline!");

	return pipeline;
}

auto GraphicsPipelineAllocator::FreeGraphicsPipeline(VkPipeline& inoutPipeline) -> bool
{
	if (!HasGraphicsPipeline(inoutPipeline))
	{
		return false;
	}

	inoutPipeline = VK_NULL_HANDLE;
	return true;
}

auto GraphicsPipelineAllocator::HasGraphicsPipeline(VkPipeline inPipeline) const -> bool
{
	if (inPipeline == VK_NULL_HANDLE)
	{
		return false;
	}

	for (const auto& [hash, entry] : m_entries)
	{
		if (entry.pipeline == inPipeline)
		{
			return true;
		}
	}

	return false;
}

void GraphicsPipelineAllocator::Destroy()
{
	if (m_vkDevice != VK_NULL_HANDLE)
	{
		for (const auto& [hash, entry] : m_entries)
		{
			if (entry.pipeline != VK_NULL_HANDLE)
			{
				vkDestroyPipeline(m_vkDevice, entry.pipeline, nullptr);
			}
		}
	}

	m_entries.clear();
	m_vkDevice = VK_NULL_HANDLE;
}

ComputePipelineAllocator::~ComputePipelineAllocator()
{
	Destroy();
}

void ComputePipelineAllocator::Create(VkDevice inDevice)
{
	CHECK_TRUE(inDevice != VK_NULL_HANDLE, "Invalid compute pipeline allocator device!");
	CHECK_TRUE(m_vkDevice == VK_NULL_HANDLE || m_vkDevice == inDevice, "Compute pipeline allocator already uses another device!");

	m_vkDevice = inDevice;
}

auto ComputePipelineAllocator::AllocateComputePipelineWithResult(
	const VkComputePipelineCreateInfo& inCreateInfo,
	VkPipelineCache inCache) -> std::pair<VkPipeline, VkResult>
{
	CHECK_TRUE(m_vkDevice != VK_NULL_HANDLE, "Compute pipeline allocator is not created!");
	const uint64_t hash = HashComputePipelineCreateInfo(inCreateInfo);
	const auto iter = m_mapHashToVkPipeline.find(hash);
	if (iter != m_mapHashToVkPipeline.end())
	{
		return { iter->second, VK_SUCCESS };
	}

	VkPipeline pipeline = VK_NULL_HANDLE;
	const VkResult result = vkCreateComputePipelines(m_vkDevice, inCache, 1, &inCreateInfo, nullptr, &pipeline);
	if (result != VK_SUCCESS)
	{
		return { VK_NULL_HANDLE, result };
	}

	m_mapHashToVkPipeline.emplace(hash, pipeline);
	return { pipeline, VK_SUCCESS };
}

auto ComputePipelineAllocator::AllocateComputePipeline(
	const VkComputePipelineCreateInfo& inCreateInfo,
	VkPipelineCache inCache) -> VkPipeline
{
	auto [pipeline, result] = AllocateComputePipelineWithResult(inCreateInfo, inCache);
	VK_CHECK(result, "Failed to allocate compute pipeline!");

	return pipeline;
}

bool ComputePipelineAllocator::FreeComputePipeline(VkPipeline& inoutPipeline)
{
	if (!HasComputePipeline(inoutPipeline))
	{
		return false;
	}

	inoutPipeline = VK_NULL_HANDLE;
	return true;
}

bool ComputePipelineAllocator::HasComputePipeline(VkPipeline inPipeline) const
{
	if (inPipeline == VK_NULL_HANDLE)
	{
		return false;
	}

	for (const auto& [hash, pipeline] : m_mapHashToVkPipeline)
	{
		if (pipeline == inPipeline)
		{
			return true;
		}
	}

	return false;
}

void ComputePipelineAllocator::Destroy()
{
	if (m_vkDevice != VK_NULL_HANDLE)
	{
		for (auto& [hash, pipeline] : m_mapHashToVkPipeline)
		{
			if (pipeline != VK_NULL_HANDLE)
			{
				vkDestroyPipeline(m_vkDevice, pipeline, nullptr);
			}
		}
	}

	m_mapHashToVkPipeline.clear();
	m_vkDevice = VK_NULL_HANDLE;
}

RayTracingPipelineAllocator::~RayTracingPipelineAllocator()
{
	Destroy();
}

void RayTracingPipelineAllocator::Create(VkDevice inDevice)
{
	CHECK_TRUE(inDevice != VK_NULL_HANDLE, "Invalid ray tracing pipeline allocator device!");
	CHECK_TRUE(m_vkDevice == VK_NULL_HANDLE || m_vkDevice == inDevice, "Ray tracing pipeline allocator already uses another device!");

	m_vkDevice = inDevice;
}

auto RayTracingPipelineAllocator::AllocateRayTracingPipelineWithResult(
	const VkRayTracingPipelineCreateInfoKHR& inCreateInfo,
	VkPipelineCache inCache,
	VkDeferredOperationKHR inDeferredOperation) -> std::pair<VkPipeline, VkResult>
{
	CHECK_TRUE(m_vkDevice != VK_NULL_HANDLE, "Ray tracing pipeline allocator is not created!");
	const uint64_t hash = HashRayTracingPipelineCreateInfo(inCreateInfo);
	const auto iter = m_mapHashToVkPipeline.find(hash);
	if (iter != m_mapHashToVkPipeline.end())
	{
		return { iter->second, VK_SUCCESS };
	}

	VkPipeline pipeline = VK_NULL_HANDLE;
	const VkResult result = vkCreateRayTracingPipelinesKHR(m_vkDevice, inDeferredOperation, inCache, 1, &inCreateInfo, nullptr, &pipeline);
	if (result != VK_SUCCESS)
	{
		return { VK_NULL_HANDLE, result };
	}

	m_mapHashToVkPipeline.emplace(hash, pipeline);
	return { pipeline, VK_SUCCESS };
}

auto RayTracingPipelineAllocator::AllocateRayTracingPipeline(
	const VkRayTracingPipelineCreateInfoKHR& inCreateInfo,
	VkPipelineCache inCache,
	VkDeferredOperationKHR inDeferredOperation) -> VkPipeline
{
	auto [pipeline, result] = AllocateRayTracingPipelineWithResult(inCreateInfo, inCache, inDeferredOperation);
	VK_CHECK(result, "Failed to allocate ray tracing pipeline!");

	return pipeline;
}

bool RayTracingPipelineAllocator::FreeRayTracingPipeline(VkPipeline& inoutPipeline)
{
	if (!HasRayTracingPipeline(inoutPipeline))
	{
		return false;
	}

	inoutPipeline = VK_NULL_HANDLE;
	return true;
}

bool RayTracingPipelineAllocator::HasRayTracingPipeline(VkPipeline inPipeline) const
{
	if (inPipeline == VK_NULL_HANDLE)
	{
		return false;
	}

	for (const auto& [hash, pipeline] : m_mapHashToVkPipeline)
	{
		if (pipeline == inPipeline)
		{
			return true;
		}
	}

	return false;
}

void RayTracingPipelineAllocator::Destroy()
{
	if (m_vkDevice != VK_NULL_HANDLE)
	{
		for (auto& [hash, pipeline] : m_mapHashToVkPipeline)
		{
			if (pipeline != VK_NULL_HANDLE)
			{
				vkDestroyPipeline(m_vkDevice, pipeline, nullptr);
			}
		}
	}

	m_mapHashToVkPipeline.clear();
	m_vkDevice = VK_NULL_HANDLE;
}
