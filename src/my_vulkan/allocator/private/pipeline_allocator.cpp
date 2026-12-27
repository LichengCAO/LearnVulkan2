#include "pipeline_allocator.h"

#include <algorithm>
#include <cstring>
#include <span>
#include <type_traits>

namespace
{
	// This binary key is local to the Device. Encode individual scalar values, never
	// a struct's padding or its temporary pointers. Prefix each variable-length part
	// with its count, and mark optional values so distinct inputs cannot concatenate
	// to the same key. Native handles identify their objects by value.
	struct PipelineKey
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
			CHECK_TRUE(info.pNext == nullptr, "Unsupported pipeline pNext!");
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
			CHECK_TRUE(!count || data, "Missing pipeline array!");
			Add(count);
			return {data, count};
		}

		void Blob(const void* data, size_t size)
		{
			CHECK_TRUE(!size || data, "Missing pipeline data!");
			Add(size);
			if (size) bytes.append(static_cast<const char*>(data), size);
		}

		void Stage(const VkPipelineShaderStageCreateInfo& stage)
		{
			Header(stage);
			Add(stage.stage, stage.module);
			CHECK_TRUE(stage.pName != nullptr, "Missing shader entry point!");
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

		auto DynamicStates(const VkPipelineDynamicStateCreateInfo* state) -> std::span<const VkDynamicState>
		{
			if (!State(state)) return {};
			const auto states = Array(state->dynamicStateCount, state->pDynamicStates);
			for (auto value : states)
				Add(value);
			return states;
		}

		void Stencil(const VkStencilOpState& stencil)
		{
			Add(stencil.failOp, stencil.passOp, stencil.depthFailOp, stencil.compareOp,
				stencil.compareMask, stencil.writeMask, stencil.reference);
		}
	};

	auto MakeGraphicsKey(const VkGraphicsPipelineCreateInfo& info) -> std::string
	{
		PipelineKey key;
		key.bytes.reserve(512);
		key.Header(info);
		for (const auto& stage : key.Array(info.stageCount, info.pStages))
			key.Stage(stage);

		const auto dynamicStates = key.DynamicStates(info.pDynamicState);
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

	auto MakeComputeKey(const VkComputePipelineCreateInfo& info) -> std::string
	{
		PipelineKey key;
		key.bytes.reserve(128);
		key.Header(info);
		key.Stage(info.stage);
		key.Add(info.layout, info.basePipelineHandle, info.basePipelineIndex);
		return std::move(key.bytes);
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

	auto MakeRayTracingKey(const VkRayTracingPipelineCreateInfoKHR& info) -> std::string
	{
		PipelineKey key;
		key.bytes.reserve(256);
		key.Add(info.sType, info.flags);
		// An explicit VK_FALSE node and an absent node have different CLAS validation semantics.
		const auto cluster = GetRayTracingClusterPermission(info.pNext);
		key.Add(cluster.has_value(), cluster.value_or(VK_FALSE));

		for (const auto& stage : key.Array(info.stageCount, info.pStages))
			key.Stage(stage);
		for (const auto& group : key.Array(info.groupCount, info.pGroups))
		{
			CHECK_TRUE(group.pNext == nullptr, "Unsupported ray tracing shader group pNext!");
			CHECK_TRUE(group.pShaderGroupCaptureReplayHandle == nullptr,
				"Unsupported ray tracing shader group capture replay handle!");
			key.Add(group.sType, group.type, group.generalShader, group.closestHitShader,
				group.anyHitShader, group.intersectionShader);
		}

		key.Add(info.maxPipelineRayRecursionDepth);
		key.Add(info.pLibraryInfo != nullptr);
		if (const auto* libraries = info.pLibraryInfo)
		{
			CHECK_TRUE(libraries->pNext == nullptr, "Unsupported pipeline library pNext!");
			key.Add(libraries->sType);
			for (auto library : key.Array(libraries->libraryCount, libraries->pLibraries))
				key.Add(library);
		}
		key.Add(info.pLibraryInterface != nullptr);
		if (const auto* limits = info.pLibraryInterface)
		{
			CHECK_TRUE(limits->pNext == nullptr, "Unsupported ray tracing pipeline interface pNext!");
			key.Add(limits->sType, limits->maxPipelineRayPayloadSize, limits->maxPipelineRayHitAttributeSize);
		}
		key.DynamicStates(info.pDynamicState);
		key.Add(info.layout, info.basePipelineHandle, info.basePipelineIndex);
		return std::move(key.bytes);
	}

	template<class CreatePipeline>
	auto GetOrCreatePipeline(VkDevice device, VulkanDetail::PipelineEntries& entries,
		uint64_t hashMask, std::string key, CreatePipeline create) -> std::pair<VkPipeline, VkResult>
	{
		const uint64_t hash = std::hash<std::string>{}(key) & hashMask;
		const auto [first, last] = entries.equal_range(hash);
		for (auto it = first; it != last; ++it)
		{
			if (it->second.key == key)
				return { it->second.pipeline, VK_SUCCESS };
		}

		VkPipeline pipeline = VK_NULL_HANDLE;
		const VkResult result = create(&pipeline);
		if (result != VK_SUCCESS)
			return { VK_NULL_HANDLE, result };

		try
		{
			entries.emplace(hash, VulkanDetail::PipelineCacheEntry{ std::move(key), pipeline });
		}
		catch (...)
		{
			vkDestroyPipeline(device, pipeline, nullptr);
			throw;
		}
		return { pipeline, VK_SUCCESS };
	}

	auto HasPipeline(const VulkanDetail::PipelineEntries& entries, VkPipeline pipeline) -> bool
	{
		if (pipeline == VK_NULL_HANDLE)
			return false;

		for (const auto& [hash, entry] : entries)
		{
			if (entry.pipeline == pipeline)
				return true;
		}
		return false;
	}

	void DestroyPipelines(VkDevice device, VulkanDetail::PipelineEntries& entries)
	{
		if (device != VK_NULL_HANDLE)
		{
			for (const auto& [hash, entry] : entries)
			{
				if (entry.pipeline != VK_NULL_HANDLE)
					vkDestroyPipeline(device, entry.pipeline, nullptr);
			}
		}
		entries.clear();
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
	return GetOrCreatePipeline(m_vkDevice, m_entries, m_hashMask, MakeGraphicsKey(inCreateInfo),
		[&](VkPipeline* output) -> VkResult
		{
			return vkCreateGraphicsPipelines(m_vkDevice, inCache, 1, &inCreateInfo, nullptr, output);
		});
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
	return HasPipeline(m_entries, inPipeline);
}

void GraphicsPipelineAllocator::Destroy()
{
	DestroyPipelines(m_vkDevice, m_entries);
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
	return GetOrCreatePipeline(m_vkDevice, m_entries, m_hashMask, MakeComputeKey(inCreateInfo),
		[&](VkPipeline* output) -> VkResult
		{
			return vkCreateComputePipelines(m_vkDevice, inCache, 1, &inCreateInfo, nullptr, output);
		});
}

auto ComputePipelineAllocator::AllocateComputePipeline(
	const VkComputePipelineCreateInfo& inCreateInfo,
	VkPipelineCache inCache) -> VkPipeline
{
	auto [pipeline, result] = AllocateComputePipelineWithResult(inCreateInfo, inCache);
	VK_CHECK(result, "Failed to allocate compute pipeline!");

	return pipeline;
}

auto ComputePipelineAllocator::FreeComputePipeline(VkPipeline& inoutPipeline) -> bool
{
	if (!HasComputePipeline(inoutPipeline))
	{
		return false;
	}

	inoutPipeline = VK_NULL_HANDLE;
	return true;
}

auto ComputePipelineAllocator::HasComputePipeline(VkPipeline inPipeline) const -> bool
{
	return HasPipeline(m_entries, inPipeline);
}

void ComputePipelineAllocator::Destroy()
{
	DestroyPipelines(m_vkDevice, m_entries);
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
	return GetOrCreatePipeline(m_vkDevice, m_entries, m_hashMask, MakeRayTracingKey(inCreateInfo),
		[&](VkPipeline* output) -> VkResult
		{
			return vkCreateRayTracingPipelinesKHR(m_vkDevice, inDeferredOperation, inCache,
				1, &inCreateInfo, nullptr, output);
		});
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

auto RayTracingPipelineAllocator::FreeRayTracingPipeline(VkPipeline& inoutPipeline) -> bool
{
	if (!HasRayTracingPipeline(inoutPipeline))
	{
		return false;
	}

	inoutPipeline = VK_NULL_HANDLE;
	return true;
}

auto RayTracingPipelineAllocator::HasRayTracingPipeline(VkPipeline inPipeline) const -> bool
{
	return HasPipeline(m_entries, inPipeline);
}

void RayTracingPipelineAllocator::Destroy()
{
	DestroyPipelines(m_vkDevice, m_entries);
	m_vkDevice = VK_NULL_HANDLE;
}
