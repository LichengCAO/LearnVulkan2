#include "common.h"

#if MY_VULKAN_ENABLE_RENDER_GRAPH

#include "render_graph.h"

#include <algorithm>
#include <unordered_set>

namespace
{
	auto _GetOverlapCount(uint32_t inBase, uint32_t inCount, uint32_t inOtherBase, uint32_t inOtherCount) -> uint32_t
	{
		const uint32_t begin = std::max(inBase, inOtherBase);
		const uint64_t end = std::min(
			static_cast<uint64_t>(inBase) + inCount,
			static_cast<uint64_t>(inOtherBase) + inOtherCount);
		return begin < end ? static_cast<uint32_t>(end - begin) : 0;
	}
}

RenderGraph::ImageSubresourceRange::ImageSubresourceRange(uint32_t inMipLevel, uint32_t inArrayLayer)
{
	baseMipLevel = inMipLevel;
	levelCount = 1;
	baseArrayLayer = inArrayLayer;
	layerCount = 1;
}

auto RenderGraph::ImageSubresourceRange::operator==(const ImageSubresourceRange& inOther) const -> bool
{
	return baseMipLevel == inOther.baseMipLevel &&
		levelCount == inOther.levelCount &&
		baseArrayLayer == inOther.baseArrayLayer &&
		layerCount == inOther.layerCount;
}

auto RenderGraph::ImageSubresourceRange::Overlap(const ImageSubresourceRange& inOther) const -> bool
{
	return _GetOverlapCount(baseMipLevel, levelCount, inOther.baseMipLevel, inOther.levelCount) > 0 &&
		_GetOverlapCount(baseArrayLayer, layerCount, inOther.baseArrayLayer, inOther.layerCount) > 0;
}

auto RenderGraph::ImageSubresourceRange::Intersect(const ImageSubresourceRange& inOther) const -> ImageSubresourceRange
{
	ImageSubresourceRange result;
	result.baseMipLevel = std::max(baseMipLevel, inOther.baseMipLevel);
	result.levelCount = _GetOverlapCount(baseMipLevel, levelCount, inOther.baseMipLevel, inOther.levelCount);
	result.baseArrayLayer = std::max(baseArrayLayer, inOther.baseArrayLayer);
	result.layerCount = _GetOverlapCount(baseArrayLayer, layerCount, inOther.baseArrayLayer, inOther.layerCount);
	CHECK_TRUE(result.levelCount > 0 && result.layerCount > 0, "Cannot intersect non-overlapping image subresource ranges!");
	return result;
}

namespace
{
	auto _MakeEdgeKey(uint32_t inBefore, uint32_t inAfter)->uint64_t
	{
		return (static_cast<uint64_t>(inBefore) << 32u) | static_cast<uint64_t>(inAfter);
	}

	template <typename Usage>
	void _SetStorageAccess(Usage& inoutUsage, RenderGraph::AccessMode inMode)
	{
		using AccessMode = RenderGraph::AccessMode;
		inoutUsage.reads = inMode == AccessMode::Read || inMode == AccessMode::ReadWrite;
		inoutUsage.writes = inMode == AccessMode::Write || inMode == AccessMode::ReadWrite;
		CHECK_TRUE(inoutUsage.reads || inoutUsage.writes, "Invalid render graph storage access mode!");
		inoutUsage.access = (inoutUsage.reads ? VK_ACCESS_2_SHADER_STORAGE_READ_BIT : 0) |
			(inoutUsage.writes ? VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT : 0);
	}

	template <typename FunctionType>
	void _ForEachImageSubresource(
		const RenderGraph::ImageSubresourceRange& inRange,
		FunctionType inFunction)
	{
		const uint32_t layerEnd = inRange.baseArrayLayer + inRange.layerCount;
		const uint32_t mipEnd = inRange.baseMipLevel + inRange.levelCount;
		for (uint32_t layer = inRange.baseArrayLayer; layer < layerEnd; ++layer)
		{
			for (uint32_t mip = inRange.baseMipLevel; mip < mipEnd; ++mip)
			{
				inFunction(mip, layer);
			}
		}
	}

}

auto RenderGraph::_GetQueueType(PassType inType) -> QueueType
{
	switch (inType)
	{
	case PassType::COMPUTE:
		return QueueType::COMPUTE;
	case PassType::GRAPHICS:
	case PassType::RENDER_PASS:
	case PassType::SUBPASS:
		return QueueType::GRAPHICS;
	default:
		CHECK_TRUE(false, "Unsupported render graph pass type!");
		return QueueType::GRAPHICS;
	}
}

auto RenderGraph::ImageInfo::GetWholeSubresourceRange() const -> ImageSubresourceRange
{
	ImageSubresourceRange range;
	range.baseMipLevel = 0;
	range.levelCount = m_mipLevels;
	range.baseArrayLayer = 0;
	range.layerCount = m_arrayLayers;
	return range;
}

auto RenderGraph::ImageInfo::NormalizeSubresourceRange(const ImageSubresourceRange& inRange) const -> ImageSubresourceRange
{
	CHECK_TRUE(inRange.baseMipLevel < m_mipLevels, "Render graph image subresource mip range is out of bounds!");
	CHECK_TRUE(inRange.baseArrayLayer < m_arrayLayers, "Render graph image subresource array layer range is out of bounds!");

	const uint32_t remainingMipLevels = m_mipLevels - inRange.baseMipLevel;
	const uint32_t remainingArrayLayers = m_arrayLayers - inRange.baseArrayLayer;
	ImageSubresourceRange result = inRange;
	if (result.levelCount == 0 || result.levelCount == VK_REMAINING_MIP_LEVELS)
	{
		result.levelCount = remainingMipLevels;
	}
	if (result.layerCount == 0 || result.layerCount == VK_REMAINING_ARRAY_LAYERS)
	{
		result.layerCount = remainingArrayLayers;
	}

	CHECK_TRUE(result.levelCount <= remainingMipLevels, "Render graph image subresource mip range is out of bounds!");
	CHECK_TRUE(result.layerCount <= remainingArrayLayers, "Render graph image subresource array layer range is out of bounds!");
	return result;
}

auto RenderGraph::BuildResult::IsValid() const -> bool
{
	return valid;
}

auto RenderGraph::BuildResult::GetPassCount() const -> size_t
{
	return passes.size();
}

auto RenderGraph::BuildResult::GetPass(PassIndex inPassIndex) const -> const PassRecord&
{
	CHECK_TRUE(inPassIndex < passes.size(), "Invalid render graph build result pass index!");
	return passes[inPassIndex];
}

auto RenderGraph::BuildResult::GetSubmitBatchCount() const -> size_t
{
	return submitBatches.size();
}

auto RenderGraph::BuildResult::GetSubmitBatch(uint32_t inSubmitIndex) const -> const SubmitBatch&
{
	CHECK_TRUE(inSubmitIndex < submitBatches.size(), "Invalid render graph build result submit batch index!");
	return submitBatches[inSubmitIndex];
}

auto RenderGraph::BuildResult::GetBufferSubmitBoundary(BufferIndex inBufferIndex) const -> const SubmitBoundary&
{
	CHECK_TRUE(inBufferIndex < bufferBoundaries.size(), "Invalid render graph buffer submit boundary index!");
	return bufferBoundaries[inBufferIndex];
}

auto RenderGraph::BuildResult::GetImageSubmitBoundary(ImageIndex inImageIndex) const -> const SubmitBoundary&
{
	CHECK_TRUE(inImageIndex < imageBoundaries.size(), "Invalid render graph image submit boundary index!");
	return imageBoundaries[inImageIndex];
}

auto RenderGraph::BuildResult::GetBufferCount() const -> size_t
{
	return buffers.size();
}

auto RenderGraph::BuildResult::GetImageCount() const -> size_t
{
	return images.size();
}

auto RenderGraph::BuildResult::GetBufferInfo(BufferIndex inBufferIndex) const -> const BufferInfo&
{
	CHECK_TRUE(inBufferIndex < buffers.size(), "Invalid render graph build result buffer index!");
	return buffers[inBufferIndex];
}

auto RenderGraph::BuildResult::GetImageInfo(ImageIndex inImageIndex) const -> const ImageInfo&
{
	CHECK_TRUE(inImageIndex < images.size(), "Invalid render graph build result image index!");
	return images[inImageIndex];
}

auto RenderGraph::BuildResult::GetBufferIndex(const std::string& inName) const -> BufferIndex
{
	const auto iter = nameToBuffer.find(inName);
	CHECK_TRUE(iter != nameToBuffer.end(), "Render graph build result buffer name is not registered!");
	return iter->second;
}

auto RenderGraph::BuildResult::GetImageIndex(const std::string& inName) const -> ImageIndex
{
	const auto iter = nameToImage.find(inName);
	CHECK_TRUE(iter != nameToImage.end(), "Render graph build result image name is not registered!");
	return iter->second;
}

auto RenderGraph::BuildResult::GetPassIndex(const std::string& inName) const -> PassIndex
{
	const auto iter = nameToPass.find(inName);
	CHECK_TRUE(iter != nameToPass.end(), "Render graph build result pass name is not registered!");
	return iter->second;
}

auto RenderGraph::BuildResult::GetImageAccessState(
	PassIndex inPassIndex,
	ImageIndex inImageIndex,
	const ImageSubresourceRange& inSubresourceRange) const -> AccessState
{
	CHECK_TRUE(inPassIndex < passes.size(), "Invalid render graph image usage pass index!");
	const ImageSubresourceRange range = GetImageInfo(inImageIndex).NormalizeSubresourceRange(inSubresourceRange);

	AccessState state;
	bool found = false;
	const PassRecord& pass = passes[inPassIndex];
	for (const ImageUsage& usage : pass.imageUsages)
	{
		if (usage.imageIndex != inImageIndex)
		{
			continue;
		}
		if (!usage.subresourceRange.Overlap(range))
		{
			continue;
		}

		if (!found)
		{
			state.layout = usage.layout;
			found = true;
		}
		else
		{
			CHECK_TRUE(state.layout == usage.layout, "Render graph image has multiple layouts in the same pass!");
		}

		state.stage |= usage.stage;
		state.access |= usage.access;
		state.reads |= usage.reads;
		state.writes |= usage.writes;
	}

	CHECK_TRUE(found, "Render graph image usage is missing!");
	CHECK_TRUE(state.stage != 0, "Render graph image usage stage cannot be empty!");
	return state;
}

auto RenderGraph::BuildResult::GetBufferAccessState(PassIndex inPassIndex, BufferIndex inBufferIndex) const -> AccessState
{
	CHECK_TRUE(inPassIndex < passes.size(), "Invalid render graph buffer usage pass index!");

	AccessState state;
	bool found = false;
	const PassRecord& pass = passes[inPassIndex];
	for (const BufferUsage& usage : pass.bufferUsages)
	{
		if (usage.bufferIndex != inBufferIndex)
		{
			continue;
		}

		state.stage |= usage.stage;
		state.access |= usage.access;
		state.reads |= usage.reads;
		state.writes |= usage.writes;
		found = true;
	}

	CHECK_TRUE(found, "Render graph buffer usage is missing!");
	CHECK_TRUE(state.stage != 0, "Render graph buffer usage stage cannot be empty!");
	return state;
}

auto RenderGraph::_ToStageFlags(VkPipelineStageFlags2 inStage) -> VkPipelineStageFlags
{
	// Synchronization2 retains the legacy bits at their original positions.
	// Only narrow the explicit allowlist. Even a mixed mask must convert in full.
	constexpr VkPipelineStageFlags2 directStages =
		VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
		VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
		VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT | VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
		VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
		VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
		VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT | VK_PIPELINE_STAGE_2_HOST_BIT |
#if defined(VK_EXT_mesh_shader)
		VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
#endif
#if defined(VK_KHR_ray_tracing_pipeline)
		VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
#endif
#if defined(VK_KHR_acceleration_structure)
		VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
#endif
		VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	constexpr VkPipelineStageFlags2 transferStages =
		VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_RESOLVE_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT |
		VK_PIPELINE_STAGE_2_CLEAR_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
	CHECK_TRUE((inStage & ~(directStages | transferStages)) == 0, "Unsupported render graph pipeline stage!");
	auto result = static_cast<VkPipelineStageFlags>(inStage & directStages);
	if (inStage & transferStages) result |= VK_PIPELINE_STAGE_TRANSFER_BIT;
	return result;
}

auto RenderGraph::_ToAccessFlags(VkAccessFlags2 inAccess) -> VkAccessFlags
{
	constexpr VkAccessFlags2 directAccess =
		VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT |
		VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
		VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
		VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
		VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT |
#if defined(VK_KHR_acceleration_structure)
		VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
#endif
		VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
	constexpr VkAccessFlags2 shaderReads =
		VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT;
	constexpr VkAccessFlags2 shaderWrites = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
	CHECK_TRUE((inAccess & ~(directAccess | shaderReads | shaderWrites)) == 0, "Unsupported render graph access!");
	auto result = static_cast<VkAccessFlags>(inAccess & directAccess);
	if (inAccess & shaderReads) result |= VK_ACCESS_SHADER_READ_BIT;
	if (inAccess & shaderWrites) result |= VK_ACCESS_SHADER_WRITE_BIT;
	return result;
}

auto RenderGraph::BuildResult::GetBarrierMasks(const BarrierPlan& inPlan,
	VkPipelineStageFlags2 inExternalStage, VkAccessFlags2 inExternalAccess, VkImageLayout inExternalLayout) const -> BarrierMasks
{
	const bool entering = inPlan.before == INVALID_INDEX;
	const bool leaving = inPlan.after == INVALID_INDEX;
	CHECK_TRUE(inPlan.external ? entering != leaving : !leaving && (!entering || inPlan.resourceType == ResourceType::IMAGE),
		"Invalid render graph barrier endpoints!");
	CHECK_TRUE(inPlan.external || (inExternalStage == 0 && inExternalAccess == 0 && inExternalLayout == VK_IMAGE_LAYOUT_UNDEFINED),
		"An internal render graph barrier cannot have external state!");
	CHECK_TRUE(inExternalStage != 0 || inExternalAccess == 0, "External access requires a pipeline stage!");
	if (inPlan.external && leaving && inPlan.resourceType == ResourceType::IMAGE)
	{
		const bool initialOnly = inExternalLayout == VK_IMAGE_LAYOUT_UNDEFINED ||
#if defined(VK_EXT_zero_initialize_device_memory)
			inExternalLayout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT ||
#endif
			inExternalLayout == VK_IMAGE_LAYOUT_PREINITIALIZED;
		CHECK_TRUE(!initialOnly, "Invalid external image leaving layout!");
	}

	auto getState = [&](PassIndex inPass) -> AccessState
	{
		if (inPass != INVALID_INDEX)
		{
			return inPlan.resourceType == ResourceType::IMAGE
				? GetImageAccessState(inPass, inPlan.image, inPlan.subresourceRange)
				: GetBufferAccessState(inPass, inPlan.buffer);
		}
		// Legacy pipeline barriers require nonzero masks even for an empty scope.
		AccessState state;
		state.stage = inExternalStage != 0 ? inExternalStage :
			(entering ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT);
		state.access = inExternalAccess;
		state.layout = inExternalLayout;
		return state;
	};
	const AccessState src = getState(inPlan.before);
	AccessState dst = getState(inPlan.after);
	if (inPlan.firstGraphWrite != INVALID_INDEX && inExternalAccess != 0)
	{
		const AccessState write = getState(inPlan.firstGraphWrite);
		dst.stage |= write.stage;
		dst.access |= write.access;
	}
	const VkImageLayout oldLayout = inPlan.oldLayout.value_or(src.layout);
	const HazardType hazard = !entering && !src.writes ? HazardType::WAR : (dst.writes ? HazardType::WAW : HazardType::RAW);
	const bool memory = inPlan.external || _NeedsMemoryDependency(hazard, oldLayout, dst.layout);
	return { _ToStageFlags(src.stage | inPlan.extraSrcStage), _ToStageFlags(dst.stage | inPlan.extraDstStage),
		_ToAccessFlags((memory ? src.access : 0) | inPlan.extraSrcAccess),
		_ToAccessFlags((memory ? dst.access : 0) | inPlan.extraDstAccess), oldLayout, dst.layout };
}

auto RenderGraph::_NeedsMemoryDependency(HazardType inHazard, VkImageLayout inOldLayout, VkImageLayout inNewLayout) -> bool
{
	if (inOldLayout != inNewLayout)
	{
		return true;
	}

	return inHazard != HazardType::WAR;
}

auto RenderGraph::BufferInfo::IsAliasCompatible(const BufferInfo& inOther) const -> bool
{
	return m_size == inOther.m_size &&
		m_usage == inOther.m_usage &&
		m_memoryProperty == inOther.m_memoryProperty &&
		m_sharingMode == inOther.m_sharingMode &&
		m_optAlignment == inOther.m_optAlignment;
}

auto RenderGraph::ImageInfo::IsAliasCompatible(const ImageInfo& inOther) const -> bool
{
	return m_usage == inOther.m_usage &&
		m_type == inOther.m_type &&
		m_optWidth == inOther.m_optWidth &&
		m_optHeight == inOther.m_optHeight &&
		m_optDepth == inOther.m_optDepth &&
		m_mipLevels == inOther.m_mipLevels &&
		m_arrayLayers == inOther.m_arrayLayers &&
		m_optFormat == inOther.m_optFormat &&
		m_optTiling == inOther.m_optTiling &&
		m_optMemoryProperty == inOther.m_optMemoryProperty &&
		m_optSampleCount == inOther.m_optSampleCount;
}

void RenderGraph::PassInfo::SetNeverCull(bool inNeverCull)
{
	m_neverCull = inNeverCull;
}

void RenderGraph::PassInfo::AddSampledImage(
	const std::string& inName,
	VkPipelineStageFlags2 inReadStage,
	const ImageSubresourceRange& inRange)
{
	CHECK_TRUE(!inName.empty(), "Sampled image name cannot be empty!");
	CHECK_TRUE(inReadStage != 0, "Sampled image read stage cannot be empty!");

	ImageUsage usage;
	usage.image = inName;
	usage.subresourceRange = inRange;
	usage.type = ResourceUsageType::SAMPLED_IMAGE;
	usage.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	usage.stage = inReadStage;
	usage.access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
	usage.reads = true;
	m_imageUsages.push_back(usage);
}

void RenderGraph::PassInfo::AddStorageImage(
	const std::string& inName,
	VkPipelineStageFlags2 inStage,
	const ImageSubresourceRange& inRange,
	AccessMode inAccessMode)
{
	CHECK_TRUE(!inName.empty(), "Storage image name cannot be empty!");
	CHECK_TRUE(inStage != 0, "Storage image stage cannot be empty!");

	ImageUsage usage;
	usage.image = inName;
	usage.subresourceRange = inRange;
	usage.type = ResourceUsageType::STORAGE_IMAGE;
	usage.layout = VK_IMAGE_LAYOUT_GENERAL;
	usage.stage = inStage;
	_SetStorageAccess(usage, inAccessMode);
	m_imageUsages.push_back(usage);
}

void RenderGraph::PassInfo::AddDescriptorUniformBuffer(const std::string& inName, VkPipelineStageFlags2 inReadStage)
{
	CHECK_TRUE(!inName.empty(), "Uniform buffer name cannot be empty!");
	CHECK_TRUE(inReadStage != 0, "Uniform buffer read stage cannot be empty!");

	BufferUsage usage;
	usage.buffer = inName;
	usage.stage = inReadStage;
	usage.access = VK_ACCESS_2_UNIFORM_READ_BIT;
	usage.reads = true;
	m_bufferUsages.push_back(usage);
}

void RenderGraph::PassInfo::AddDescriptorStorageBuffer(
	const std::string& inName,
	VkPipelineStageFlags2 inStage,
	AccessMode inAccessMode)
{
	CHECK_TRUE(!inName.empty(), "Storage buffer name cannot be empty!");
	CHECK_TRUE(inStage != 0, "Storage buffer stage cannot be empty!");

	BufferUsage usage;
	usage.buffer = inName;
	usage.stage = inStage;
	_SetStorageAccess(usage, inAccessMode);
	m_bufferUsages.push_back(usage);
}

void RenderGraph::AttachmentPassInfo::AddColorAttachment(
	uint32_t inLocation,
	const std::string& inName,
	const AttachmentInfo& inAttachmentInfo)
{
	CHECK_TRUE(!inName.empty(), "Color attachment image name cannot be empty!");
	for (const ImageUsage& existing : m_imageUsages)
	{
		CHECK_TRUE(
			existing.type != ResourceUsageType::COLOR_ATTACHMENT || existing.attachmentSlot != inLocation,
			"Color attachment location is already used!");
	}

	ImageUsage usage;
	usage.image = inName;
	usage.subresourceRange = inAttachmentInfo.m_subresourceRange;
	usage.type = ResourceUsageType::COLOR_ATTACHMENT;
	usage.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	usage.stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	usage.access = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
	usage.reads = inAttachmentInfo.m_loadOp == VK_ATTACHMENT_LOAD_OP_LOAD;
	usage.writes = true;
	if (usage.reads)
	{
		usage.access |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
	}
	usage.attachmentSlot = inLocation;
	usage.loadOp = inAttachmentInfo.m_loadOp;
	usage.storeOp = inAttachmentInfo.m_storeOp;
	usage.clearColor = inAttachmentInfo.m_clearColor;
	m_imageUsages.push_back(usage);
}

void RenderGraph::AttachmentPassInfo::SetDepthStencilAttachment(
	const std::string& inName,
	const AttachmentInfo& inAttachmentInfo)
{
	CHECK_TRUE(!inName.empty(), "Depth stencil attachment image name cannot be empty!");
	for (const ImageUsage& existing : m_imageUsages)
	{
		CHECK_TRUE(
			existing.type != ResourceUsageType::DEPTH_STENCIL_ATTACHMENT,
			"A pass can only have one depth stencil attachment!");
	}

	ImageUsage usage;
	usage.image = inName;
	usage.subresourceRange = inAttachmentInfo.m_subresourceRange;
	usage.type = ResourceUsageType::DEPTH_STENCIL_ATTACHMENT;
	usage.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	usage.stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
	usage.access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	usage.reads = inAttachmentInfo.m_loadOp == VK_ATTACHMENT_LOAD_OP_LOAD ||
		inAttachmentInfo.m_stencilLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD;
	usage.writes = true;
	if (usage.reads)
	{
		usage.access |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
	}
	usage.loadOp = inAttachmentInfo.m_loadOp;
	usage.storeOp = inAttachmentInfo.m_storeOp;
	usage.stencilLoadOp = inAttachmentInfo.m_stencilLoadOp;
	usage.stencilStoreOp = inAttachmentInfo.m_stencilStoreOp;
	usage.clearDepthStencil = inAttachmentInfo.m_clearDepthStencil;
	m_imageUsages.push_back(usage);
}

void RenderGraph::AttachmentPassInfo::SetResolveAttachment(
	uint32_t inLocation,
	const std::string& inName,
	const AttachmentInfo& inAttachmentInfo)
{
	CHECK_TRUE(!inName.empty(), "Resolve attachment image name cannot be empty!");
	CHECK_TRUE(
		inAttachmentInfo.m_loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE &&
		inAttachmentInfo.m_stencilLoadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE,
		"Resolve attachments cannot load or clear previous contents!");
	for (const ImageUsage& existing : m_imageUsages)
	{
		CHECK_TRUE(
			existing.type != ResourceUsageType::RESOLVE_ATTACHMENT || existing.attachmentSlot != inLocation,
			"Resolve attachment location is already used!");
	}

	ImageUsage usage;
	usage.image = inName;
	usage.subresourceRange = inAttachmentInfo.m_subresourceRange;
	usage.type = ResourceUsageType::RESOLVE_ATTACHMENT;
	usage.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	usage.stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	usage.access = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
	usage.writes = true;
	usage.attachmentSlot = inLocation;
	usage.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	usage.storeOp = inAttachmentInfo.m_storeOp;
	m_imageUsages.push_back(usage);
}

auto RenderGraph::_GetBufferIndex(const std::string& inName) const -> BufferIndex
{
	CHECK_TRUE(!inName.empty(), "Render graph buffer name cannot be empty!");
	const auto iter = m_nameToBuffer.find(inName);
	CHECK_TRUE(iter != m_nameToBuffer.end(), "Render graph buffer name is not registered!");
	return iter->second;
}

auto RenderGraph::_GetImageIndex(const std::string& inName) const -> ImageIndex
{
	CHECK_TRUE(!inName.empty(), "Render graph image name cannot be empty!");
	const auto iter = m_nameToImage.find(inName);
	CHECK_TRUE(iter != m_nameToImage.end(), "Render graph image name is not registered!");
	return iter->second;
}

auto RenderGraph::_GetPassIndex(const std::string& inName) const -> PassIndex
{
	CHECK_TRUE(!inName.empty(), "Render graph pass name cannot be empty!");
	const auto iter = m_nameToPass.find(inName);
	CHECK_TRUE(iter != m_nameToPass.end(), "Render graph pass name is not registered!");
	return iter->second;
}

void RenderGraph::_InvalidateBuild()
{
	m_built = false;
	m_buildResult = {};
}

auto RenderGraph::_CreateBuildContext() const -> BuildContext
{
	BuildContext context;
	context.passes = m_passes;
	context.imageInfos = m_images;
	context.bufferInfos = m_buffers;
	context.nameToImage = m_nameToImage;
	context.nameToBuffer = m_nameToBuffer;
	context.extraDependencies = m_extraDependencies;
	context.enableResourceAliasing = m_enableResourceAliasing;
	context.logicalToPhysicalImages.resize(context.imageInfos.size());
	context.logicalToPhysicalBuffers.resize(context.bufferInfos.size());
	for (ImageIndex index = 0; index < context.logicalToPhysicalImages.size(); ++index)
	{
		context.logicalToPhysicalImages[index] = index;
	}
	for (BufferIndex index = 0; index < context.logicalToPhysicalBuffers.size(); ++index)
	{
		context.logicalToPhysicalBuffers[index] = index;
	}

	for (const PassRecord& pass : context.passes)
	{
		for (const ImageUsage& usage : pass.imageUsages)
		{
			const auto imageIter = context.nameToImage.find(usage.image);
			CHECK_TRUE(imageIter != context.nameToImage.end(), "Render graph image name is not registered!");
			VkImageUsageFlags inferredUsage = 0;
			switch (usage.type)
			{
			case ResourceUsageType::SAMPLED_IMAGE:
				inferredUsage = VK_IMAGE_USAGE_SAMPLED_BIT;
				break;
			case ResourceUsageType::STORAGE_IMAGE:
				inferredUsage = VK_IMAGE_USAGE_STORAGE_BIT;
				break;
			case ResourceUsageType::COLOR_ATTACHMENT:
			case ResourceUsageType::RESOLVE_ATTACHMENT:
				inferredUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
				break;
			case ResourceUsageType::DEPTH_STENCIL_ATTACHMENT:
				inferredUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
				break;
			default:
				break;
			}
			context.imageInfos[imageIter->second].m_usage |= inferredUsage;
		}
	}
	return context;
}

void RenderGraph::AddBuffer(const std::string& inName, const RenderGraph::BufferInfo& inBufferInfo)
{
	CHECK_TRUE(!inName.empty(), "Render graph buffer name cannot be empty!");
	CHECK_TRUE(m_nameToBuffer.find(inName) == m_nameToBuffer.end(), "Render graph buffer name already exists!");
	CHECK_TRUE(inBufferInfo.m_external || inBufferInfo.m_usage != 0, "Internal render graph buffer must have usages!");

	const BufferIndex index = static_cast<BufferIndex>(m_buffers.size());
	BufferInfo info = inBufferInfo;
	info.m_name = inName;
	m_buffers.push_back(info);
	m_nameToBuffer.emplace(inName, index);
	_InvalidateBuild();
}

void RenderGraph::AddImage(const std::string& inName, const RenderGraph::ImageInfo& inImageInfo)
{
	CHECK_TRUE(!inName.empty(), "Render graph image name cannot be empty!");
	CHECK_TRUE(m_nameToImage.find(inName) == m_nameToImage.end(), "Render graph image name already exists!");
	const ImageIndex index = static_cast<ImageIndex>(m_images.size());
	ImageInfo info = inImageInfo;
	info.m_name = inName;
	m_images.push_back(info);
	m_nameToImage.emplace(inName, index);
	_InvalidateBuild();
}

void RenderGraph::AddPass(const std::string& inName, const RenderGraph::PassInfo& inPassInfo)
{
	CHECK_TRUE(!inName.empty(), "Render graph pass name cannot be empty!");
	CHECK_TRUE(m_nameToPass.find(inName) == m_nameToPass.end(), "Render graph pass name already exists!");

	PassRecord record;
	record.name = inName;
	record.type = inPassInfo.GetType();
	record.queue = _GetQueueType(record.type);
	record.neverCull = inPassInfo.m_neverCull;
	record.imageUsages = inPassInfo.m_imageUsages;
	record.bufferUsages = inPassInfo.m_bufferUsages;

	if (record.type == PassType::RENDER_PASS || record.type == PassType::SUBPASS)
	{
		bool hasAttachment = false;
		std::unordered_set<uint32_t> colorSlots;
		std::unordered_set<uint32_t> resolveSlots;
		for (const ImageUsage& usage : record.imageUsages)
		{
			if (usage.type == ResourceUsageType::COLOR_ATTACHMENT)
			{
				hasAttachment = true;
				colorSlots.insert(usage.attachmentSlot);
			}
			else if (usage.type == ResourceUsageType::DEPTH_STENCIL_ATTACHMENT)
			{
				hasAttachment = true;
			}
			else if (usage.type == ResourceUsageType::RESOLVE_ATTACHMENT)
			{
				hasAttachment = true;
				resolveSlots.insert(usage.attachmentSlot);
			}
		}
		CHECK_TRUE(hasAttachment, "A graph-managed render pass must declare at least one attachment!");
		for (uint32_t resolveSlot : resolveSlots)
		{
			CHECK_TRUE(colorSlots.contains(resolveSlot), "Resolve attachment has no color attachment at the same location!");
		}
	}

	for (ImageUsage& usage : record.imageUsages)
	{
		_GetImageIndex(usage.image);
	}
	for (BufferUsage& usage : record.bufferUsages)
	{
		_GetBufferIndex(usage.buffer);
	}

	const PassIndex index = static_cast<PassIndex>(m_passes.size());
	m_passes.push_back(record);
	m_nameToPass.emplace(inName, index);
	_InvalidateBuild();
}

void RenderGraph::AddExtraPassDependency(const std::string& inHappensSooner, const std::string& inHappensLater)
{
	const PassIndex sooner = _GetPassIndex(inHappensSooner);
	const PassIndex later = _GetPassIndex(inHappensLater);
	CHECK_TRUE(sooner != later, "A render graph pass cannot depend on itself!");

	DependencyEdge edge;
	edge.before = sooner;
	edge.after = later;
	m_extraDependencies.push_back(edge);
	_InvalidateBuild();
}

void RenderGraph::EnableResourceAliasing(bool inEnable)
{
	if (m_enableResourceAliasing == inEnable)
	{
		return;
	}

	m_enableResourceAliasing = inEnable;
	_InvalidateBuild();
}

void RenderGraph::_ResolvePassUsages(BuildContext& inoutContext) const
{
	inoutContext.images.assign(inoutContext.imageInfos.size(), {});
	inoutContext.buffers.assign(inoutContext.bufferInfos.size(), {});
	for (const BufferInfo& buffer : inoutContext.bufferInfos)
	{
		CHECK_TRUE(buffer.m_external || buffer.m_sharingMode == VK_SHARING_MODE_EXCLUSIVE,
			"Internal render graph buffers require exclusive sharing mode!");
	}
	for (PassRecord& pass : inoutContext.passes)
	{
		for (ImageUsage& usage : pass.imageUsages)
		{
			const auto imageIter = inoutContext.nameToImage.find(usage.image);
			CHECK_TRUE(imageIter != inoutContext.nameToImage.end(), "Render graph image name is not registered!");
			const ImageIndex imageIndex = imageIter->second;
			usage.imageIndex = imageIndex;
			CHECK_TRUE(imageIndex < inoutContext.imageInfos.size(), "Render graph image index is invalid!");
			const ImageInfo& imageInfo = inoutContext.imageInfos[imageIndex];
			CHECK_TRUE(
				!imageInfo.m_external || imageInfo.m_externalAccessQueue == pass.queue,
				"External render graph image can only be accessed from its declared queue!");
			usage.subresourceRange = imageInfo.NormalizeSubresourceRange(usage.subresourceRange);
		}
		for (BufferUsage& usage : pass.bufferUsages)
		{
			const auto bufferIter = inoutContext.nameToBuffer.find(usage.buffer);
			CHECK_TRUE(bufferIter != inoutContext.nameToBuffer.end(), "Render graph buffer name is not registered!");
			usage.bufferIndex = bufferIter->second;
			CHECK_TRUE(usage.bufferIndex < inoutContext.bufferInfos.size(), "Render graph buffer index is invalid!");
			const BufferInfo& bufferInfo = inoutContext.bufferInfos[usage.bufferIndex];
			CHECK_TRUE(
				!bufferInfo.m_external || bufferInfo.m_externalAccessQueue == pass.queue,
				"External render graph buffer can only be accessed from its declared queue!");
		}
	}

	for (PassIndex passIndex = 0; passIndex < inoutContext.passes.size(); ++passIndex)
	{
		const PassRecord& pass = inoutContext.passes[passIndex];
		for (const ImageUsage& usage : pass.imageUsages)
		{
			const ImageIndex imageIndex = usage.imageIndex;
			inoutContext.images[imageIndex].usages.push_back(BuildContext::ImageUsageRef{ passIndex, usage });
		}
		for (const BufferUsage& usage : pass.bufferUsages)
		{
			const BufferIndex bufferIndex = usage.bufferIndex;
			inoutContext.buffers[bufferIndex].usages.push_back(BuildContext::BufferUsageRef{ passIndex, usage });
		}
	}
}

void RenderGraph::_BuildPassDependencies(BuildContext& inoutContext, bool inForCulling) const
{
	struct PassAccess
	{
		PassIndex pass;
		VkAccessFlags2 access = 0;
		bool reads = false;
		bool writes = false;
		bool loadsAttachment = false;
	};

	for (PassRecord& pass : inoutContext.passes)
	{
		pass.adjacency.clear();
	}
	std::unordered_set<uint64_t> edgeSet;
	auto funcAddEdge = [&](PassIndex inBefore, PassIndex inAfter)
	{
		if (edgeSet.insert(_MakeEdgeKey(inBefore, inAfter)).second)
		{
			inoutContext.passes[inBefore].adjacency.push_back(inAfter);
		}
	};

	std::vector<PassAccess> accesses;
	auto funcAddAccess = [&](const auto& inRef) -> PassAccess&
	{
		if (accesses.empty() || accesses.back().pass != inRef.pass)
		{
			accesses.push_back({ inRef.pass });
		}
		PassAccess& access = accesses.back();
		access.access |= inRef.access;
		access.reads |= inRef.reads;
		access.writes |= inRef.writes;
		return access;
	};

	std::vector<PassAccess> pendingReaders;
	auto funcLinkAccesses = [&](bool inExternal, bool inIsImage)
	{
		const auto firstWriter = std::find_if(accesses.begin(), accesses.end(), [](const PassAccess& inAccess)
		{
			return inAccess.writes;
		});
		PassIndex lastWriter = INVALID_INDEX;
		pendingReaders.clear();

		for (const PassAccess& access : accesses)
		{
			const bool readsStorage = (access.access & VK_ACCESS_2_SHADER_STORAGE_READ_BIT) != 0;
			if (access.reads)
			{
				if (lastWriter != INVALID_INDEX)
				{
					funcAddEdge(lastWriter, access.pass);
				}
				else if (!inExternal)
				{
					CHECK_TRUE(!access.loadsAttachment,
						"Internal render graph attachment cannot use LOAD before it is written!");
					if (!access.writes && firstWriter != accesses.end())
					{
						funcAddEdge(firstWriter->pass, access.pass);
					}
					else if (!access.writes)
					{
						CHECK_TRUE(!inIsImage, "Internal render graph image cannot be read before it is written!");
						CHECK_TRUE(!readsStorage, "Internal render graph buffer cannot be read before it is written!");
					}
				}
			}

			if (!access.writes)
			{
				if (lastWriter != INVALID_INDEX || inExternal || readsStorage)
				{
					pendingReaders.push_back(access);
				}
				continue;
			}

			const bool storageOverwrite = !access.reads && (access.access & VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT) != 0;
			if (lastWriter != INVALID_INDEX && !access.reads && (!inForCulling || !storageOverwrite))
			{
				funcAddEdge(lastWriter, access.pass);
			}
			// A forward-bound storage read consumes the first writer's result, before the next write.
			if (lastWriter != INVALID_INDEX || inExternal)
			{
				for (const PassAccess& reader : pendingReaders)
				{
					const bool storageReadOnly = reader.access == VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
					if (!inForCulling || (!storageOverwrite && !storageReadOnly))
					{
						funcAddEdge(reader.pass, access.pass);
					}
				}
				pendingReaders.clear();
			}
			lastWriter = access.pass;
		}
	};

	for (ImageIndex imageIndex = 0; imageIndex < inoutContext.images.size(); ++imageIndex)
	{
		const ImageInfo& imageInfo = inoutContext.imageInfos[imageIndex];
		const auto& refs = inoutContext.images[imageIndex].usages;
		const ImageSubresourceRange imageRange = imageInfo.GetWholeSubresourceRange();
		CHECK_TRUE(imageRange.levelCount > 0 && imageRange.layerCount > 0,
			"Render graph image must have mip levels and array layers!");
		CHECK_TRUE(imageRange.layerCount <= UINT32_MAX / imageRange.levelCount,
			"Render graph image subresource count is too large!");
		_ForEachImageSubresource(imageRange, [&](uint32_t inMipLevel, uint32_t inArrayLayer)
		{
			const ImageSubresourceRange subresourceRange(inMipLevel, inArrayLayer);
			accesses.clear();
			for (const BuildContext::ImageUsageRef& ref : refs)
			{
				if (ref.subresourceRange.Overlap(subresourceRange))
				{
					PassAccess& access = funcAddAccess(ref);
					access.loadsAttachment |= ref.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD ||
						ref.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD;
				}
			}
			funcLinkAccesses(imageInfo.m_external, true);
		});
	}

	for (BufferIndex bufferIndex = 0; bufferIndex < inoutContext.buffers.size(); ++bufferIndex)
	{
		accesses.clear();
		for (const BuildContext::BufferUsageRef& ref : inoutContext.buffers[bufferIndex].usages)
		{
			funcAddAccess(ref);
		}
		funcLinkAccesses(inoutContext.bufferInfos[bufferIndex].m_external, false);
	}
	for (const DependencyEdge& edge : inoutContext.extraDependencies)
	{
		if (inForCulling || inoutContext.passes[edge.after].active)
		{
			funcAddEdge(edge.before, edge.after);
		}
	}
}

void RenderGraph::_CullPasses(BuildContext& inContext) const
{
	for (PassRecord& pass : inContext.passes)
	{
		pass.active = false;
	}

	std::vector<std::vector<PassIndex>> reverseAdjacency(inContext.passes.size());
	for (PassIndex beforeIndex = 0; beforeIndex < inContext.passes.size(); ++beforeIndex)
	{
		for (PassIndex afterIndex : inContext.passes[beforeIndex].adjacency)
		{
			CHECK_TRUE(afterIndex < inContext.passes.size(), "Invalid render graph dependency edge!");
			reverseAdjacency[afterIndex].push_back(beforeIndex);
		}
	}

	std::vector<PassIndex> stack;
	auto funcMarkActive = [&](PassIndex inPassIndex)
	{
		CHECK_TRUE(inPassIndex < inContext.passes.size(), "Invalid render graph cull root pass!");
		if (inContext.passes[inPassIndex].active)
		{
			return;
		}

		inContext.passes[inPassIndex].active = true;
		stack.push_back(inPassIndex);
	};

	for (BufferIndex bufferIndex = 0; bufferIndex < inContext.buffers.size(); ++bufferIndex)
	{
		if (!inContext.bufferInfos[bufferIndex].m_external)
		{
			continue;
		}

		for (const BuildContext::BufferUsageRef& ref : inContext.buffers[bufferIndex].usages)
		{
			funcMarkActive(ref.pass);
		}
	}

	for (ImageIndex imageIndex = 0; imageIndex < inContext.images.size(); ++imageIndex)
	{
		if (!inContext.imageInfos[imageIndex].m_external)
		{
			continue;
		}

		for (const BuildContext::ImageUsageRef& ref : inContext.images[imageIndex].usages)
		{
			funcMarkActive(ref.pass);
		}
	}

	for (PassIndex passIndex = 0; passIndex < inContext.passes.size(); ++passIndex)
	{
		if (inContext.passes[passIndex].neverCull)
		{
			funcMarkActive(passIndex);
		}
	}

	while (!stack.empty())
	{
		const PassIndex passIndex = stack.back();
		stack.pop_back();

		for (PassIndex dependency : reverseAdjacency[passIndex])
		{
			funcMarkActive(dependency);
		}
	}

	auto funcIsActive = [&](PassIndex inPassIndex)->bool
	{
		return inPassIndex < inContext.passes.size() && inContext.passes[inPassIndex].active;
	};

	for (BuildContext::ImageRecord& image : inContext.images)
	{
		auto& refs = image.usages;
		refs.erase(
			std::remove_if(
				refs.begin(),
				refs.end(),
				[&](const BuildContext::ImageUsageRef& inRef)
				{
					return !funcIsActive(inRef.pass);
				}),
			refs.end());
	}

	for (BuildContext::BufferRecord& buffer : inContext.buffers)
	{
		auto& refs = buffer.usages;
		refs.erase(
			std::remove_if(
				refs.begin(),
				refs.end(),
				[&](const BuildContext::BufferUsageRef& inRef)
				{
					return !funcIsActive(inRef.pass);
				}),
			refs.end());
	}
}

void RenderGraph::_BuildScheduleAndBatches(BuildContext& inContext, BuildResult& inoutResult) const
{
	struct RenderPassMergeInfo
	{
		std::vector<std::string> attachmentViews;
		std::vector<std::string> colorAttachmentViews;
		std::vector<std::string> depthAttachmentViews;
		std::vector<ImageIndex> attachmentImages;
		std::vector<ImageIndex> nonAttachmentImages;
		std::vector<BufferIndex> nonAttachmentBuffers;
		std::vector<ImageIndex> writtenImages;
		std::vector<ImageIndex> writtenNonAttachmentImages;
		std::vector<BufferIndex> writtenBuffers;
	};

	struct PassBuildRef
	{
		uint32_t indegree = 0;
		uint32_t sortFactor = 100u;
		uint32_t downstreamStageRank = 100u;
		uint32_t downstreamDependCount = 0;
		RenderPassMergeInfo renderPassMergeInfo;
		uint32_t batchAffinity = 1u;
	};

	constexpr uint32_t DEFAULT_STAGE_RANK = 100u;
	auto funcGetStageRank = [](VkPipelineStageFlags2 inStage) -> uint32_t
	{
		if (inStage == 0)
		{
			return DEFAULT_STAGE_RANK;
		}

		if (inStage & VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT) return 0u;
		if (inStage & VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT) return 1u;
		if (inStage & VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT) return 2u;
		if (inStage & VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT) return 3u;
		if (inStage & VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT) return 4u;
		if (inStage & VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT) return 5u;
		if (inStage & VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT) return 6u;
#if defined(VK_EXT_mesh_shader)
		if (inStage & VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT) return 7u;
		if (inStage & VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT) return 8u;
#endif
		if (inStage & VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT) return 9u;
		if (inStage & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) return 10u;
		if (inStage & VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT) return 11u;
		if (inStage & VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT) return 12u;
		if (inStage & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) return 13u;
		if (inStage & VK_PIPELINE_STAGE_2_COPY_BIT) return 14u;
		if (inStage & VK_PIPELINE_STAGE_2_RESOLVE_BIT) return 15u;
		if (inStage & VK_PIPELINE_STAGE_2_BLIT_BIT) return 16u;
		if (inStage & VK_PIPELINE_STAGE_2_CLEAR_BIT) return 17u;
		if (inStage & VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT) return 18u;
		if (inStage & VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT) return 19u;
		if (inStage & VK_PIPELINE_STAGE_2_HOST_BIT) return 20u;
		if (inStage & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT) return 3u;
		if (inStage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) return 0u;
		return DEFAULT_STAGE_RANK;
	};

	auto funcGetPassStageRank = [&](PassIndex inPassIndex) -> uint32_t
	{
		const PassRecord& pass = inContext.passes[inPassIndex];
		uint32_t rank = DEFAULT_STAGE_RANK;

		for (const ImageUsage& usage : pass.imageUsages)
		{
			rank = std::min(rank, funcGetStageRank(usage.stage));
		}
		for (const BufferUsage& usage : pass.bufferUsages)
		{
			rank = std::min(rank, funcGetStageRank(usage.stage));
		}

		if (rank == DEFAULT_STAGE_RANK)
		{
			rank = pass.type == PassType::COMPUTE ? funcGetStageRank(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) : funcGetStageRank(VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT);
		}

		return rank;
	};

	auto funcIsBatchableSubpass = [&](PassIndex inPassIndex) -> bool
	{
		const PassRecord& pass = inContext.passes[inPassIndex];
		return pass.type == PassType::SUBPASS;
	};

	auto funcSortUnique = [](auto& inValues)
	{
		std::sort(inValues.begin(), inValues.end());
		inValues.erase(std::unique(inValues.begin(), inValues.end()), inValues.end());
	};

	auto funcBuildRenderPassMergeInfo = [&](PassIndex inPassIndex) -> RenderPassMergeInfo
	{
		const PassRecord& pass = inContext.passes[inPassIndex];
		RenderPassMergeInfo info;
		if (!funcIsBatchableSubpass(inPassIndex))
		{
			return info;
		}

		auto funcMakeViewToken = [](const ImageUsage& inUsage)->std::string
		{
			const ImageSubresourceRange& range = inUsage.subresourceRange;
			return std::to_string(inUsage.imageIndex) + ":" +
				std::to_string(range.baseMipLevel) + ":" + std::to_string(range.levelCount) + ":" +
				std::to_string(range.baseArrayLayer) + ":" + std::to_string(range.layerCount);
		};

		for (const ImageUsage& usage : pass.imageUsages)
		{
			const ImageIndex imageIndex = usage.imageIndex;
			if (usage.writes)
			{
				info.writtenImages.push_back(imageIndex);
				if (usage.type != ResourceUsageType::COLOR_ATTACHMENT &&
					usage.type != ResourceUsageType::DEPTH_STENCIL_ATTACHMENT &&
					usage.type != ResourceUsageType::RESOLVE_ATTACHMENT)
				{
					info.writtenNonAttachmentImages.push_back(imageIndex);
				}
			}

			if (usage.type == ResourceUsageType::COLOR_ATTACHMENT ||
					usage.type == ResourceUsageType::DEPTH_STENCIL_ATTACHMENT ||
					usage.type == ResourceUsageType::RESOLVE_ATTACHMENT)
			{
				info.attachmentImages.push_back(imageIndex);
				// Attachment identity includes the normalized mip/layer range. Roles are checked
				// pairwise when a candidate is considered for the current managed group.
				const std::string viewToken = funcMakeViewToken(usage);
				info.attachmentViews.push_back(viewToken);

				if (usage.type == ResourceUsageType::DEPTH_STENCIL_ATTACHMENT)
				{
					info.depthAttachmentViews.push_back(viewToken);
				}
				else
				{
					info.colorAttachmentViews.push_back(viewToken);
				}
			}
			else
			{
				info.nonAttachmentImages.push_back(imageIndex);
			}
		}

		for (const BufferUsage& usage : pass.bufferUsages)
		{
			const BufferIndex bufferIndex = usage.bufferIndex;
			info.nonAttachmentBuffers.push_back(bufferIndex);
			if (usage.writes)
			{
				info.writtenBuffers.push_back(bufferIndex);
			}
		}

		funcSortUnique(info.attachmentViews);
		funcSortUnique(info.colorAttachmentViews);
		funcSortUnique(info.depthAttachmentViews);
		funcSortUnique(info.attachmentImages);
		funcSortUnique(info.nonAttachmentImages);
		funcSortUnique(info.nonAttachmentBuffers);
		funcSortUnique(info.writtenImages);
		funcSortUnique(info.writtenNonAttachmentImages);
		funcSortUnique(info.writtenBuffers);
		return info;
	};

	auto funcHasIntersection = [](const auto& inLeft, const auto& inRight) -> bool
	{
		auto left = inLeft.begin();
		auto right = inRight.begin();
		while (left != inLeft.end() && right != inRight.end())
		{
			if (*left < *right)
			{
				++left;
			}
			else if (*right < *left)
			{
				++right;
			}
			else
			{
				return true;
			}
		}
		return false;
	};

	std::vector<PassBuildRef> passRefs(inContext.passes.size());
	std::vector<std::vector<PassIndex>> submitPassBatches;

	auto funcCanMergeSubpasses = [&](PassIndex inPrev, PassIndex inNext) -> bool
	{
		if (!funcIsBatchableSubpass(inPrev) || !funcIsBatchableSubpass(inNext))
		{
			return false;
		}

		if (inContext.passes[inPrev].queue != QueueType::GRAPHICS ||
			inContext.passes[inNext].queue != QueueType::GRAPHICS ||
			inContext.passes[inPrev].queue != inContext.passes[inNext].queue)
		{
			return false;
		}

		const RenderPassMergeInfo& prev = passRefs[inPrev].renderPassMergeInfo;
		const RenderPassMergeInfo& next = passRefs[inNext].renderPassMergeInfo;
		auto funcIsAttachmentUsage = [](const ImageUsage& inUsage)->bool
		{
			return inUsage.type == ResourceUsageType::COLOR_ATTACHMENT ||
				inUsage.type == ResourceUsageType::DEPTH_STENCIL_ATTACHMENT ||
				inUsage.type == ResourceUsageType::RESOLVE_ATTACHMENT;
		};
		for (const ImageUsage& prevUsage : inContext.passes[inPrev].imageUsages)
		{
			if (!funcIsAttachmentUsage(prevUsage))
			{
				continue;
			}
			for (const ImageUsage& nextUsage : inContext.passes[inNext].imageUsages)
			{
				if (!funcIsAttachmentUsage(nextUsage) || prevUsage.imageIndex != nextUsage.imageIndex ||
					!prevUsage.subresourceRange.Overlap(nextUsage.subresourceRange))
				{
					continue;
				}
				if (prevUsage.subresourceRange != nextUsage.subresourceRange || prevUsage.type != nextUsage.type)
				{
					return false;
				}
			}
		}

		if (!prev.depthAttachmentViews.empty() &&
			!next.depthAttachmentViews.empty() &&
			prev.depthAttachmentViews != next.depthAttachmentViews)
		{
			return false;
		}

		if (funcHasIntersection(prev.depthAttachmentViews, next.colorAttachmentViews) ||
			funcHasIntersection(prev.colorAttachmentViews, next.depthAttachmentViews))
		{
			return false;
		}

		for (const ImageUsage& nextUsage : inContext.passes[inNext].imageUsages)
		{
			if (nextUsage.loadOp != VK_ATTACHMENT_LOAD_OP_CLEAR &&
				nextUsage.stencilLoadOp != VK_ATTACHMENT_LOAD_OP_CLEAR)
			{
				continue;
			}
			for (const ImageUsage& prevUsage : inContext.passes[inPrev].imageUsages)
			{
				const bool prevIsAttachment =
					prevUsage.type == ResourceUsageType::COLOR_ATTACHMENT ||
					prevUsage.type == ResourceUsageType::DEPTH_STENCIL_ATTACHMENT ||
					prevUsage.type == ResourceUsageType::RESOLVE_ATTACHMENT;
				if (prevIsAttachment && prevUsage.imageIndex == nextUsage.imageIndex &&
					prevUsage.subresourceRange == nextUsage.subresourceRange)
				{
					return false;
				}
			}
		}

		if (funcHasIntersection(next.nonAttachmentImages, prev.writtenImages))
		{
			return false;
		}

		if (funcHasIntersection(next.writtenNonAttachmentImages, prev.nonAttachmentImages))
		{
			return false;
		}

		if (funcHasIntersection(next.attachmentImages, prev.nonAttachmentImages))
		{
			return false;
		}

		if (funcHasIntersection(next.attachmentImages, prev.writtenNonAttachmentImages))
		{
			return false;
		}

		if (funcHasIntersection(next.nonAttachmentBuffers, prev.writtenBuffers))
		{
			return false;
		}

		if (funcHasIntersection(next.writtenBuffers, prev.nonAttachmentBuffers))
		{
			return false;
		}

		return true;
	};

	auto funcCanMergeIntoRenderPassBatch = [&](const std::vector<PassIndex>& inBatch, PassIndex inCandidate) -> bool
	{
		if (!funcIsBatchableSubpass(inCandidate) || inBatch.empty())
		{
			return false;
		}

		for (PassIndex index : inBatch)
		{
			if (!funcCanMergeSubpasses(index, inCandidate))
			{
				return false;
			}
		}
		return true;
	};

	auto funcHasAttachmentOverlapWithBatch = [&](const std::vector<PassIndex>& inBatch, PassIndex inCandidate) -> bool
	{
		const RenderPassMergeInfo& candidate = passRefs[inCandidate].renderPassMergeInfo;
		for (PassIndex index : inBatch)
		{
			if (funcHasIntersection(passRefs[index].renderPassMergeInfo.attachmentViews, candidate.attachmentViews))
			{
				return true;
			}
		}
		return false;
	};

	for (PassIndex beforeIndex = 0; beforeIndex < inContext.passes.size(); ++beforeIndex)
	{
		for (PassIndex afterIndex : inContext.passes[beforeIndex].adjacency)
		{
			++passRefs[afterIndex].indegree;
		}
	}

	for (PassIndex index = 0; index < inContext.passes.size(); ++index)
	{
		PassBuildRef& ref = passRefs[index];
		ref.renderPassMergeInfo = funcBuildRenderPassMergeInfo(index);
		ref.downstreamDependCount = static_cast<uint32_t>(inContext.passes[index].adjacency.size());

		for (PassIndex next : inContext.passes[index].adjacency)
		{
			ref.downstreamStageRank = std::min(ref.downstreamStageRank, funcGetPassStageRank(next));
		}
		if (ref.downstreamStageRank == DEFAULT_STAGE_RANK)
		{
			ref.downstreamStageRank = funcGetPassStageRank(index);
		}
		ref.sortFactor = ref.downstreamStageRank;
	}

	auto funcSortReady = [&](std::vector<PassIndex>& inReady)
	{
		std::stable_sort(inReady.begin(), inReady.end(), [&](PassIndex inLeft, PassIndex inRight)
		{
			const PassBuildRef& left = passRefs[inLeft];
			const PassBuildRef& right = passRefs[inRight];
			if (left.sortFactor != right.sortFactor)
			{
				return left.sortFactor < right.sortFactor;
			}
			if (left.downstreamDependCount != right.downstreamDependCount)
			{
				return left.downstreamDependCount > right.downstreamDependCount;
			}
			return inLeft < inRight;
		});
	};

	auto funcSortGraphicsReady = [&](std::vector<PassIndex>& inReady, const std::vector<PassIndex>& inActiveRenderPassBatch)
	{
		for (PassIndex index : inReady)
		{
			PassBuildRef& ref = passRefs[index];
			if (!funcIsBatchableSubpass(index) || inActiveRenderPassBatch.empty())
			{
				ref.batchAffinity = 1u;
			}
			else if (funcCanMergeIntoRenderPassBatch(inActiveRenderPassBatch, index))
			{
				ref.batchAffinity = funcHasAttachmentOverlapWithBatch(inActiveRenderPassBatch, index) ? 0u : 2u;
			}
			else
			{
				ref.batchAffinity = 3u;
			}
		}

		std::stable_sort(inReady.begin(), inReady.end(), [&](PassIndex inLeft, PassIndex inRight)
		{
			const PassBuildRef& left = passRefs[inLeft];
			const PassBuildRef& right = passRefs[inRight];
			if (left.batchAffinity != right.batchAffinity)
			{
				return left.batchAffinity < right.batchAffinity;
			}
			if (left.sortFactor != right.sortFactor)
			{
				return left.sortFactor < right.sortFactor;
			}
			if (left.downstreamDependCount != right.downstreamDependCount)
			{
				return left.downstreamDependCount > right.downstreamDependCount;
			}
			return inLeft < inRight;
		});
	};

	auto funcFineSortQueue = [&](const std::vector<PassIndex>& inPasses, QueueType inQueue) -> std::vector<PassIndex>
	{
		std::unordered_set<PassIndex> passSet(inPasses.begin(), inPasses.end());
		std::vector<uint32_t> localIndegrees(inContext.passes.size(), 0);
		for (PassIndex index : inPasses)
		{
			for (PassIndex next : inContext.passes[index].adjacency)
			{
				if (passSet.find(next) != passSet.end())
				{
					++localIndegrees[next];
				}
			}
		}

		std::vector<PassIndex> ready;
		for (PassIndex index : inPasses)
		{
			if (localIndegrees[index] == 0)
			{
				ready.push_back(index);
			}
		}

		std::vector<PassIndex> sorted;
		std::vector<PassIndex> activeRenderPassBatch;
		while (!ready.empty())
		{
			if (inQueue == QueueType::GRAPHICS)
			{
				funcSortGraphicsReady(ready, activeRenderPassBatch);
			}
			else
			{
				funcSortReady(ready);
			}

			std::swap(ready.front(), ready.back());
			const PassIndex index = ready.back();
			ready.pop_back();
			sorted.push_back(index);

			if (inQueue == QueueType::GRAPHICS && funcIsBatchableSubpass(index))
			{
				if (!activeRenderPassBatch.empty() && funcCanMergeIntoRenderPassBatch(activeRenderPassBatch, index))
				{
					activeRenderPassBatch.push_back(index);
				}
				else
				{
					activeRenderPassBatch = { index };
				}
			}
			else
			{
				activeRenderPassBatch.clear();
			}

			for (PassIndex next : inContext.passes[index].adjacency)
			{
				if (passSet.find(next) == passSet.end())
				{
					continue;
				}
				CHECK_TRUE(localIndegrees[next] > 0, "Invalid render graph local dependency indegree!");
				--localIndegrees[next];
				if (localIndegrees[next] == 0)
				{
					ready.push_back(next);
				}
			}
		}

		CHECK_TRUE(sorted.size() == inPasses.size(), "Render graph submit batch has a local dependency cycle!");
		return sorted;
	};

	uint32_t activePassCount = 0;
	std::vector<PassIndex> ready;
	for (PassIndex index = 0; index < inContext.passes.size(); ++index)
	{
		if (index < inContext.passes.size() && inContext.passes[index].active)
		{
			++activePassCount;
		}
		else
		{
			continue;
		}

		if (passRefs[index].indegree == 0)
		{
			ready.push_back(index);
		}
	}

	submitPassBatches.clear();
	uint32_t scheduledPassCount = 0;
	while (!ready.empty())
	{
		// Build one coarse submit window at a time. Passes that are ready and do not need to wait
		// on a cross-queue producer from this same window stay in the current window. If a pass is
		// unlocked by such a producer, it becomes ready for the next window instead, where a queue
		// semaphore boundary can be inserted between the producer and consumer.
		std::vector<PassIndex> currentReady = std::move(ready);
		std::vector<PassIndex> nextSubmitReady;
		std::vector<PassIndex> submitPasses;
		std::vector<bool> deferToNextSubmit(inContext.passes.size(), false);

		while (!currentReady.empty())
		{
			funcSortReady(currentReady);
			std::swap(currentReady.front(), currentReady.back());
			const PassIndex index = currentReady.back();
			currentReady.pop_back();
			submitPasses.push_back(index);
			++scheduledPassCount;

			for (PassIndex next : inContext.passes[index].adjacency)
			{
				CHECK_TRUE(passRefs[next].indegree > 0, "Invalid render graph dependency indegree!");
				const bool isQueueSyncEdge = inContext.passes[index].queue != inContext.passes[next].queue;
				// Defer only consumers of cross-queue producers that were scheduled in this window.
				// Cross-queue producers themselves should not be held back just because they will
				// signal another queue later; starting them early preserves async overlap.
				deferToNextSubmit[next] = deferToNextSubmit[next] || isQueueSyncEdge;
				--passRefs[next].indegree;
				if (passRefs[next].indegree == 0)
				{
					if (deferToNextSubmit[next])
					{
						nextSubmitReady.push_back(next);
					}
					else
					{
						currentReady.push_back(next);
					}
				}
			}
		}

		CHECK_TRUE(!submitPasses.empty(), "Render graph submit batch cannot be empty!");
		submitPassBatches.push_back(std::move(submitPasses));
		ready = std::move(nextSubmitReady);
	}

	CHECK_TRUE(scheduledPassCount == activePassCount, "Render graph has a dependency cycle!");

	for (const std::vector<PassIndex>& submitPasses : submitPassBatches)
	{
		SubmitBatch submitBatch;
		std::vector<PassIndex> graphicsPasses;
		std::vector<PassIndex> computePasses;
		for (PassIndex index : submitPasses)
		{
			if (inContext.passes[index].queue == QueueType::GRAPHICS)
			{
				graphicsPasses.push_back(index);
			}
			else
			{
				computePasses.push_back(index);
			}
		}

		const std::vector<PassIndex> sortedGraphicsPasses = funcFineSortQueue(graphicsPasses, QueueType::GRAPHICS);
		const std::vector<PassIndex> sortedComputePasses = funcFineSortQueue(computePasses, QueueType::COMPUTE);

		auto funcCreateGroup = [&](QueueType inQueue, std::vector<PassIndex> inPasses) -> SubmitBatch::PassGroupPlan
		{
			CHECK_TRUE(!inPasses.empty(), "Render graph pass group cannot be empty!");

			SubmitBatch::PassGroupPlan group;
			group.queue = inQueue;
			group.managedRenderPass = inQueue == QueueType::GRAPHICS &&
				(inContext.passes[inPasses.front()].type == PassType::RENDER_PASS ||
				 inContext.passes[inPasses.front()].type == PassType::SUBPASS);
			group.passes = std::move(inPasses);
			return group;
		};

		for (PassIndex index : sortedGraphicsPasses)
		{
			if (funcIsBatchableSubpass(index))
			{
				if (!submitBatch.graphicsGroups.empty() &&
					funcCanMergeIntoRenderPassBatch(submitBatch.graphicsGroups.back().passes, index))
				{
					submitBatch.graphicsGroups.back().passes.push_back(index);
					submitBatch.graphicsGroups.back().managedRenderPass = true;
				}
				else
				{
					submitBatch.graphicsGroups.push_back(funcCreateGroup(QueueType::GRAPHICS, { index }));
				}
			}
			else
			{
				submitBatch.graphicsGroups.push_back(funcCreateGroup(QueueType::GRAPHICS, { index }));
			}
		}

		for (PassIndex index : sortedComputePasses)
		{
			submitBatch.computeGroups.push_back(funcCreateGroup(QueueType::COMPUTE, { index }));
		}

		inoutResult.submitBatches.push_back(std::move(submitBatch));
	}
}

auto RenderGraph::_OrderCrossQueueAccesses(BuildContext& inoutContext, const BuildResult& inSchedule) const -> bool
{
	std::vector<uint32_t> passOrder(inoutContext.passes.size(), INVALID_INDEX);
	uint32_t nextOrder = 0;
	for (const SubmitBatch& batch : inSchedule.submitBatches)
	{
		batch.ForEachGroup([&](const SubmitBatch::PassGroupPlan& group)
		{
			for (PassIndex pass : group.passes)
			{
				passOrder[pass] = nextOrder++;
			}
		});
	}

	bool addedDependencies = false;
	std::vector<PassIndex> uses;
	auto funcOrderUses = [&]()
	{
		if (uses.empty())
		{
			return;
		}
		const QueueType firstQueue = inoutContext.passes[uses.front()].queue;
		if (std::none_of(uses.begin(), uses.end(), [&](PassIndex pass) -> bool
		{
			return inoutContext.passes[pass].queue != firstQueue;
		}))
		{
			return;
		}

		// Keep the preliminary order for this resource, including which uses bracket
		// a handoff. All added edges point forward in the existing topological order.
		std::sort(uses.begin(), uses.end(), [&](PassIndex lhs, PassIndex rhs) -> bool
		{
			return passOrder[lhs] < passOrder[rhs];
		});
		uses.erase(std::unique(uses.begin(), uses.end()), uses.end());
		for (size_t index = 1; index < uses.size(); ++index)
		{
			auto& successors = inoutContext.passes[uses[index - 1]].adjacency;
			if (std::find(successors.begin(), successors.end(), uses[index]) == successors.end())
			{
				successors.push_back(uses[index]);
				addedDependencies = true;
			}
		}
	};

	for (const BuildContext::BufferRecord& buffer : inoutContext.buffers)
	{
		uses.clear();
		for (const auto& ref : buffer.usages)
		{
			uses.push_back(ref.pass);
		}
		funcOrderUses();
	}
	for (ImageIndex image = 0; image < inoutContext.images.size(); ++image)
	{
		const auto& refs = inoutContext.images[image].usages;
		if (refs.empty() || std::none_of(refs.begin(), refs.end(), [&](const auto& ref) -> bool
		{
			return inoutContext.passes[ref.pass].queue != inoutContext.passes[refs.front().pass].queue;
		}))
		{
			continue;
		}
		_ForEachImageSubresource(inoutContext.imageInfos[image].GetWholeSubresourceRange(),
			[&](uint32_t mip, uint32_t layer)
		{
			uses.clear();
			const ImageSubresourceRange cell(mip, layer);
			for (const auto& ref : refs)
			{
				if (ref.subresourceRange.Overlap(cell))
				{
					uses.push_back(ref.pass);
				}
			}
			funcOrderUses();
		});
	}
	return addedDependencies;
}

void RenderGraph::_BuildResourceAliases(BuildContext& inoutContext, const BuildResult& inResult) const
{
	struct ResourceLifetime
	{
		uint32_t firstGroup = INVALID_INDEX;
		uint32_t lastGroup = 0;
		QueueType queue = QueueType::GRAPHICS;
		bool active = false;
		bool hasQueue = false;
		bool multiQueue = false;
	};

	inoutContext.bufferAliasRoots.resize(inoutContext.bufferInfos.size());
	for (BufferIndex index = 0; index < inoutContext.bufferAliasRoots.size(); ++index)
	{
		inoutContext.bufferAliasRoots[index] = index;
	}
	inoutContext.imageAliasRoots.resize(inoutContext.imageInfos.size());
	for (ImageIndex index = 0; index < inoutContext.imageAliasRoots.size(); ++index)
	{
		inoutContext.imageAliasRoots[index] = index;
	}

	if (!inoutContext.enableResourceAliasing)
	{
		return;
	}

	std::vector<uint32_t> passToGroup(inoutContext.passes.size(), INVALID_INDEX);
	uint32_t groupIndex = 0;
	for (const SubmitBatch& submitBatch : inResult.submitBatches)
	{
		submitBatch.ForEachGroup([&](const SubmitBatch::PassGroupPlan& group)
		{
			for (PassIndex passIndex : group.passes)
			{
				CHECK_TRUE(passIndex < passToGroup.size(), "Invalid render graph scheduled pass index!");
				CHECK_TRUE(passToGroup[passIndex] == INVALID_INDEX, "Render graph pass is scheduled more than once!");
				passToGroup[passIndex] = groupIndex;
			}
			++groupIndex;
		});
	}

	auto funcApplyPass = [&](ResourceLifetime& inoutLifetime, PassIndex inPassIndex)
	{
		CHECK_TRUE(inPassIndex < passToGroup.size(), "Invalid render graph resource usage pass index!");
		const uint32_t useGroup = passToGroup[inPassIndex];
		CHECK_TRUE(useGroup != INVALID_INDEX, "Render graph active resource usage pass is not scheduled!");

		inoutLifetime.active = true;
		inoutLifetime.firstGroup = std::min(inoutLifetime.firstGroup, useGroup);
		inoutLifetime.lastGroup = std::max(inoutLifetime.lastGroup, useGroup);

		const QueueType queue = inoutContext.passes[inPassIndex].queue;
		if (!inoutLifetime.hasQueue)
		{
			inoutLifetime.queue = queue;
			inoutLifetime.hasQueue = true;
		}
		else if (inoutLifetime.queue != queue)
		{
			inoutLifetime.multiQueue = true;
		}
	};

	std::vector<ResourceLifetime> bufferLifetimes(inoutContext.bufferInfos.size());
	for (BufferIndex bufferIndex = 0; bufferIndex < inoutContext.buffers.size(); ++bufferIndex)
	{
		for (const BuildContext::BufferUsageRef& ref : inoutContext.buffers[bufferIndex].usages)
		{
			funcApplyPass(bufferLifetimes[bufferIndex], ref.pass);
		}
	}

	std::vector<ResourceLifetime> imageLifetimes(inoutContext.imageInfos.size());
	for (ImageIndex imageIndex = 0; imageIndex < inoutContext.images.size(); ++imageIndex)
	{
		for (const BuildContext::ImageUsageRef& ref : inoutContext.images[imageIndex].usages)
		{
			funcApplyPass(imageLifetimes[imageIndex], ref.pass);
		}
	}

	auto funcBuildAliases = [&](auto& inoutRoots, const auto& inInfos, const std::vector<ResourceLifetime>& inLifetimes, auto inDescriptorsMatch)
	{
		using Index = typename std::decay_t<decltype(inoutRoots)>::value_type;

		struct Candidate
		{
			Index index = INVALID_INDEX;
			uint32_t firstGroup = INVALID_INDEX;
			uint32_t lastGroup = INVALID_INDEX;
		};

		struct ActiveRoot
		{
			Index root = INVALID_INDEX;
			uint32_t lastGroup = INVALID_INDEX;
		};

		std::vector<Candidate> candidates;
		candidates.reserve(inInfos.size());
		for (Index index = 0; index < inInfos.size(); ++index)
		{
			const ResourceLifetime& lifetime = inLifetimes[index];
			if (inInfos[index].m_external || !lifetime.active || lifetime.multiQueue)
			{
				continue;
			}

			Candidate candidate;
			candidate.index = index;
			candidate.firstGroup = lifetime.firstGroup;
			candidate.lastGroup = lifetime.lastGroup;
			candidates.push_back(candidate);
		}

		std::stable_sort(candidates.begin(), candidates.end(), [](const Candidate& inLeft, const Candidate& inRight)
		{
			if (inLeft.firstGroup != inRight.firstGroup)
			{
				return inLeft.firstGroup < inRight.firstGroup;
			}
			return inLeft.index < inRight.index;
		});

		std::vector<ActiveRoot> activeRoots;
		std::vector<Index> freeRoots;
		for (const Candidate& candidate : candidates)
		{
			for (auto iter = activeRoots.begin(); iter != activeRoots.end();)
			{
				if (iter->lastGroup < candidate.firstGroup)
				{
					freeRoots.push_back(iter->root);
					iter = activeRoots.erase(iter);
				}
				else
				{
					++iter;
				}
			}

			const ResourceLifetime& candidateLifetime = inLifetimes[candidate.index];
			auto aliasIter = std::find_if(freeRoots.begin(), freeRoots.end(), [&](Index inRoot)
			{
				const ResourceLifetime& rootLifetime = inLifetimes[inRoot];
				return rootLifetime.hasQueue &&
					rootLifetime.queue == candidateLifetime.queue &&
					inDescriptorsMatch(inRoot, candidate.index);
			});

			Index root = candidate.index;
			if (aliasIter != freeRoots.end())
			{
				root = *aliasIter;
				freeRoots.erase(aliasIter);
				inoutRoots[candidate.index] = root;
			}

			ActiveRoot activeRoot;
			activeRoot.root = root;
			activeRoot.lastGroup = candidate.lastGroup;
			activeRoots.push_back(activeRoot);
		}
	};

	funcBuildAliases(
		inoutContext.bufferAliasRoots,
		inoutContext.bufferInfos,
		bufferLifetimes,
		[&](BufferIndex inLeft, BufferIndex inRight)
		{
			return inoutContext.bufferInfos[inLeft].IsAliasCompatible(inoutContext.bufferInfos[inRight]);
		});
	funcBuildAliases(
		inoutContext.imageAliasRoots,
		inoutContext.imageInfos,
		imageLifetimes,
		[&](ImageIndex inLeft, ImageIndex inRight)
		{
			return inoutContext.imageInfos[inLeft].IsAliasCompatible(inoutContext.imageInfos[inRight]);
		});
}

void RenderGraph::_MaterializeResourceAliases(BuildContext& inoutContext) const
{
	CHECK_TRUE(!inoutContext.aliasesMaterialized, "Render graph aliases are already materialized!");
	CHECK_TRUE(
		inoutContext.bufferAliasRoots.size() == inoutContext.bufferInfos.size(),
		"Render graph buffer alias mapping size is invalid!");
	CHECK_TRUE(
		inoutContext.imageAliasRoots.size() == inoutContext.imageInfos.size(),
		"Render graph image alias mapping size is invalid!");
	for (BufferIndex index = 0; index < inoutContext.bufferAliasRoots.size(); ++index)
	{
		const BufferIndex root = inoutContext.bufferAliasRoots[index];
		CHECK_TRUE(root < inoutContext.bufferAliasRoots.size(), "Render graph buffer alias root is invalid!");
		CHECK_TRUE(inoutContext.bufferAliasRoots[root] == root, "Render graph buffer alias mapping is not canonical!");
	}
	for (ImageIndex index = 0; index < inoutContext.imageAliasRoots.size(); ++index)
	{
		const ImageIndex root = inoutContext.imageAliasRoots[index];
		CHECK_TRUE(root < inoutContext.imageAliasRoots.size(), "Render graph image alias root is invalid!");
		CHECK_TRUE(inoutContext.imageAliasRoots[root] == root, "Render graph image alias mapping is not canonical!");
	}

	inoutContext.logicalToPhysicalBuffers.assign(inoutContext.bufferInfos.size(), INVALID_INDEX);
	inoutContext.logicalToPhysicalImages.assign(inoutContext.imageInfos.size(), INVALID_INDEX);

	std::vector<BufferInfo> physicalBuffers;
	std::vector<ImageInfo> physicalImages;
	std::vector<BufferIndex> rootToPhysicalBuffer(inoutContext.bufferInfos.size(), INVALID_INDEX);
	std::vector<ImageIndex> rootToPhysicalImage(inoutContext.imageInfos.size(), INVALID_INDEX);

	for (BufferIndex logicalIndex = 0; logicalIndex < inoutContext.bufferInfos.size(); ++logicalIndex)
	{
		const BufferIndex root = inoutContext.bufferAliasRoots[logicalIndex];
		CHECK_TRUE(root < inoutContext.bufferInfos.size(), "Render graph buffer alias root is invalid!");
		if (rootToPhysicalBuffer[root] == INVALID_INDEX)
		{
			rootToPhysicalBuffer[root] = static_cast<BufferIndex>(physicalBuffers.size());
			physicalBuffers.push_back(inoutContext.bufferInfos[root]);
		}
		inoutContext.logicalToPhysicalBuffers[logicalIndex] = rootToPhysicalBuffer[root];
	}

	for (ImageIndex logicalIndex = 0; logicalIndex < inoutContext.imageInfos.size(); ++logicalIndex)
	{
		const ImageIndex root = inoutContext.imageAliasRoots[logicalIndex];
		CHECK_TRUE(root < inoutContext.imageInfos.size(), "Render graph image alias root is invalid!");
		if (rootToPhysicalImage[root] == INVALID_INDEX)
		{
			rootToPhysicalImage[root] = static_cast<ImageIndex>(physicalImages.size());
			physicalImages.push_back(inoutContext.imageInfos[root]);
		}
		inoutContext.logicalToPhysicalImages[logicalIndex] = rootToPhysicalImage[root];
	}

	for (auto& [name, index] : inoutContext.nameToBuffer)
	{
		CHECK_TRUE(index < inoutContext.logicalToPhysicalBuffers.size(), "Render graph named buffer index is invalid!");
		index = inoutContext.logicalToPhysicalBuffers[index];
	}
	for (auto& [name, index] : inoutContext.nameToImage)
	{
		CHECK_TRUE(index < inoutContext.logicalToPhysicalImages.size(), "Render graph named image index is invalid!");
		index = inoutContext.logicalToPhysicalImages[index];
	}

	for (PassRecord& pass : inoutContext.passes)
	{
		for (ImageUsage& usage : pass.imageUsages)
		{
			CHECK_TRUE(
				usage.imageIndex < inoutContext.logicalToPhysicalImages.size(),
				"Render graph image usage index is invalid before alias materialization!");
			usage.imageIndex = inoutContext.logicalToPhysicalImages[usage.imageIndex];
		}
		for (BufferUsage& usage : pass.bufferUsages)
		{
			CHECK_TRUE(
				usage.bufferIndex < inoutContext.logicalToPhysicalBuffers.size(),
				"Render graph buffer usage index is invalid before alias materialization!");
			usage.bufferIndex = inoutContext.logicalToPhysicalBuffers[usage.bufferIndex];
		}
	}

	inoutContext.bufferInfos = std::move(physicalBuffers);
	inoutContext.imageInfos = std::move(physicalImages);
	inoutContext.buffers.assign(inoutContext.bufferInfos.size(), {});
	inoutContext.images.assign(inoutContext.imageInfos.size(), {});

	for (PassIndex passIndex = 0; passIndex < inoutContext.passes.size(); ++passIndex)
	{
		const PassRecord& pass = inoutContext.passes[passIndex];
		if (!pass.active)
		{
			continue;
		}

		for (const ImageUsage& usage : pass.imageUsages)
		{
			CHECK_TRUE(usage.imageIndex < inoutContext.images.size(), "Materialized render graph image index is invalid!");
			inoutContext.images[usage.imageIndex].usages.emplace_back(passIndex, usage);
		}
		for (const BufferUsage& usage : pass.bufferUsages)
		{
			CHECK_TRUE(usage.bufferIndex < inoutContext.buffers.size(), "Materialized render graph buffer index is invalid!");
			inoutContext.buffers[usage.bufferIndex].usages.emplace_back(passIndex, usage);
		}
	}

	inoutContext.aliasesMaterialized = true;
}

void RenderGraph::_BuildScheduledResourceBarriers(BuildContext& inContext, BuildResult& inoutResult) const
{
	CHECK_TRUE(inContext.aliasesMaterialized, "Render graph aliases must be materialized before building barriers!");

	struct GroupRef
	{
		SubmitBatch::PassGroupPlan* group = nullptr;
		uint32_t passOrder = INVALID_INDEX;
		uint32_t submitIndex = INVALID_INDEX;
	};

	struct ScheduledAccess
	{
		PassIndex pass;
		AccessState state;
	};

	std::vector<GroupRef> passToGroup(inContext.passes.size());
	uint32_t passOrder = 0;
	for (uint32_t submitIndex = 0; submitIndex < inoutResult.submitBatches.size(); ++submitIndex)
	{
		inoutResult.submitBatches[submitIndex].ForEachGroup([&](SubmitBatch::PassGroupPlan& group)
		{
			for (PassIndex pass : group.passes)
			{
				CHECK_TRUE(passToGroup[pass].group == nullptr, "Render graph pass is scheduled more than once!");
				passToGroup[pass] = { &group, passOrder++, submitIndex };
			}
		});
	}

	std::unordered_map<uint64_t, size_t> queueSyncIndices;
	std::vector<QueueSyncPlan> queueSyncPlans;
	auto funcAddQueueSync = [&](PassIndex inBefore, PassIndex inAfter, VkPipelineStageFlags2 inWaitStage)
	{
		const GroupRef& source = passToGroup[inBefore];
		const GroupRef& destination = passToGroup[inAfter];
		CHECK_TRUE(source.group != nullptr && destination.group != nullptr &&
			source.group->queue != destination.group->queue && source.submitIndex < destination.submitIndex,
			"Render graph queue sync requires distinct queues and ordered submits!");

		const auto [position, inserted] =
			queueSyncIndices.try_emplace(_MakeEdgeKey(inBefore, inAfter), queueSyncPlans.size());
		if (inserted)
		{
			queueSyncPlans.push_back({ inBefore, inAfter, source.group->queue, destination.group->queue, inWaitStage });
		}
		else
		{
			queueSyncPlans[position->second].waitStage |= inWaitStage;
		}
	};

	auto funcEmitLocalBarrier = [&](const BarrierPlan& inPlan)
	{
		SubmitBatch::PassGroupPlan& targetGroup = *passToGroup[inPlan.after].group;
		if (targetGroup.managedRenderPass && inPlan.before != INVALID_INDEX &&
			passToGroup[inPlan.before].group == &targetGroup)
		{
			targetGroup.subpassDependencies.push_back(inPlan);
		}
		else
		{
			targetGroup.prologueBarriers.push_back(inPlan);
		}
	};

	auto funcQueue = [&](PassIndex pass) -> QueueType
	{
		return inContext.passes[pass].queue;
	};
	auto funcSortUses = [&](auto& inoutUses)
	{
		std::sort(inoutUses.begin(), inoutUses.end(), [&](const auto& inLeft, const auto& inRight) -> bool
		{
			return passToGroup[inLeft.pass].passOrder < passToGroup[inRight.pass].passOrder;
		});
		for (const auto& usage : inoutUses)
		{
			CHECK_TRUE(passToGroup[usage.pass].group != nullptr, "Render graph resource usage pass is not scheduled!");
			_ToStageFlags(usage.stage);
		}
	};

	std::vector<ScheduledAccess> accesses;
	auto funcAddAccess = [&](const auto& inUsage, VkImageLayout inLayout)
	{
		if (accesses.empty() || accesses.back().pass != inUsage.pass)
		{
			AccessState state;
			state.layout = inLayout;
			accesses.push_back({ inUsage.pass, state });
		}

		AccessState& state = accesses.back().state;
		CHECK_TRUE(state.layout == inLayout, "Render graph image has multiple layouts in the same pass!");
		state.stage |= inUsage.stage;
		state.access |= inUsage.access;
		state.writes |= inUsage.writes;
	};

	std::vector<PassIndex> sources;
	auto funcBuildBarriers = [&](const BarrierPlan& inResource, bool inExternal)
	{
		if (accesses.empty())
		{
			return;
		}
		const bool image = inResource.resourceType == ResourceType::IMAGE;
		CHECK_TRUE(!image || inExternal || accesses.front().state.writes,
			"Internal render graph image cannot be read before it is written!");

		std::optional<size_t> lastWriter;
		size_t firstReaderIndex = 0;
		VkPipelineStageFlags2 queueStage = 0;
		VkAccessFlags2 queueAccess = 0;

		for (size_t index = 0; index < accesses.size(); ++index)
		{
			const auto& [pass, state] = accesses[index];
			const QueueType queue = funcQueue(pass);
			const ScheduledAccess* previous = index == 0 ? nullptr : &accesses[index - 1];
			const bool changesQueue = previous != nullptr && funcQueue(previous->pass) != queue;
			const bool changesLayout = previous != nullptr && previous->state.layout != state.layout;
			BarrierPlan plan = inResource;
			plan.after = pass;

			auto funcCoverFollowingAccesses = [&](BarrierPlan& inoutPlan, bool inIncludeFirstWrite)
			{
				if (state.writes)
				{
					return;
				}
				for (size_t next = index + 1; next < accesses.size(); ++next)
				{
					const auto& [nextPass, nextState] = accesses[next];
					if (funcQueue(nextPass) != queue ||
						(!inIncludeFirstWrite && (nextState.writes || nextState.layout != state.layout)))
					{
						break;
					}
					inoutPlan.extraDstStage |= nextState.stage;
					inoutPlan.extraDstAccess |= nextState.access;
					if (nextState.writes)
					{
						break;
					}
				}
			};

			if (previous == nullptr)
			{
				if (image || inExternal)
				{
					plan.external = inExternal;
					funcCoverFollowingAccesses(plan, /*inIncludeFirstWrite=*/false);
					if (inExternal && !state.writes)
					{
						// The first graph write can conflict with incoming access even after initial reads.
						const auto write = std::find_if(accesses.begin() + 1, accesses.end(), [](const ScheduledAccess& inAccess)
						{
							return inAccess.state.writes;
						});
						if (write != accesses.end())
						{
							plan.firstGraphWrite = write->pass;
						}
					}
					funcEmitLocalBarrier(plan);
				}
			}
			else if (changesQueue)
			{
				CHECK_TRUE(!inExternal && accesses.front().state.writes,
					"A cross-queue internal render graph resource must start with a write!");
				plan.before = previous->pass;
				plan.oldLayout = previous->state.layout;
				plan.extraSrcStage = queueStage;
				plan.extraSrcAccess = queueAccess;
				plan.extraDstAccess = state.access;
				// The new owner must see incoming writes through its initial readers and
				// its next write, including a storage read-modify-write or attachment load.
				funcCoverFollowingAccesses(plan, /*inIncludeFirstWrite=*/true);
				funcAddQueueSync(plan.before, plan.after, state.stage | plan.extraDstStage);
				passToGroup[plan.before].group->queueReleaseBarriers.push_back(plan);
				passToGroup[plan.after].group->prologueBarriers.push_back(plan);

				lastWriter.reset();
				firstReaderIndex = index;
				queueStage = 0;
				queueAccess = 0;
			}
			else
			{
				sources.clear();
				if (lastWriter.has_value())
				{
					sources.push_back(accesses[*lastWriter].pass);
				}
				if (state.writes || changesLayout)
				{
					for (size_t reader = firstReaderIndex; reader < index; ++reader)
					{
						sources.push_back(accesses[reader].pass);
					}
				}

				bool transition = changesLayout;
				if (transition)
				{
					const auto source = std::find(sources.begin(), sources.end(), previous->pass);
					CHECK_TRUE(source != sources.end(), "Render graph layout transition source is missing!");
					std::iter_swap(sources.begin(), source);
				}
				for (PassIndex source : sources)
				{
					BarrierPlan hazard = plan;
					hazard.before = source;
					if (image)
					{
						hazard.oldLayout = transition ? previous->state.layout : state.layout;
					}
					if (transition)
					{
						funcCoverFollowingAccesses(hazard, /*inIncludeFirstWrite=*/false);
					}
					funcEmitLocalBarrier(hazard);
					transition = false;
				}
			}

			queueStage |= state.stage;
			queueAccess |= state.access;
			if (state.writes)
			{
				lastWriter = index;
				firstReaderIndex = index + 1;
			}
		}

		if (inExternal)
		{
			BarrierPlan plan = inResource;
			plan.before = accesses.back().pass;
			plan.external = true;
			if (lastWriter.has_value())
			{
				plan.extraSrcStage = accesses[*lastWriter].state.stage;
				plan.extraSrcAccess = accesses[*lastWriter].state.access;
			}
			for (size_t reader = firstReaderIndex; reader < accesses.size(); ++reader)
			{
				plan.extraSrcStage |= accesses[reader].state.stage;
			}
			passToGroup[plan.before].group->epilogueBarriers.push_back(plan);
		}
	};

	for (ImageIndex image = 0; image < inContext.images.size(); ++image)
	{
		const ImageInfo& info = inContext.imageInfos[image];
		auto& usages = inContext.images[image].usages;
		funcSortUses(usages);
		_ForEachImageSubresource(info.GetWholeSubresourceRange(), [&](uint32_t mip, uint32_t layer)
		{
			const ImageSubresourceRange cell(mip, layer);
			accesses.clear();
			for (const auto& usage : usages)
			{
				if (usage.subresourceRange.Overlap(cell))
				{
					funcAddAccess(usage, usage.layout);
				}
			}
			BarrierPlan resource;
			resource.image = image;
			resource.subresourceRange = cell;
			funcBuildBarriers(resource, info.m_external);
		});
	}

	for (BufferIndex buffer = 0; buffer < inContext.buffers.size(); ++buffer)
	{
		auto& usages = inContext.buffers[buffer].usages;
		funcSortUses(usages);
		accesses.clear();
		for (const auto& usage : usages)
		{
			funcAddAccess(usage, VK_IMAGE_LAYOUT_UNDEFINED);
		}
		BarrierPlan resource;
		resource.resourceType = ResourceType::BUFFER;
		resource.buffer = buffer;
		funcBuildBarriers(resource, inContext.bufferInfos[buffer].m_external);
	}

	for (const DependencyEdge& edge : inContext.extraDependencies)
	{
		if (inContext.passes[edge.after].active && funcQueue(edge.before) != funcQueue(edge.after))
		{
			funcAddQueueSync(edge.before, edge.after, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
		}
	}
	for (const QueueSyncPlan& plan : queueSyncPlans)
	{
		passToGroup[plan.before].group->queueSignalPlans.push_back(plan);
		passToGroup[plan.after].group->queueWaitPlans.push_back(plan);
	}
}

void RenderGraph::_BuildSubmitBoundaries(const BuildContext& inContext, BuildResult& inoutResult) const
{
	inoutResult.graphBoundary = {};
	inoutResult.bufferBoundaries.assign(inContext.bufferInfos.size(), {});
	inoutResult.imageBoundaries.assign(inContext.imageInfos.size(), {});

	auto funcAddSubmit = [](SubmitBoundary& inoutBoundary, QueueType inQueue, uint32_t inSubmitIndex)
	{
		uint32_t& first = inQueue == QueueType::GRAPHICS
			? inoutBoundary.firstGraphicsSubmit
			: inoutBoundary.firstComputeSubmit;
		uint32_t& last = inQueue == QueueType::GRAPHICS
			? inoutBoundary.lastGraphicsSubmit
			: inoutBoundary.lastComputeSubmit;
		first = std::min(first, inSubmitIndex);
		last = last == INVALID_INDEX ? inSubmitIndex : std::max(last, inSubmitIndex);
	};

	auto funcVisitGroup = [&](const SubmitBatch::PassGroupPlan& inGroup, uint32_t inSubmitIndex)
	{
		CHECK_TRUE(!inGroup.passes.empty(), "Render graph submit boundary group cannot be empty!");
		funcAddSubmit(inoutResult.graphBoundary, inGroup.queue, inSubmitIndex);
		for (PassIndex passIndex : inGroup.passes)
		{
			CHECK_TRUE(passIndex < inContext.passes.size(), "Render graph submit boundary pass index is invalid!");
			const PassRecord& pass = inContext.passes[passIndex];
			for (const BufferUsage& usage : pass.bufferUsages)
			{
				CHECK_TRUE(usage.bufferIndex < inContext.bufferInfos.size(), "Render graph submit boundary buffer index is invalid!");
				if (inContext.bufferInfos[usage.bufferIndex].m_external)
				{
					funcAddSubmit(inoutResult.bufferBoundaries[usage.bufferIndex], inGroup.queue, inSubmitIndex);
				}
			}
			for (const ImageUsage& usage : pass.imageUsages)
			{
				CHECK_TRUE(usage.imageIndex < inContext.imageInfos.size(), "Render graph submit boundary image index is invalid!");
				if (inContext.imageInfos[usage.imageIndex].m_external)
				{
					funcAddSubmit(inoutResult.imageBoundaries[usage.imageIndex], inGroup.queue, inSubmitIndex);
				}
			}
		}
	};

	for (uint32_t submitIndex = 0; submitIndex < inoutResult.submitBatches.size(); ++submitIndex)
	{
		const SubmitBatch& submitBatch = inoutResult.submitBatches[submitIndex];
		for (const SubmitBatch::PassGroupPlan& group : submitBatch.graphicsGroups)
		{
			funcVisitGroup(group, submitIndex);
		}
		for (const SubmitBatch::PassGroupPlan& group : submitBatch.computeGroups)
		{
			funcVisitGroup(group, submitIndex);
		}
	}

	auto funcValidateBoundary = [](const SubmitBoundary& inBoundary)
	{
		CHECK_TRUE(
			(inBoundary.firstGraphicsSubmit == INVALID_INDEX) == (inBoundary.lastGraphicsSubmit == INVALID_INDEX),
			"Render graph graphics submit boundary is incomplete!");
		CHECK_TRUE(
			(inBoundary.firstComputeSubmit == INVALID_INDEX) == (inBoundary.lastComputeSubmit == INVALID_INDEX),
			"Render graph compute submit boundary is incomplete!");
		CHECK_TRUE(
			inBoundary.firstGraphicsSubmit == INVALID_INDEX || inBoundary.firstGraphicsSubmit <= inBoundary.lastGraphicsSubmit,
			"Render graph graphics submit boundary is reversed!");
		CHECK_TRUE(
			inBoundary.firstComputeSubmit == INVALID_INDEX || inBoundary.firstComputeSubmit <= inBoundary.lastComputeSubmit,
			"Render graph compute submit boundary is reversed!");
	};

	funcValidateBoundary(inoutResult.graphBoundary);
	for (const SubmitBoundary& boundary : inoutResult.bufferBoundaries)
	{
		funcValidateBoundary(boundary);
	}
	for (const SubmitBoundary& boundary : inoutResult.imageBoundaries)
	{
		funcValidateBoundary(boundary);
	}
}

void RenderGraph::_BuildManagedRenderPassPlans(
	const BuildContext& inContext,
	BuildResult& inoutResult) const
{
	struct AttachmentKey
	{
		ImageIndex image = INVALID_INDEX;
		ImageSubresourceRange range;
	};

	auto funcIsAttachment = [](ResourceUsageType inType)->bool
	{
		return inType == ResourceUsageType::COLOR_ATTACHMENT ||
			inType == ResourceUsageType::DEPTH_STENCIL_ATTACHMENT ||
			inType == ResourceUsageType::RESOLVE_ATTACHMENT;
	};

	for (SubmitBatch& submitBatch : inoutResult.submitBatches)
	{
		for (SubmitBatch::PassGroupPlan& group : submitBatch.graphicsGroups)
		{
			group.renderPassPlan.reset();
			if (!group.managedRenderPass)
			{
				continue;
			}
			CHECK_TRUE(!group.passes.empty(), "Managed render pass group cannot be empty!");
			SubmitBatch::ManagedRenderPassPlan plan;
			std::vector<AttachmentKey> attachmentKeys;

			auto funcFindOrAddAttachment = [&](const ImageUsage& inUsage)->uint32_t
			{
				for (uint32_t index = 0; index < attachmentKeys.size(); ++index)
				{
					if (attachmentKeys[index].image == inUsage.imageIndex &&
						attachmentKeys[index].range == inUsage.subresourceRange)
					{
						CHECK_TRUE(
							plan.attachments[index].role == inUsage.type,
							"A managed render pass image view cannot change attachment roles!");
						plan.attachments[index].storeOp = inUsage.storeOp;
						plan.attachments[index].stencilStoreOp = inUsage.stencilStoreOp;
						plan.attachments[index].finalLayout = inUsage.layout;
						return index;
					}
				}

				SubmitBatch::ManagedAttachmentPlan attachment;
				attachment.image = inUsage.imageIndex;
				attachment.subresourceRange = inUsage.subresourceRange;
				attachment.role = inUsage.type;
				attachment.loadOp = inUsage.loadOp;
				attachment.storeOp = inUsage.storeOp;
				attachment.stencilLoadOp = inUsage.stencilLoadOp;
				attachment.stencilStoreOp = inUsage.stencilStoreOp;
				attachment.finalLayout = inUsage.layout;
				if (inUsage.type == ResourceUsageType::DEPTH_STENCIL_ATTACHMENT)
				{
					attachment.clearValue.depthStencil = inUsage.clearDepthStencil;
				}
				else
				{
					attachment.clearValue.color = inUsage.clearColor;
				}

				bool hasIncomingBarrier = false;
				for (const BarrierPlan& barrier : group.prologueBarriers)
				{
					if (barrier.resourceType == ResourceType::IMAGE &&
						barrier.image == inUsage.imageIndex &&
						barrier.subresourceRange.Overlap(inUsage.subresourceRange))
					{
						hasIncomingBarrier = true;
						break;
					}
				}
				attachment.initialLayout = (hasIncomingBarrier ||
					inUsage.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD ||
					inUsage.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD)
					? inUsage.layout
					: VK_IMAGE_LAYOUT_UNDEFINED;

				const uint32_t index = static_cast<uint32_t>(plan.attachments.size());
				attachmentKeys.push_back({ inUsage.imageIndex, inUsage.subresourceRange });
				plan.attachments.push_back(attachment);
				return index;
			};

			for (PassIndex passIndex : group.passes)
			{
				CHECK_TRUE(passIndex < inContext.passes.size(), "Managed render pass references an invalid pass!");
				const PassRecord& pass = inContext.passes[passIndex];
				CHECK_TRUE(
					pass.type == PassType::RENDER_PASS || pass.type == PassType::SUBPASS,
					"Only RenderPassInfo and SubpassInfo can use a managed render pass!");

				SubmitBatch::ManagedSubpassPlan subpass;
				subpass.pass = passIndex;
				for (const ImageUsage& usage : pass.imageUsages)
				{
					if (!funcIsAttachment(usage.type))
					{
						continue;
					}
					const uint32_t attachmentIndex = funcFindOrAddAttachment(usage);
					if (usage.type == ResourceUsageType::COLOR_ATTACHMENT)
					{
						if (subpass.colorAttachments.size() <= usage.attachmentSlot)
						{
							subpass.colorAttachments.resize(static_cast<size_t>(usage.attachmentSlot) + 1, INVALID_INDEX);
						}
						subpass.colorAttachments[usage.attachmentSlot] = attachmentIndex;
					}
					else if (usage.type == ResourceUsageType::RESOLVE_ATTACHMENT)
					{
						if (subpass.resolveAttachments.size() <= usage.attachmentSlot)
						{
							subpass.resolveAttachments.resize(static_cast<size_t>(usage.attachmentSlot) + 1, INVALID_INDEX);
						}
						subpass.resolveAttachments[usage.attachmentSlot] = attachmentIndex;
					}
					else
					{
						CHECK_TRUE(!subpass.depthStencilAttachment.has_value(), "A subpass can only have one depth stencil attachment!");
						subpass.depthStencilAttachment = attachmentIndex;
					}
				}

				if (!subpass.resolveAttachments.empty())
				{
					subpass.resolveAttachments.resize(subpass.colorAttachments.size(), INVALID_INDEX);
				}
				plan.subpasses.push_back(std::move(subpass));
			}

			CHECK_TRUE(!plan.attachments.empty(), "Managed render pass must have at least one attachment!");
			plan.dependencies = group.subpassDependencies;
			for (uint32_t attachmentIndex = 0; attachmentIndex < plan.attachments.size(); ++attachmentIndex)
			{
				uint32_t firstUse = INVALID_INDEX;
				uint32_t lastUse = INVALID_INDEX;
				auto funcUsesAttachment = [&](const SubmitBatch::ManagedSubpassPlan& inSubpass)->bool
				{
					if (inSubpass.depthStencilAttachment == attachmentIndex)
					{
						return true;
					}
					return std::find(inSubpass.colorAttachments.begin(), inSubpass.colorAttachments.end(), attachmentIndex) != inSubpass.colorAttachments.end() ||
						std::find(inSubpass.resolveAttachments.begin(), inSubpass.resolveAttachments.end(), attachmentIndex) != inSubpass.resolveAttachments.end();
				};

				for (uint32_t subpassIndex = 0; subpassIndex < plan.subpasses.size(); ++subpassIndex)
				{
					if (funcUsesAttachment(plan.subpasses[subpassIndex]))
					{
						firstUse = std::min(firstUse, subpassIndex);
						lastUse = subpassIndex;
					}
				}
				CHECK_TRUE(firstUse != INVALID_INDEX, "Managed render pass attachment is never referenced!");
				for (uint32_t subpassIndex = firstUse + 1; subpassIndex < lastUse; ++subpassIndex)
				{
					if (!funcUsesAttachment(plan.subpasses[subpassIndex]))
					{
						plan.subpasses[subpassIndex].preserveAttachments.push_back(attachmentIndex);
					}
				}
			}

			group.renderPassPlan = std::move(plan);
		}
	}
}

auto RenderGraph::Build() -> const BuildResult&
{
	if (m_built)
	{
		return m_buildResult;
	}

	BuildContext context = _CreateBuildContext();
	BuildResult buildResult;
	_ResolvePassUsages(context);
	_BuildPassDependencies(context, /*inForCulling=*/true);
	_CullPasses(context);
	// Rebuild hazards so surviving accesses still order across a culled overwrite.
	_BuildPassDependencies(context, /*inForCulling=*/false);
	_BuildScheduleAndBatches(context, buildResult);
	if (_OrderCrossQueueAccesses(context, buildResult))
	{
		buildResult.submitBatches.clear();
		_BuildScheduleAndBatches(context, buildResult);
	}
	_BuildResourceAliases(context, buildResult);
	_MaterializeResourceAliases(context);
	_BuildScheduledResourceBarriers(context, buildResult);
	_BuildSubmitBoundaries(context, buildResult);
	_BuildManagedRenderPassPlans(context, buildResult);
	buildResult.passes = std::move(context.passes);
	buildResult.buffers = std::move(context.bufferInfos);
	buildResult.images = std::move(context.imageInfos);
	buildResult.nameToBuffer = std::move(context.nameToBuffer);
	buildResult.nameToImage = std::move(context.nameToImage);
	buildResult.nameToPass = m_nameToPass;

	uint32_t scheduledPassCount = 0;
	for (const SubmitBatch& submitBatch : buildResult.submitBatches)
	{
		submitBatch.ForEachGroup([&](const SubmitBatch::PassGroupPlan& group)
		{
			scheduledPassCount += static_cast<uint32_t>(group.passes.size());
		});
	}

	uint32_t activePassCount = 0;
	for (const PassRecord& pass : buildResult.passes)
	{
		if (pass.active)
		{
			++activePassCount;
		}
	}
	CHECK_TRUE(scheduledPassCount == activePassCount, "Render graph has a dependency cycle!");
	buildResult.valid = true;
	m_buildResult = std::move(buildResult);
	m_built = true;
	return m_buildResult;
}

auto RenderGraph::GetBuildResult() const -> const BuildResult&
{
	CHECK_TRUE(m_built && m_buildResult.IsValid(), "Render graph must be built before reading its build result!");
	return m_buildResult;
}

#endif // MY_VULKAN_ENABLE_RENDER_GRAPH
