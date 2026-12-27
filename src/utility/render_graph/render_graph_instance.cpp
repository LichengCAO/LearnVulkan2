#include "common.h"

#if MY_VULKAN_ENABLE_RENDER_GRAPH

#include "render_graph_instance.h"

#include "buffer.h"
#include "command_buffer.h"
#include "render_context/device_context.h"
#include "device.h"
#include "graphics_shader_program.h"
#include "image.h"

#include <algorithm>
#include <exception>
#include <map>
#include <tuple>
#include <unordered_set>

namespace
{
    auto _MakeEdgeKey(uint32_t inBefore, uint32_t inAfter)->uint64_t
    {
        return (static_cast<uint64_t>(inBefore) << 32u) | static_cast<uint64_t>(inAfter);
    }

    auto _GetQueueFamily(RenderGraph::QueueType inQueue) -> uint32_t
    {
        return MyDevice::GetInstance().GetQueueFamilyIndexOfType(inQueue == RenderGraph::QueueType::GRAPHICS
            ? QueueFamilyType::GRAPHICS : QueueFamilyType::COMPUTE);
    }

    auto _MakeImageViewInfo(const RenderGraph::ImageSubresourceRange& inRange)->ImageViewInfo
    {
        ImageViewInfo viewInfo;
        viewInfo.CustomizeMipLevels(inRange.baseMipLevel, inRange.levelCount);
        viewInfo.CustomizeArrayLayers(inRange.baseArrayLayer, inRange.layerCount);
        return viewInfo;
    }

    auto _MipExtent(uint32_t inExtent, uint32_t inMipLevel)->uint32_t
    {
        return std::max(1u, inExtent >> inMipLevel);
    }

    auto _IsDepthStencilFormat(VkFormat inFormat)->bool
    {
        switch (inFormat)
        {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_X8_D24_UNORM_PACK32:
        case VK_FORMAT_D32_SFLOAT:
        case VK_FORMAT_S8_UINT:
        case VK_FORMAT_D16_UNORM_S8_UINT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return true;
        default:
            return false;
        }
    }
}

struct RenderGraphInstance::BarrierCommandData
{
	PipelineBarrierCommand::Parameters parameters;
	std::vector<VulkanDetail::ResourceReference> resourceReferences;
};

auto RenderGraphInstance::ExecutionContext::ResolveBuffer(const std::string& inName) -> Buffer*
{
	CHECK_TRUE(m_pInstance != nullptr, "Render graph execution context is not initialized!");
	return m_pInstance->_GetBuffer(m_pInstance->m_buildResult->GetBufferIndex(inName));
}

auto RenderGraphInstance::ExecutionContext::ResolveImage(const std::string& inName) -> Image*
{
	CHECK_TRUE(m_pInstance != nullptr, "Render graph execution context is not initialized!");
	return m_pInstance->_GetImage(m_pInstance->m_buildResult->GetImageIndex(inName));
}

auto RenderGraphInstance::ExecutionContext::ResolveBuffer(const RenderGraph::BufferHandle& inHandle) -> Buffer*
{
	CHECK_TRUE(m_pInstance != nullptr, "Render graph execution context is not initialized!");
	return m_pInstance->_GetBuffer(m_pInstance->m_buildResult->_GetBufferIndex(inHandle));
}

auto RenderGraphInstance::ExecutionContext::ResolveImage(const RenderGraph::ImageHandle& inHandle) -> Image*
{
	CHECK_TRUE(m_pInstance != nullptr, "Render graph execution context is not initialized!");
	return m_pInstance->_GetImage(m_pInstance->m_buildResult->_GetImageIndex(inHandle));
}

void RenderGraphInstance::ExecutionContext::ConfigureGraphicsPipelineState(
	GraphicsPipelineStateInfo& inoutStateInfo) const
{
	CHECK_TRUE(m_pInstance != nullptr, "Render graph execution context is not initialized!");
	CHECK_TRUE(m_currentPass < m_pInstance->m_buildResult->GetPassCount(), "No current render graph pass!");
	const RenderGraph::PassType passType = m_pInstance->m_buildResult->GetPass(m_currentPass).type;
	CHECK_TRUE(
		passType == RenderGraph::PassType::RENDER_PASS || passType == RenderGraph::PassType::SUBPASS,
		"Graphics pipeline state can only be configured by a graph-managed render pass!");
	CHECK_TRUE(m_pRenderPass != nullptr, "Managed render pass is not available!");
	CHECK_TRUE(m_currentSubpass != INVALID_INDEX, "Managed render pass subpass index is not available!");
	inoutStateInfo.SetRenderPassSubpass(*m_pRenderPass, m_currentSubpass);
}

void RenderGraphInstance::ExecutionContext::RecordCommands(
	std::function<void(CommandBuffer&)> inProcess)
{
	CHECK_TRUE(m_pInstance != nullptr, "Render graph execution context is not initialized!");
	CHECK_TRUE(inProcess != nullptr, "Render graph pass command recording process is empty!");
	CHECK_TRUE(m_currentPass < m_pInstance->m_buildResult->GetPassCount(), "No current render graph pass!");
	CHECK_TRUE(m_pCommandBuffer != nullptr, "Command recording needs a command buffer!");
	inProcess(*m_pCommandBuffer);
}

void RenderGraphInstance::PassInfo::SetProcess(PassProcess inProcess)
{
	CHECK_TRUE(inProcess != nullptr, "Render graph pass process cannot be empty!");
	m_process = std::move(inProcess);
}

void RenderGraphInstance::PassInfo::CustomizeColorClearValue(
	uint32_t inLocation,
	const VkClearColorValue& inClearValue)
{
	m_colorClearValueOverrides[inLocation] = inClearValue;
}

void RenderGraphInstance::PassInfo::CustomizeDepthStencilClearValue(
	const VkClearDepthStencilValue& inClearValue)
{
	m_depthStencilClearValueOverride = inClearValue;
}

void RenderGraphInstance::ExecuteInfo::SetUpPass(
	const std::string& inName,
	const PassInfo& inPassInfo)
{
	CHECK_TRUE(!inName.empty(), "Render graph pass name cannot be empty!");
	const auto iter = std::find_if(m_passes.begin(), m_passes.end(),
		[&](const PassBinding& inBinding)
		{
			return inBinding.name == inName;
		});
	CHECK_TRUE(iter == m_passes.end(), "Render graph pass is already set up!");
	m_passes.push_back({ inName, inPassInfo });
}

void RenderGraphInstance::ExecuteInfo::SetUpExternalBuffer(
	const std::string& inName,
	const ExternalBufferInfo& inBufferInfo)
{
	CHECK_TRUE(!inName.empty(), "External buffer name cannot be empty!");
	CHECK_TRUE(inBufferInfo.pBuffer != nullptr, "External render graph buffer is null!");
	const auto iter = std::find_if(m_externalBuffers.begin(), m_externalBuffers.end(),
		[&](const ExternalBufferBinding& inBinding)
		{
			return inBinding.name == inName;
		});
	CHECK_TRUE(iter == m_externalBuffers.end(), "External render graph buffer is already set up!");
	m_externalBuffers.push_back({ inName, inBufferInfo });
}

void RenderGraphInstance::ExecuteInfo::SetUpExternalImage(
	const std::string& inName,
	const ExternalImageInfo& inImageInfo)
{
	CHECK_TRUE(!inName.empty(), "External image name cannot be empty!");
	CHECK_TRUE(inImageInfo.pImage != nullptr, "External render graph image is null!");
	const auto iter = std::find_if(m_externalImages.begin(), m_externalImages.end(),
		[&](const ExternalImageBinding& inBinding)
		{
			return inBinding.name == inName;
		});
	CHECK_TRUE(iter == m_externalImages.end(), "External render graph image is already set up!");
	m_externalImages.push_back({ inName, inImageInfo });
}

void RenderGraphInstance::ExecuteInfo::SetGraphicsCompletionFence(HostFence& inCompletionFence)
{
	m_graphicsCompletionFence = &inCompletionFence;
}

void RenderGraphInstance::ExecuteInfo::SetComputeCompletionFence(HostFence& inCompletionFence)
{
	m_computeCompletionFence = &inCompletionFence;
}

RenderGraphInstance::RenderGraphInstance(RenderGraph::BuildSnapshot inBuildResult)
	: m_buildResult(std::move(inBuildResult))
{
	CHECK_TRUE(m_buildResult != nullptr, "Render graph must be built before creating an instance!");

	m_externalBufferInfos.resize(m_buildResult->GetBufferCount());
	m_externalImageInfos.resize(m_buildResult->GetImageCount());
	m_passInfos.resize(m_buildResult->GetPassCount());
	_SetUpInternalResources();
	_BuildCompiledGraphPlan();
}

RenderGraphInstance::~RenderGraphInstance() = default;

void RenderGraphInstance::_ApplyExternalResources(const ExecuteInfo& inExecuteInfo)
{
	std::fill(m_externalBufferInfos.begin(), m_externalBufferInfos.end(), std::nullopt);
	std::fill(m_externalImageInfos.begin(), m_externalImageInfos.end(), std::nullopt);

	for (const ExecuteInfo::ExternalBufferBinding& binding : inExecuteInfo.m_externalBuffers)
	{
		const auto& resource = m_buildResult->_GetNamedBuffer(binding.name);
		CHECK_TRUE(resource.external, "Render graph buffer is not external!");
		const BufferIndex index = resource.physicalIndex;
		if (index == INVALID_INDEX)
		{
			CHECK_TRUE(binding.info.pAcquireDependency == nullptr && binding.info.pReleaseDependency == nullptr,
				"External resource dependency requires an active access on its declared queue!");
			continue;
		}
		CHECK_TRUE(binding.info.pBuffer != nullptr, "External render graph buffer is null!");
		CHECK_TRUE(!m_externalBufferInfos[index].has_value(), "External render graph buffer is already set up!");
		m_externalBufferInfos[index] = binding.info;
	}

	for (const ExecuteInfo::ExternalImageBinding& binding : inExecuteInfo.m_externalImages)
	{
		const auto& resource = m_buildResult->_GetNamedImage(binding.name);
		CHECK_TRUE(resource.external, "Render graph image is not external!");
		const ImageIndex index = resource.physicalIndex;
		if (index == INVALID_INDEX)
		{
			CHECK_TRUE(binding.info.pAcquireDependency == nullptr && binding.info.pReleaseDependency == nullptr,
				"External resource dependency requires an active access on its declared queue!");
			continue;
		}
		CHECK_TRUE(binding.info.pImage != nullptr, "External render graph image is null!");
		CHECK_TRUE(!m_externalImageInfos[index].has_value(), "External render graph image is already set up!");
		m_externalImageInfos[index] = binding.info;
	}
}

void RenderGraphInstance::_ApplyPasses(const ExecuteInfo& inExecuteInfo)
{
	m_passInfos.assign(m_buildResult->GetPassCount(), {});
	std::vector<bool> configuredPasses(m_buildResult->GetPassCount(), false);

	for (const ExecuteInfo::PassBinding& binding : inExecuteInfo.m_passes)
	{
		const PassIndex index = m_buildResult->GetPassIndex(binding.name);
		CHECK_TRUE(index < configuredPasses.size(), "Invalid render graph pass index!");
		CHECK_TRUE(!configuredPasses[index], "Render graph pass is already set up!");
		CHECK_TRUE(binding.info.m_process != nullptr, "Render graph pass process cannot be empty!");

		const RenderGraph::PassRecord& pass = m_buildResult->GetPass(index);
		CHECK_TRUE(
			pass.type == RenderGraph::PassType::RENDER_PASS || pass.type == RenderGraph::PassType::SUBPASS ||
			(binding.info.m_colorClearValueOverrides.empty() && !binding.info.m_depthStencilClearValueOverride.has_value()),
			"Clear values can only be overridden for graph-managed render passes!");
		for (const auto& clearOverride : binding.info.m_colorClearValueOverrides)
		{
			const uint32_t location = clearOverride.first;
			const auto usageIter = std::find_if(pass.imageUsages.begin(), pass.imageUsages.end(),
				[&](const RenderGraph::ImageUsage& inUsage)
				{
					return inUsage.type == RenderGraph::ResourceUsageType::COLOR_ATTACHMENT &&
						inUsage.attachmentSlot == location;
				});
			CHECK_TRUE(usageIter != pass.imageUsages.end(), "Color attachment location does not exist in the pass!");
			CHECK_TRUE(usageIter->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR, "Only a color attachment with CLEAR loadOp can override its clear value!");
		}
		if (binding.info.m_depthStencilClearValueOverride.has_value())
		{
			const auto usageIter = std::find_if(pass.imageUsages.begin(), pass.imageUsages.end(),
				[](const RenderGraph::ImageUsage& inUsage)
				{
					return inUsage.type == RenderGraph::ResourceUsageType::DEPTH_STENCIL_ATTACHMENT;
				});
			CHECK_TRUE(usageIter != pass.imageUsages.end(), "Depth stencil attachment does not exist in the pass!");
			CHECK_TRUE(
				usageIter->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR || usageIter->stencilLoadOp == VK_ATTACHMENT_LOAD_OP_CLEAR,
				"Only a depth stencil attachment with CLEAR loadOp can override its clear value!");
		}

		m_passInfos[index] = binding.info;
		configuredPasses[index] = true;
	}

	for (PassIndex index = 0; index < m_buildResult->GetPassCount(); ++index)
	{
		if (!m_buildResult->GetPass(index).active)
		{
			continue;
		}
		CHECK_TRUE(configuredPasses[index], "Active render graph pass is not set up for this execution!");
	}
}

auto RenderGraphInstance::_GetBuffer(BufferIndex inIndex) const -> Buffer*
{
	CHECK_TRUE(inIndex < m_buffers.size() && m_buffers[inIndex] != nullptr, "Render graph buffer is not available!");
	return m_buffers[inIndex];
}

auto RenderGraphInstance::_GetImage(ImageIndex inIndex) const -> Image*
{
	CHECK_TRUE(inIndex < m_images.size() && m_images[inIndex] != nullptr, "Render graph image is not available!");
	return m_images[inIndex];
}

void RenderGraphInstance::_SetUpInternalResources()
{
	m_buffers.resize(m_buildResult->GetBufferCount(), nullptr);
	m_images.resize(m_buildResult->GetImageCount(), nullptr);

	for (BufferIndex index = 0; index < m_buildResult->GetBufferCount(); ++index)
	{
		const RenderGraph::BufferInfo& graphBuffer = m_buildResult->GetBufferInfo(index);
		if (graphBuffer.m_external)
		{
			continue;
		}

		CHECK_TRUE(graphBuffer.m_size > 0, "Internal render graph buffer size must be set!");
		CHECK_TRUE(graphBuffer.m_usage != 0, "Internal render graph buffer usage must be set!");

		BufferCreateInfo createInfo;
		createInfo.SetBufferSize(graphBuffer.m_size)
			.SetBufferUsage(graphBuffer.m_usage)
			.CustomizeMemoryProperty(graphBuffer.m_memoryProperty)
			.CustomizeSharingMode(graphBuffer.m_sharingMode);
		if (graphBuffer.m_optAlignment.has_value())
		{
			createInfo.CustomizeAlignment(graphBuffer.m_optAlignment.value());
		}

		auto buffer = std::make_unique<Buffer>();
		buffer->Create(createInfo);
		m_buffers[index] = buffer.get();
		m_internalBuffers.push_back(std::move(buffer));
	}

	for (BufferIndex index = 0; index < m_buildResult->GetBufferCount(); ++index)
	{
		const RenderGraph::BufferInfo& graphBuffer = m_buildResult->GetBufferInfo(index);
		CHECK_TRUE(graphBuffer.m_external || m_buffers[index] != nullptr,
			"Internal render graph buffer is not available!");
	}

	for (ImageIndex index = 0; index < m_buildResult->GetImageCount(); ++index)
	{
		const RenderGraph::ImageInfo& graphImage = m_buildResult->GetImageInfo(index);
		if (graphImage.m_external)
		{
			continue;
		}

		CHECK_TRUE(graphImage.m_usage != 0, "Internal render graph image usage must be set!");

		ImageCreateInfo createInfo;
		createInfo.SetUsage(graphImage.m_usage);
		switch (graphImage.m_type)
		{
		case VK_IMAGE_TYPE_1D:
			CHECK_TRUE(graphImage.m_optWidth.has_value(), "1D render graph image width must be set!");
			createInfo.CustomizeSize1D(graphImage.m_optWidth.value());
			break;
		case VK_IMAGE_TYPE_2D:
			if (graphImage.m_optWidth.has_value() || graphImage.m_optHeight.has_value())
			{
				CHECK_TRUE(graphImage.m_optWidth.has_value() && graphImage.m_optHeight.has_value(), "2D render graph image size is incomplete!");
				createInfo.CustomizeSize2D(graphImage.m_optWidth.value(), graphImage.m_optHeight.value());
			}
			break;
		case VK_IMAGE_TYPE_3D:
			CHECK_TRUE(
				graphImage.m_optWidth.has_value() &&
				graphImage.m_optHeight.has_value() &&
				graphImage.m_optDepth.has_value(),
				"3D render graph image size must be set!");
			createInfo.CustomizeSize3D(graphImage.m_optWidth.value(), graphImage.m_optHeight.value(), graphImage.m_optDepth.value());
			break;
		default:
			CHECK_TRUE(false, "Unsupported render graph image type!");
			break;
		}
		createInfo.CustomizeMipLevels(graphImage.m_mipLevels);
		createInfo.CustomizeArrayLayers(graphImage.m_arrayLayers);
		if (graphImage.m_optFormat.has_value()) createInfo.CustomizeFormat(graphImage.m_optFormat.value());
		if (graphImage.m_optTiling.has_value()) createInfo.CustomizeImageTiling(graphImage.m_optTiling.value());
		if (graphImage.m_optMemoryProperty.has_value()) createInfo.CustomizeMemoryProperty(graphImage.m_optMemoryProperty.value());
		if (graphImage.m_optSampleCount.has_value()) createInfo.CustomizeSampleCount(graphImage.m_optSampleCount.value());

		auto image = std::make_unique<Image>();
		image->Create(createInfo);
		m_images[index] = image.get();
		m_internalImages.push_back(std::move(image));
	}

	for (ImageIndex index = 0; index < m_buildResult->GetImageCount(); ++index)
	{
		const RenderGraph::ImageInfo& graphImage = m_buildResult->GetImageInfo(index);
		CHECK_TRUE(graphImage.m_external || m_images[index] != nullptr,
			"Internal render graph image is not available!");
	}
}

void RenderGraphInstance::_BindExternalResources()
{
	for (BufferIndex index = 0; index < m_buildResult->GetBufferCount(); ++index)
	{
		const RenderGraph::BufferInfo& graphBuffer = m_buildResult->GetBufferInfo(index);
		if (graphBuffer.m_external)
		{
			CHECK_TRUE(m_externalBufferInfos[index].has_value(), "External render graph buffer is not set up!");
			Buffer* buffer = m_externalBufferInfos[index]->pBuffer;
			CHECK_TRUE(buffer != nullptr, "External render graph buffer is null!");
			CHECK_TRUE(buffer->IsValid(), "External render graph buffer is not created!");
			const Buffer::Information& bufferInfo = buffer->GetBufferInformation();
			CHECK_TRUE((bufferInfo.usage & graphBuffer.m_usage) == graphBuffer.m_usage,
				"External render graph buffer is missing required usages!");
			CHECK_TRUE(bufferInfo.size >= graphBuffer.m_size, "External render graph buffer is smaller than declared!");
			m_buffers[index] = buffer;
		}
		CHECK_TRUE(m_buffers[index] != nullptr, "Render graph buffer is not available!");
	}

	for (ImageIndex index = 0; index < m_buildResult->GetImageCount(); ++index)
	{
		const RenderGraph::ImageInfo& graphImage = m_buildResult->GetImageInfo(index);
		if (graphImage.m_external)
		{
			CHECK_TRUE(m_externalImageInfos[index].has_value(), "External render graph image is not set up!");
			Image* image = m_externalImageInfos[index]->pImage;
			CHECK_TRUE(image != nullptr, "External render graph image is null!");
			m_images[index] = image;
		}
		CHECK_TRUE(m_images[index] != nullptr, "Render graph image is not available!");
		const Image::Information& imageInfo = m_images[index]->GetImageInformation();
		CHECK_TRUE((imageInfo.usage & graphImage.m_usage) == graphImage.m_usage, "Render graph image is missing required usages!");
		CHECK_TRUE(imageInfo.imageType == graphImage.m_type, "Render graph image type does not match its declaration!");
		CHECK_TRUE(imageInfo.mipLevels >= graphImage.m_mipLevels, "Render graph image has too few mip levels!");
		CHECK_TRUE(imageInfo.arrayLayers >= graphImage.m_arrayLayers, "Render graph image has too few array layers!");
		if (graphImage.m_optWidth.has_value()) CHECK_TRUE(imageInfo.width == graphImage.m_optWidth.value(), "Render graph image width does not match its declaration!");
		if (graphImage.m_optHeight.has_value()) CHECK_TRUE(imageInfo.height == graphImage.m_optHeight.value(), "Render graph image height does not match its declaration!");
		if (graphImage.m_optDepth.has_value()) CHECK_TRUE(imageInfo.depth == graphImage.m_optDepth.value(), "Render graph image depth does not match its declaration!");
		if (graphImage.m_optFormat.has_value()) CHECK_TRUE(imageInfo.format == graphImage.m_optFormat.value(), "Render graph image format does not match its declaration!");
		if (graphImage.m_optSampleCount.has_value()) CHECK_TRUE(imageInfo.samples == graphImage.m_optSampleCount.value(), "Render graph image sample count does not match its declaration!");
	}
}

void RenderGraphInstance::_CompileManagedRenderPass(
	const RenderGraph::SubmitBatch::PassGroupPlan& inGroup,
	CompiledPassGroup& inoutGroup)
{
	CHECK_TRUE(inGroup.renderPassPlan.has_value(), "Managed render pass group has no compiled plan!");
	const auto& plan = inGroup.renderPassPlan.value();
	const bool hasExternalAttachment = std::any_of(plan.attachments.begin(), plan.attachments.end(),
		[&](const RenderGraph::SubmitBatch::ManagedAttachmentPlan& inAttachment)
		{
			return m_buildResult->GetImageInfo(inAttachment.image).m_external;
		});
	if (hasExternalAttachment)
	{
		inoutGroup.dynamicRenderPass = static_cast<uint32_t>(m_compiledPlan.dynamicRenderPasses.size());
		m_compiledPlan.dynamicRenderPasses.push_back(&inGroup);
	}
	else
	{
		inoutGroup.renderPass = _CreateManagedRenderPass(inGroup);
	}

	for (const auto& subpass : plan.subpasses)
	{
		for (const auto& usage : m_buildResult->GetPass(subpass.pass).imageUsages)
		{
			if (usage.type == RenderGraph::ResourceUsageType::COLOR_ATTACHMENT && usage.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR)
			{
				inoutGroup.clearAttachments.push_back({
					subpass.pass, subpass.colorAttachments.at(usage.attachmentSlot), usage.attachmentSlot });
			}
			else if (usage.type == RenderGraph::ResourceUsageType::DEPTH_STENCIL_ATTACHMENT &&
				(usage.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR || usage.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_CLEAR))
			{
				inoutGroup.clearAttachments.push_back({ subpass.pass, subpass.depthStencilAttachment.value() });
			}
		}
	}
}

auto RenderGraphInstance::_CreateManagedRenderPass(
	const RenderGraph::SubmitBatch::PassGroupPlan& inGroup) const -> ManagedRenderPass
{
	const auto& passBatch = inGroup.passes;
	const auto& managedPlan = inGroup.renderPassPlan.value();
	CHECK_TRUE(managedPlan.subpasses.size() == passBatch.size(), "Managed render pass subpass count is inconsistent!");
	for (const RenderGraph::SubmitBatch::ManagedAttachmentPlan& attachment : managedPlan.attachments)
	{
		CHECK_TRUE(attachment.image < m_images.size() && m_images[attachment.image] != nullptr, "Managed attachment image is unavailable!");
		const Image::Information& imageInfo = m_images[attachment.image]->GetImageInformation();
		CHECK_TRUE(imageInfo.imageType == VK_IMAGE_TYPE_2D, "Managed framebuffer attachments must be 2D images!");
		CHECK_TRUE(attachment.subresourceRange.levelCount == 1, "Managed framebuffer attachments must select exactly one mip level!");
		const VkFormat format = imageInfo.format;
		if (attachment.role == RenderGraph::ResourceUsageType::DEPTH_STENCIL_ATTACHMENT)
		{
			CHECK_TRUE(_IsDepthStencilFormat(format), "Depth stencil attachment must use a depth stencil format!");
		}
		else
		{
			CHECK_TRUE(!_IsDepthStencilFormat(format), "Color and resolve attachments cannot use a depth stencil format!");
		}
	}
	for (const RenderGraph::SubmitBatch::ManagedSubpassPlan& subpass : managedPlan.subpasses)
	{
		std::optional<VkSampleCountFlagBits> rasterSamples;
		for (uint32_t location = 0; location < subpass.colorAttachments.size(); ++location)
		{
			const uint32_t colorIndex = subpass.colorAttachments[location];
			if (colorIndex == INVALID_INDEX)
			{
				continue;
			}
			CHECK_TRUE(colorIndex < managedPlan.attachments.size(), "Invalid color attachment plan index!");
			const auto colorSamples = m_images[managedPlan.attachments[colorIndex].image]->GetImageInformation().samples;
			CHECK_TRUE(!rasterSamples.has_value() || rasterSamples.value() == colorSamples, "Subpass color attachments must use the same sample count!");
			rasterSamples = colorSamples;
			if (location < subpass.resolveAttachments.size() && subpass.resolveAttachments[location] != INVALID_INDEX)
			{
				const uint32_t resolveIndex = subpass.resolveAttachments[location];
				CHECK_TRUE(resolveIndex < managedPlan.attachments.size(), "Invalid resolve attachment plan index!");
				const Image::Information& colorInfo = m_images[managedPlan.attachments[colorIndex].image]->GetImageInformation();
				const Image::Information& resolveInfo = m_images[managedPlan.attachments[resolveIndex].image]->GetImageInformation();
				const auto resolveSamples = resolveInfo.samples;
				CHECK_TRUE(colorSamples != VK_SAMPLE_COUNT_1_BIT, "Resolve source color attachment must be multisampled!");
				CHECK_TRUE(resolveSamples == VK_SAMPLE_COUNT_1_BIT, "Resolve attachment must be single-sampled!");
				CHECK_TRUE(colorInfo.format == resolveInfo.format, "Resolve source and destination attachments must have the same format!");
			}
		}
		if (subpass.depthStencilAttachment.has_value())
		{
			const uint32_t depthIndex = subpass.depthStencilAttachment.value();
			CHECK_TRUE(depthIndex < managedPlan.attachments.size(), "Invalid depth stencil attachment plan index!");
			const auto depthSamples = m_images[managedPlan.attachments[depthIndex].image]->GetImageInformation().samples;
			CHECK_TRUE(!rasterSamples.has_value() || rasterSamples.value() == depthSamples, "Depth stencil and color attachments must use the same sample count!");
		}
	}

	std::unordered_map<PassIndex, uint32_t> passToSubpass;
	passToSubpass.reserve(passBatch.size());
	for (uint32_t subpassIndex = 0; subpassIndex < passBatch.size(); ++subpassIndex)
	{
		passToSubpass.emplace(passBatch[subpassIndex], subpassIndex);
	}

	std::vector<VkPipelineStageFlags2> subpassAvailableStages(passBatch.size(), 0);
	std::vector<VkAccessFlags2> subpassAvailableAccesses(passBatch.size(), 0);
	std::vector<std::vector<RenderGraph::BarrierPlan>> dependenciesBySubpass(passBatch.size());

	for (const RenderGraph::BarrierPlan& dependency : managedPlan.dependencies)
	{
		const auto beforeIter = passToSubpass.find(dependency.before);
		const auto afterIter = passToSubpass.find(dependency.after);
		CHECK_TRUE(
			beforeIter != passToSubpass.end() && afterIter != passToSubpass.end(),
			"Render graph subpass dependency references a pass outside the managed render pass group!");

		if (dependency.resourceType == RenderGraph::ResourceType::IMAGE)
		{
			const RenderGraph::AccessState state =
				m_buildResult->GetImageAccessState(dependency.before, dependency.image, dependency.subresourceRange);
			subpassAvailableStages[beforeIter->second] |= state.stage;
			subpassAvailableAccesses[beforeIter->second] |= state.access;
		}
		else
		{
			const RenderGraph::AccessState state = m_buildResult->GetBufferAccessState(dependency.before, dependency.buffer);
			subpassAvailableStages[beforeIter->second] |= state.stage;
			subpassAvailableAccesses[beforeIter->second] |= state.access;
		}
		dependenciesBySubpass[afterIter->second].push_back(dependency);
	}

	auto renderPassDesc = std::make_unique<RenderPassDesc>();
	auto& renderPassInfo = *renderPassDesc;
	std::vector<std::string> attachmentNames;
	attachmentNames.reserve(managedPlan.attachments.size());
	for (uint32_t attachmentIndex = 0; attachmentIndex < managedPlan.attachments.size(); ++attachmentIndex)
	{
		const RenderGraph::SubmitBatch::ManagedAttachmentPlan& attachmentPlan = managedPlan.attachments[attachmentIndex];
		Image* image = m_images[attachmentPlan.image];
		CHECK_TRUE(image != nullptr, "Render graph attachment image is not available!");
		const Image::Information& imageInfo = image->GetImageInformation();

		AttachmentDescription description;
		description.CustomizeFormat(imageInfo.format, attachmentPlan.clearValue);
		description.CustomizeSampleCount(imageInfo.samples);
		description.CustomizeLoadOperation(attachmentPlan.loadOp);
		description.CustomizeStoreOperation(attachmentPlan.storeOp);
		description.CustomizeStencilStoreLoadOperation(
			attachmentPlan.stencilLoadOp,
			attachmentPlan.stencilStoreOp);
		description.CustomizeInitialLayout(attachmentPlan.initialLayout);
		description.CustomizeFinalLayout(attachmentPlan.finalLayout);

		attachmentNames.push_back("attachment_" + std::to_string(attachmentIndex));
		renderPassInfo.AddAttachment(attachmentNames.back(), description);
	}

	for (size_t subpassIndex = 0; subpassIndex < passBatch.size(); ++subpassIndex)
	{
		CHECK_TRUE(subpassIndex < managedPlan.subpasses.size(), "Managed subpass plan is missing!");
		const RenderGraph::SubmitBatch::ManagedSubpassPlan& subpassPlan = managedPlan.subpasses[subpassIndex];
		CHECK_TRUE(subpassPlan.pass == passBatch[subpassIndex], "Managed subpass plan pass order is inconsistent!");
		SubpassDescription description;
		for (uint32_t colorLocation = 0; colorLocation < subpassPlan.colorAttachments.size(); ++colorLocation)
		{
			const uint32_t attachmentIndex = subpassPlan.colorAttachments[colorLocation];
			if (attachmentIndex == INVALID_INDEX)
			{
				continue;
			}
			CHECK_TRUE(attachmentIndex < managedPlan.attachments.size(), "Invalid color attachment index in managed subpass plan!");
			const auto& attachmentPlan = managedPlan.attachments[attachmentIndex];
			CHECK_TRUE(attachmentPlan.role == RenderGraph::ResourceUsageType::COLOR_ATTACHMENT, "Managed subpass color attachment has the wrong role!");
			if (colorLocation < subpassPlan.resolveAttachments.size() &&
				subpassPlan.resolveAttachments[colorLocation] != INVALID_INDEX)
			{
				const uint32_t resolveAttachmentIndex = subpassPlan.resolveAttachments[colorLocation];
				CHECK_TRUE(resolveAttachmentIndex < managedPlan.attachments.size(), "Invalid resolve attachment index in managed subpass plan!");
				const auto& resolvePlan = managedPlan.attachments[resolveAttachmentIndex];
				CHECK_TRUE(resolvePlan.role == RenderGraph::ResourceUsageType::RESOLVE_ATTACHMENT, "Managed subpass resolve attachment has the wrong role!");
				description.AddResolvedAttachment(
					colorLocation,
					attachmentNames[attachmentIndex],
					attachmentNames[resolveAttachmentIndex],
					attachmentPlan.finalLayout,
					resolvePlan.finalLayout);
			}
			else
			{
				description.AddColorAttachment(colorLocation, attachmentNames[attachmentIndex], attachmentPlan.finalLayout);
			}
		}
		if (subpassPlan.depthStencilAttachment.has_value())
		{
			const uint32_t attachmentIndex = subpassPlan.depthStencilAttachment.value();
			CHECK_TRUE(attachmentIndex < managedPlan.attachments.size(), "Invalid depth stencil attachment index in managed subpass plan!");
			const auto& attachmentPlan = managedPlan.attachments[attachmentIndex];
			CHECK_TRUE(attachmentPlan.role == RenderGraph::ResourceUsageType::DEPTH_STENCIL_ATTACHMENT, "Managed subpass depth stencil attachment has the wrong role!");
			description.AddDepthStencilAttachment(attachmentNames[attachmentIndex], attachmentPlan.finalLayout);
		}
		for (uint32_t preserveAttachment : subpassPlan.preserveAttachments)
		{
			CHECK_TRUE(preserveAttachment < attachmentNames.size(), "Invalid preserve attachment index!");
			description.AddPreserveAttachment(attachmentNames[preserveAttachment]);
		}
		description.AllowLocalPipelineBarrier();

		for (const RenderGraph::BarrierPlan& dependency : dependenciesBySubpass[subpassIndex])
		{
			VkPipelineStageFlags2 dstStage = 0;
			VkAccessFlags2 dstAccess = 0;
			if (dependency.resourceType == RenderGraph::ResourceType::IMAGE)
			{
				const RenderGraph::AccessState state =
					m_buildResult->GetImageAccessState(dependency.after, dependency.image, dependency.subresourceRange);
				dstStage = state.stage;
				dstAccess = state.access;
			}
			else
			{
				const RenderGraph::AccessState state = m_buildResult->GetBufferAccessState(dependency.after, dependency.buffer);
				dstStage = state.stage;
				dstAccess = state.access;
			}
			description.AddDependencyOnSubpass(
				"subpass_" + std::to_string(passToSubpass.at(dependency.before)),
				RenderGraph::_ToStageFlags(dstStage),
				RenderGraph::_ToAccessFlags(dstAccess));
		}

		const VkPipelineStageFlags2 availableStage = subpassAvailableStages[subpassIndex] != 0
			? subpassAvailableStages[subpassIndex]
			: VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
				VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
				VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
		const VkAccessFlags2 availableAccess = subpassAvailableAccesses[subpassIndex] != 0
			? subpassAvailableAccesses[subpassIndex]
			: VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
				VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
		description.CustomizeAvailableState(
			RenderGraph::_ToStageFlags(availableStage),
			RenderGraph::_ToAccessFlags(availableAccess));
		renderPassInfo.AddSubpass("subpass_" + std::to_string(subpassIndex), description);
	}

	ManagedRenderPass managedRenderPass;
	renderPassInfo.Finalize();
	managedRenderPass.renderPass = std::move(renderPassDesc);

	CHECK_TRUE(!managedPlan.attachments.empty(), "Managed render pass has no attachments!");
	const RenderGraph::SubmitBatch::ManagedAttachmentPlan& firstAttachmentPlan = managedPlan.attachments.front();
	Image* firstAttachment = m_images[firstAttachmentPlan.image];
	const VkExtent3D extent = firstAttachment->GetImageSize();
	const RenderGraph::ImageSubresourceRange firstRange = firstAttachmentPlan.subresourceRange;
	managedRenderPass.renderArea.offset = { 0, 0 };
	managedRenderPass.renderArea.extent = {
		_MipExtent(extent.width, firstRange.baseMipLevel),
		_MipExtent(extent.height, firstRange.baseMipLevel)
	};

	for (const RenderGraph::SubmitBatch::ManagedAttachmentPlan& attachment : managedPlan.attachments)
	{
		const VkExtent3D attachmentExtent = m_images[attachment.image]->GetImageSize();
		CHECK_TRUE(
			_MipExtent(attachmentExtent.width, attachment.subresourceRange.baseMipLevel) == managedRenderPass.renderArea.extent.width &&
			_MipExtent(attachmentExtent.height, attachment.subresourceRange.baseMipLevel) == managedRenderPass.renderArea.extent.height,
			"Render graph framebuffer attachments must have identical 2D size!");
	}

	FramebufferDesc framebufferInfo;
	for (uint32_t attachmentIndex = 0; attachmentIndex < managedPlan.attachments.size(); ++attachmentIndex)
	{
		const RenderGraph::SubmitBatch::ManagedAttachmentPlan& attachment = managedPlan.attachments[attachmentIndex];
		framebufferInfo.SetImageView(
			attachmentNames[attachmentIndex],
			m_images[attachment.image]->View(_MakeImageViewInfo(attachment.subresourceRange)));
	}
	managedRenderPass.framebuffer = std::make_unique<FramebufferDesc>(std::move(framebufferInfo));

	return managedRenderPass;
}

void RenderGraphInstance::_BuildCompiledGraphPlan()
{
	m_compiledPlan.submitBatches.resize(m_buildResult->GetSubmitBatchCount());

	std::unordered_map<uint64_t, uint32_t> queueSyncEdgeToIndex;

	auto funcGetQueueSyncEdgeIndex = [&](const RenderGraph::QueueSyncPlan& inPlan)->uint32_t
	{
		const uint64_t key = _MakeEdgeKey(inPlan.before, inPlan.after);
		const auto iter = queueSyncEdgeToIndex.find(key);
		if (iter != queueSyncEdgeToIndex.end())
		{
			return iter->second;
		}

		CompiledQueueSyncEdge edge;
		edge.srcQueue = inPlan.srcQueue;
		edge.dstQueue = inPlan.dstQueue;
		const uint32_t edgeIndex = static_cast<uint32_t>(m_compiledPlan.queueSyncEdges.size());
		m_compiledPlan.queueSyncEdges.push_back(edge);
		queueSyncEdgeToIndex.emplace(key, edgeIndex);
		return edgeIndex;
	};

	auto funcAppendQueueSignals = [&](const RenderGraph::SubmitBatch::PassGroupPlan& inGroup, uint32_t inSubmitIndex, std::vector<uint32_t>& inoutSignals)
	{
		for (const RenderGraph::QueueSyncPlan& plan : inGroup.queueSignalPlans)
		{
			const uint32_t edgeIndex = funcGetQueueSyncEdgeIndex(plan);
			CompiledQueueSyncEdge& edge = m_compiledPlan.queueSyncEdges[edgeIndex];
			CHECK_TRUE(edge.srcSubmit == INVALID_INDEX || edge.srcSubmit == inSubmitIndex, "Render graph queue sync source submit is inconsistent!");
			edge.srcSubmit = inSubmitIndex;
			edge.srcQueue = plan.srcQueue;
			edge.dstQueue = plan.dstQueue;
			inoutSignals.push_back(edgeIndex);
		}
	};

	auto funcAppendQueueWaits = [&](const RenderGraph::SubmitBatch::PassGroupPlan& inGroup, uint32_t inSubmitIndex, std::vector<uint32_t>& inoutWaits)
	{
		for (const RenderGraph::QueueSyncPlan& plan : inGroup.queueWaitPlans)
		{
			const uint32_t edgeIndex = funcGetQueueSyncEdgeIndex(plan);
			CompiledQueueSyncEdge& edge = m_compiledPlan.queueSyncEdges[edgeIndex];
			CHECK_TRUE(edge.dstSubmit == INVALID_INDEX || edge.dstSubmit == inSubmitIndex, "Render graph queue sync destination submit is inconsistent!");
			edge.dstSubmit = inSubmitIndex;
			edge.srcQueue = plan.srcQueue;
			edge.dstQueue = plan.dstQueue;
			// Legacy queue-family acquire operations execute outside the named stages.
			edge.waitStage = (plan.waitStage & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) != 0 ||
				_GetQueueFamily(plan.srcQueue) != _GetQueueFamily(plan.dstQueue)
				? VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT : plan.waitStage;

			inoutWaits.push_back(edgeIndex);
		}
	};
	auto funcCompileGroupBarriers = [&](const RenderGraph::SubmitBatch::PassGroupPlan& inGroup, CompiledPassGroup& inoutGroup)
	{
		inoutGroup.queueAcquire = _CompileBarrier(inGroup.prologueBarriers, BarrierCommandMode::QUEUE_ACQUIRE);
		inoutGroup.prologue = _CompileBarrier(inGroup.prologueBarriers);
		inoutGroup.epilogue = _CompileBarrier(inGroup.epilogueBarriers);
		inoutGroup.queueRelease = _CompileBarrier(inGroup.queueReleaseBarriers, BarrierCommandMode::QUEUE_RELEASE);
	};

	for (uint32_t submitIndex = 0; submitIndex < m_buildResult->GetSubmitBatchCount(); ++submitIndex)
	{
		const RenderGraph::SubmitBatch& submitBatch = m_buildResult->GetSubmitBatch(submitIndex);

		CompiledSubmitBatch& compiledSubmit = m_compiledPlan.submitBatches[submitIndex];
		compiledSubmit.graphicsGroups.resize(submitBatch.graphicsGroups.size());
		compiledSubmit.computeGroups.resize(submitBatch.computeGroups.size());

		for (uint32_t groupIndex = 0; groupIndex < submitBatch.graphicsGroups.size(); ++groupIndex)
		{
			const RenderGraph::SubmitBatch::PassGroupPlan& group = submitBatch.graphicsGroups[groupIndex];
			CHECK_TRUE(!group.passes.empty(), "Render graph graphics batch cannot be empty!");
			CompiledPassGroup& compiledGroup = compiledSubmit.graphicsGroups[groupIndex];
			compiledGroup.passes = group.passes;
			if (group.managedRenderPass)
			{
				_CompileManagedRenderPass(group, compiledGroup);
			}

			funcCompileGroupBarriers(group, compiledGroup);
			funcAppendQueueSignals(group, submitIndex, compiledSubmit.graphicsSignalSyncs);
			funcAppendQueueWaits(group, submitIndex, compiledSubmit.graphicsWaitSyncs);
		}

		for (uint32_t groupIndex = 0; groupIndex < submitBatch.computeGroups.size(); ++groupIndex)
		{
			const RenderGraph::SubmitBatch::PassGroupPlan& group = submitBatch.computeGroups[groupIndex];
			CHECK_TRUE(!group.passes.empty(), "Render graph compute group cannot be empty!");
			CompiledPassGroup& compiledGroup = compiledSubmit.computeGroups[groupIndex];
			compiledGroup.passes = group.passes;

			funcCompileGroupBarriers(group, compiledGroup);
			funcAppendQueueSignals(group, submitIndex, compiledSubmit.computeSignalSyncs);
			funcAppendQueueWaits(group, submitIndex, compiledSubmit.computeWaitSyncs);
		}
	}

	for (const CompiledQueueSyncEdge& edge : m_compiledPlan.queueSyncEdges)
	{
		CHECK_TRUE(edge.srcSubmit != INVALID_INDEX, "Render graph compiled queue sync is missing a source submit!");
		CHECK_TRUE(edge.dstSubmit != INVALID_INDEX, "Render graph compiled queue sync is missing a destination submit!");
		CHECK_TRUE(edge.srcSubmit < edge.dstSubmit, "Render graph queue sync destination must be submitted after its source!");
		CHECK_TRUE(edge.srcQueue != edge.dstQueue, "Render graph compiled queue sync must cross queues!");
	}
}

void RenderGraphInstance::_AppendPassCommands(
	PassIndex inPassIndex,
	CommandBuffer& inCommandBuffer)
{
	CHECK_TRUE(inPassIndex < m_passInfos.size(), "Invalid render graph pass index!");
	CHECK_TRUE(m_passInfos[inPassIndex].m_process != nullptr, "Render graph pass process is not set up!");

	ExecutionContext context;
	context.m_pInstance = this;
	context.m_currentPass = inPassIndex;

	CommandBuffer tmpCommandBuffer;
	context.m_pCommandBuffer = &tmpCommandBuffer;
	m_passInfos[inPassIndex].m_process(context);
	inCommandBuffer._Append(std::move(tmpCommandBuffer));
}

void RenderGraphInstance::_AppendRenderPassCommands(
	const CompiledPassGroup& inGroup,
	const ManagedRenderPass& inRenderPass,
	CommandBuffer& inCommandBuffer)
{
	auto clearValues = inRenderPass.renderPass->GetClearValues();
	for (const ClearAttachment& clear : inGroup.clearAttachments)
	{
		const PassInfo& passInfo = m_passInfos[clear.pass];
		if (clear.colorLocation != INVALID_INDEX)
		{
			const auto overrideIter = passInfo.m_colorClearValueOverrides.find(clear.colorLocation);
			if (overrideIter != passInfo.m_colorClearValueOverrides.end())
			{
				clearValues[clear.attachment].color = overrideIter->second;
			}
		}
		else if (passInfo.m_depthStencilClearValueOverride.has_value())
		{
			clearValues[clear.attachment].depthStencil = passInfo.m_depthStencilClearValueOverride.value();
		}
	}

	const auto& renderArea = inRenderPass.renderArea;
	inCommandBuffer.BeginRenderPass(*inRenderPass.renderPass, *inRenderPass.framebuffer,
		renderArea.offset.x, renderArea.offset.y, renderArea.extent.width, renderArea.extent.height,
		clearValues, VK_SUBPASS_CONTENTS_INLINE);

	ExecutionContext context;
	context.m_pInstance = this;
	context.m_pCommandBuffer = &inCommandBuffer;
	context.m_pRenderPass = inRenderPass.renderPass.get();
	for (uint32_t subpassIndex = 0; subpassIndex < inGroup.passes.size(); ++subpassIndex)
	{
		const PassIndex passIndex = inGroup.passes[subpassIndex];
		const PassInfo& passInfo = m_passInfos[passIndex];
		context.m_currentPass = passIndex;
		context.m_currentSubpass = subpassIndex;
		passInfo.m_process(context);
		if (subpassIndex + 1 < inGroup.passes.size())
		{
			inCommandBuffer.NextSubpass();
		}
	}

	inCommandBuffer.EndRenderPass();
}

auto RenderGraphInstance::_CompileBarrier(
	const std::vector<RenderGraph::BarrierPlan>& inBarrierPlans,
	BarrierCommandMode inMode) -> CompiledBarrier
{
	std::vector<RenderGraph::BarrierPlan> fixedPlans;
	std::vector<RenderGraph::BarrierPlan> dynamicPlans;
	for (const auto& plan : inBarrierPlans)
	{
		// Interior barriers on external resources still need the per-execution handle.
		const bool usesExternalResource = plan.resourceType == RenderGraph::ResourceType::IMAGE
			? m_buildResult->GetImageInfo(plan.image).m_external
			: m_buildResult->GetBufferInfo(plan.buffer).m_external;
		if (!usesExternalResource)
		{
			fixedPlans.push_back(plan);
		}
		else if (inMode == BarrierCommandMode::NORMAL)
		{
			dynamicPlans.push_back(plan);
		}
	}

	BarrierCommandData data;
	_CollectBarrierData(fixedPlans, inMode, data);
	if (dynamicPlans.empty())
	{
		return { _CreateBarrierCommand(std::move(data)) };
	}

	const auto index = static_cast<uint32_t>(m_compiledPlan.dynamicBarriers.size());
	m_compiledPlan.dynamicBarriers.push_back({
		std::make_unique<BarrierCommandData>(std::move(data)), std::move(dynamicPlans) });
	return { nullptr, index };
}

void RenderGraphInstance::_CollectBarrierData(
	const std::vector<RenderGraph::BarrierPlan>& inBarrierPlans,
	BarrierCommandMode inMode, BarrierCommandData& inoutData) const
{
	auto& parameters = inoutData.parameters;
	auto& resourceReferences = inoutData.resourceReferences;
	using ImageBarrierKey = std::tuple<RenderGraph::ImageIndex, uint32_t, uint32_t>;
	std::map<ImageBarrierKey, size_t> imageBarrierIndices;

	for (const RenderGraph::BarrierPlan& plan : inBarrierPlans)
	{
		const bool handoff = !plan.external && plan.before != INVALID_INDEX && plan.after != INVALID_INDEX &&
			m_buildResult->GetPass(plan.before).queue != m_buildResult->GetPass(plan.after).queue;
		if (handoff != (inMode != BarrierCommandMode::NORMAL))
		{
			continue;
		}
		uint32_t srcFamily = VK_QUEUE_FAMILY_IGNORED;
		uint32_t dstFamily = VK_QUEUE_FAMILY_IGNORED;
		if (handoff)
		{
			// Both native internal resource paths use exclusive sharing. External
			// resources, including concurrent images, keep caller-managed ownership.
			const uint32_t beforeFamily = _GetQueueFamily(m_buildResult->GetPass(plan.before).queue);
			const uint32_t afterFamily = _GetQueueFamily(m_buildResult->GetPass(plan.after).queue);
			if (beforeFamily != afterFamily)
			{
				srcFamily = beforeFamily;
				dstFamily = afterFamily;
			}
		}
		const bool ownershipTransfer = srcFamily != VK_QUEUE_FAMILY_IGNORED;
		if (inMode == BarrierCommandMode::QUEUE_RELEASE && !ownershipTransfer)
		{
			continue;
		}

		RenderGraph::BarrierMasks masks;
		if (plan.external)
		{
			const bool entering = plan.before == INVALID_INDEX;
			if (plan.resourceType == RenderGraph::ResourceType::BUFFER)
			{
				const ExternalBufferInfo& info = m_externalBufferInfos.at(plan.buffer).value();
				masks = m_buildResult->GetBarrierMasks(plan, entering ? info.enteringStage : info.leavingStage,
					entering ? info.enteringAccess : info.leavingAccess);
			}
			else
			{
				const ExternalImageInfo& info = m_externalImageInfos.at(plan.image).value();
				masks = m_buildResult->GetBarrierMasks(plan, entering ? info.enteringStage : info.leavingStage,
					entering ? info.enteringAccess : info.leavingAccess, entering ? info.enteringLayout : info.leavingLayout);
			}
		}
		else
		{
			masks = m_buildResult->GetBarrierMasks(plan);
		}

		if (ownershipTransfer && inMode == BarrierCommandMode::QUEUE_RELEASE)
		{
			masks.dstStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
			masks.dstAccessMask = 0;
		}
		else if (ownershipTransfer && inMode == BarrierCommandMode::QUEUE_ACQUIRE)
		{
			masks.srcStageMask = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
			masks.srcAccessMask = 0;
		}
		else if (handoff)
		{
			// The semaphore orders accesses. Any image layout transition still needs
			// a local source stage in the semaphore wait's destination scope.
			if (plan.resourceType == RenderGraph::ResourceType::BUFFER || masks.oldLayout == masks.newLayout)
			{
				continue;
			}
			masks.srcStageMask = masks.dstStageMask;
			masks.srcAccessMask = 0;
		}
		parameters.srcStageMask |= masks.srcStageMask;
		parameters.dstStageMask |= masks.dstStageMask;

		if (plan.resourceType == RenderGraph::ResourceType::IMAGE)
		{
			CHECK_TRUE(plan.image < m_images.size() && m_images[plan.image] != nullptr, "Render graph barrier image is not available!");
			const RenderGraph::ImageSubresourceRange barrierRange =
				m_buildResult->GetImageInfo(plan.image).NormalizeSubresourceRange(plan.subresourceRange);
			if (!ownershipTransfer)
			{
				// Include the hazards' availability scopes in the cell's transition.
				const ImageBarrierKey key{plan.image, barrierRange.baseMipLevel, barrierRange.baseArrayLayer};
				const auto [position, inserted] = imageBarrierIndices.emplace(key, parameters.imageBarriers.size());
				if (!inserted)
				{
					VkImageMemoryBarrier& barrier = parameters.imageBarriers[position->second];
					CHECK_TRUE(barrier.newLayout == masks.newLayout, "Render graph cell has multiple destination layouts!");
					if (masks.oldLayout != masks.newLayout)
					{
						CHECK_TRUE(barrier.oldLayout == barrier.newLayout || barrier.oldLayout == masks.oldLayout,
							"Render graph cell has conflicting layout transitions!");
						barrier.oldLayout = masks.oldLayout;
					}
					barrier.srcAccessMask |= masks.srcAccessMask;
					barrier.dstAccessMask |= masks.dstAccessMask;
					continue;
				}
			}
			const ImageView view = m_images[plan.image]->View(_MakeImageViewInfo(barrierRange));
			VkImageMemoryBarrier barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
			barrier.srcAccessMask = masks.srcAccessMask;
			barrier.dstAccessMask = masks.dstAccessMask;
			barrier.oldLayout = masks.oldLayout;
			barrier.newLayout = masks.newLayout;
			barrier.srcQueueFamilyIndex = srcFamily;
			barrier.dstQueueFamilyIndex = dstFamily;
			barrier.image = m_images[plan.image]->GetVkImage();
			barrier.subresourceRange = view.GetImageSubresourceRange();
			if (m_images[plan.image]->GetImageInformation().imageType == VK_IMAGE_TYPE_3D)
			{
				barrier.subresourceRange.layerCount = 1;
			}
			parameters.imageBarriers.push_back(barrier);
			resourceReferences.push_back(m_images[plan.image]->_GetResourceReference());
		}
		else
		{
			CHECK_TRUE(plan.buffer < m_buffers.size() && m_buffers[plan.buffer] != nullptr, "Render graph barrier buffer is not available!");
			VkBufferMemoryBarrier barrier{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
			barrier.srcAccessMask = masks.srcAccessMask;
			barrier.dstAccessMask = masks.dstAccessMask;
			barrier.srcQueueFamilyIndex = srcFamily;
			barrier.dstQueueFamilyIndex = dstFamily;
			barrier.buffer = m_buffers[plan.buffer]->GetVkBuffer();
			barrier.offset = 0;
			barrier.size = m_buffers[plan.buffer]->GetBufferInformation().size;
			parameters.bufferBarriers.push_back(barrier);
		}
	}
}

auto RenderGraphInstance::_CreateBarrierCommand(BarrierCommandData inData) -> std::unique_ptr<Command>
{
	const auto& parameters = inData.parameters;
	if (parameters.imageBarriers.empty() && parameters.bufferBarriers.empty() && parameters.memoryBarriers.empty())
	{
		return nullptr;
	}

	auto command = std::make_unique<PipelineBarrierCommand>();
	command->SetParameters(parameters);
	command->m_resourceReferences = std::move(inData.resourceReferences);
	return command;
}

auto RenderGraphInstance::_BuildExternalDependencyBindings() const -> std::vector<ExternalDependencyBinding>
{
	std::vector<ExternalDependencyBinding> bindings;
	std::unordered_map<QueueDependency*, size_t> dependencyToBinding;

	auto funcGetFirstSubmit = [](const RenderGraph::SubmitBoundary& inBoundary, RenderGraph::QueueType inQueue)->uint32_t
	{
		return inQueue == RenderGraph::QueueType::GRAPHICS
			? inBoundary.firstGraphicsSubmit
			: inBoundary.firstComputeSubmit;
	};
	auto funcGetLastSubmit = [](const RenderGraph::SubmitBoundary& inBoundary, RenderGraph::QueueType inQueue)->uint32_t
	{
		return inQueue == RenderGraph::QueueType::GRAPHICS
			? inBoundary.lastGraphicsSubmit
			: inBoundary.lastComputeSubmit;
	};
	auto funcGetOtherFirstSubmit = [](const RenderGraph::SubmitBoundary& inBoundary, RenderGraph::QueueType inQueue)->uint32_t
	{
		return inQueue == RenderGraph::QueueType::GRAPHICS
			? inBoundary.firstComputeSubmit
			: inBoundary.firstGraphicsSubmit;
	};
	auto funcBindDependency = [&bindings, &dependencyToBinding](
		QueueDependency* inDependency,
		RenderGraph::QueueType inQueue,
		uint32_t inSubmit,
		bool inWait)
	{
		if (inDependency == nullptr)
		{
			return;
		}
		CHECK_TRUE(inSubmit != INVALID_INDEX,
			"External resource dependency requires an active access on its declared queue!");

		auto [iter, inserted] = dependencyToBinding.emplace(inDependency, bindings.size());
		if (inserted)
		{
			bindings.push_back({ inDependency, inQueue });
		}
		ExternalDependencyBinding& binding = bindings[iter->second];
		CHECK_TRUE(binding.queue == inQueue,
			"One queue dependency cannot be shared by external resources on different queues!");
		if (inWait)
		{
			binding.waitSubmit = std::min(binding.waitSubmit, inSubmit);
		}
		else
		{
			binding.signalSubmit = binding.signalSubmit == INVALID_INDEX
				? inSubmit
				: std::max(binding.signalSubmit, inSubmit);
		}
	};
	auto funcBindExternalResource = [&funcGetFirstSubmit, &funcGetLastSubmit, &funcGetOtherFirstSubmit, &funcBindDependency](
		RenderGraph::QueueType inQueue,
		const RenderGraph::SubmitBoundary& inBoundary,
		QueueDependency* inAcquireDependency,
		QueueDependency* inReleaseDependency)
	{
		CHECK_TRUE(funcGetOtherFirstSubmit(inBoundary, inQueue) == INVALID_INDEX,
			"External resource was scheduled on a queue other than its declared queue!");
		funcBindDependency(inAcquireDependency, inQueue, funcGetFirstSubmit(inBoundary, inQueue), true);
		funcBindDependency(inReleaseDependency, inQueue, funcGetLastSubmit(inBoundary, inQueue), false);
	};

	for (BufferIndex index = 0; index < m_buildResult->GetBufferCount(); ++index)
	{
		const RenderGraph::BufferInfo& graphInfo = m_buildResult->GetBufferInfo(index);
		if (!graphInfo.m_external)
		{
			continue;
		}
		CHECK_TRUE(m_externalBufferInfos[index].has_value(), "External render graph buffer is not set up!");
		const ExternalBufferInfo& externalInfo = m_externalBufferInfos[index].value();
		funcBindExternalResource(
			graphInfo.m_externalAccessQueue,
			m_buildResult->GetBufferSubmitBoundary(index),
			externalInfo.pAcquireDependency,
			externalInfo.pReleaseDependency);
	}
	for (ImageIndex index = 0; index < m_buildResult->GetImageCount(); ++index)
	{
		const RenderGraph::ImageInfo& graphInfo = m_buildResult->GetImageInfo(index);
		if (!graphInfo.m_external)
		{
			continue;
		}
		CHECK_TRUE(m_externalImageInfos[index].has_value(), "External render graph image is not set up!");
		const ExternalImageInfo& externalInfo = m_externalImageInfos[index].value();
		funcBindExternalResource(
			graphInfo.m_externalAccessQueue,
			m_buildResult->GetImageSubmitBoundary(index),
			externalInfo.pAcquireDependency,
			externalInfo.pReleaseDependency);
	}

	return bindings;
}

void RenderGraphInstance::Execute(const ExecuteInfo& inExecuteInfo)
{
	CHECK_TRUE(inExecuteInfo.m_deviceContext != nullptr, "Render graph execution requires a device context!");
	DeviceContext& context = *inExecuteInfo.m_deviceContext;
	CHECK_TRUE(context.HasActiveFrame(), "Render graph execution requires an active frame!");
	const RenderGraph::SubmitBoundary& graphBoundary = m_buildResult->GetGraphSubmitBoundary();
	const bool usesGraphicsQueue = graphBoundary.lastGraphicsSubmit != INVALID_INDEX;
	const bool usesComputeQueue = graphBoundary.lastComputeSubmit != INVALID_INDEX;
	CHECK_TRUE(!usesGraphicsQueue || !context.HasPendingRecordings(QueueFamilyType::GRAPHICS),
		"Cannot execute a render graph while graphics recordings are pending!");
	CHECK_TRUE(!usesComputeQueue || !context.HasPendingRecordings(QueueFamilyType::COMPUTE),
		"Cannot execute a render graph while compute recordings are pending!");
	CHECK_TRUE(!usesGraphicsQueue || inExecuteInfo.m_graphicsCompletionFence != nullptr,
		"A graphics completion fence is required for this render graph execution!");
	CHECK_TRUE(!usesComputeQueue || inExecuteInfo.m_computeCompletionFence != nullptr,
		"A compute completion fence is required for this render graph execution!");
	CHECK_TRUE(
		!usesGraphicsQueue || !usesComputeQueue ||
		inExecuteInfo.m_graphicsCompletionFence != inExecuteInfo.m_computeCompletionFence,
		"Graphics and compute completion fences must be different objects!");
	CHECK_TRUE(!usesGraphicsQueue || !inExecuteInfo.m_graphicsCompletionFence->HasUnconsumedSubmission(),
		"Graphics completion fence is still bound to an unconsumed submission!");
	CHECK_TRUE(!usesComputeQueue || !inExecuteInfo.m_computeCompletionFence->HasUnconsumedSubmission(),
		"Compute completion fence is still bound to an unconsumed submission!");

	_ApplyPasses(inExecuteInfo);
	_ApplyExternalResources(inExecuteInfo);
	_BindExternalResources();

	const size_t queueSubmitCount = static_cast<size_t>(m_buildResult->GetSubmitBatchCount()) * 2;
	std::vector<std::vector<QueueDependency*>> externalWaits(queueSubmitCount);
	std::vector<std::vector<QueueDependency*>> externalSignals(queueSubmitCount);
	const std::vector<ExternalDependencyBinding> externalDependencyBindings =
		_BuildExternalDependencyBindings();

	for (const ExternalDependencyBinding& binding : externalDependencyBindings)
	{
		CHECK_TRUE(binding.dependency != nullptr, "External resource queue dependency is null!");
		const bool hasWait = binding.waitSubmit != INVALID_INDEX;
		const bool hasSignal = binding.signalSubmit != INVALID_INDEX;
		CHECK_TRUE(!hasWait || binding.dependency->HasPendingSignal(),
			"External acquire dependency has no pending signal!");
		CHECK_TRUE(!hasWait || context.OwnsPendingSignal(*binding.dependency),
			"External acquire dependency was signaled on a different device context!");
		CHECK_TRUE(hasWait || !hasSignal || !binding.dependency->HasPendingSignal(),
			"External release dependency already has a pending signal!");
		if (hasWait && hasSignal)
		{
			CHECK_TRUE(binding.waitSubmit <= binding.signalSubmit,
				"External resource dependency signal precedes its wait!");
		}

		const size_t queueOffset = binding.queue == RenderGraph::QueueType::GRAPHICS ? 0 : 1;
		if (hasWait)
		{
			externalWaits[static_cast<size_t>(binding.waitSubmit) * 2 + queueOffset].push_back(binding.dependency);
		}
		if (hasSignal)
		{
			externalSignals[static_cast<size_t>(binding.signalSubmit) * 2 + queueOffset].push_back(binding.dependency);
		}
	}

	std::vector<ManagedRenderPass> dynamicRenderPasses;
	dynamicRenderPasses.reserve(m_compiledPlan.dynamicRenderPasses.size());
	for (const auto* group : m_compiledPlan.dynamicRenderPasses)
	{
		dynamicRenderPasses.push_back(_CreateManagedRenderPass(*group));
	}

	std::vector<std::unique_ptr<Command>> dynamicBarrierCommands;
	dynamicBarrierCommands.reserve(m_compiledPlan.dynamicBarriers.size());
	for (const DynamicBarrier& barrier : m_compiledPlan.dynamicBarriers)
	{
		// Keep the original command's combined stage scopes for mixed batches.
		BarrierCommandData data = *barrier.fixedData;
		_CollectBarrierData(barrier.plans, BarrierCommandMode::NORMAL, data);
		dynamicBarrierCommands.push_back(_CreateBarrierCommand(std::move(data)));
	}

	std::vector<std::unique_ptr<QueueDependency>> queueSyncDependencies;
	bool submissionStarted = false;
	auto submitGraphBatch = [&](QueueFamilyType queue, std::vector<CommandBuffer> buffers, const SubmissionSyncInfo& syncInfo)
	{
		context.CommitCommandsToQueue(queue, std::move(buffers));
		submissionStarted = true;
		context.SubmitQueue(queue, syncInfo);
	};
	queueSyncDependencies.reserve(m_compiledPlan.queueSyncEdges.size());
	for (uint32_t edgeIndex = 0; edgeIndex < m_compiledPlan.queueSyncEdges.size(); ++edgeIndex)
	{
		queueSyncDependencies.push_back(std::make_unique<QueueDependency>());
	}

	auto appendBarrier = [&](const CompiledBarrier& inBarrier, CommandBuffer& inCommandBuffer)
	{
		const Command* command = inBarrier.dynamicIndex == INVALID_INDEX
			? inBarrier.command.get() : dynamicBarrierCommands[inBarrier.dynamicIndex].get();
		if (command != nullptr)
		{
			inCommandBuffer._AppendCommands(&command, 1);
		}
	};

	auto buildCommandBuffers = [&](const std::vector<CompiledPassGroup>& inGroups) -> std::vector<CommandBuffer>
	{
		if (inGroups.empty()) return {};

		std::vector<CommandBuffer> buffers;
		const bool splitGroups = inExecuteInfo.m_independentPassGroupRecording;
		buffers.reserve(splitGroups ? inGroups.size() : 1);
		for (const CompiledPassGroup& group : inGroups)
		{
			if (buffers.empty() || splitGroups)
			{
				buffers.emplace_back();
			}
			CommandBuffer& commandBuffer = buffers.back();
			appendBarrier(group.queueAcquire, commandBuffer);
			appendBarrier(group.prologue, commandBuffer);
			if (group.renderPass.has_value())
			{
				_AppendRenderPassCommands(group, group.renderPass.value(), commandBuffer);
			}
			else if (group.dynamicRenderPass != INVALID_INDEX)
			{
				_AppendRenderPassCommands(group, dynamicRenderPasses[group.dynamicRenderPass], commandBuffer);
			}
			else
			{
				for (PassIndex passIndex : group.passes)
				{
					_AppendPassCommands(passIndex, commandBuffer);
				}
			}
			appendBarrier(group.epilogue, commandBuffer);
			appendBarrier(group.queueRelease, commandBuffer);
		}
		return buffers;
	};

	auto funcFillSyncInfo = [&](const std::vector<uint32_t>& inWaits, const std::vector<uint32_t>& inSignals)->SubmissionSyncInfo
	{
		SubmissionSyncInfo syncInfo;
		for (uint32_t syncEdge : inWaits)
		{
			CHECK_TRUE(syncEdge < queueSyncDependencies.size(), "Invalid render graph queue wait sync edge!");
			CHECK_TRUE(queueSyncDependencies[syncEdge] != nullptr, "Render graph wait dependency is missing!");
			syncInfo.AddWaitQueueDependency(*queueSyncDependencies[syncEdge], m_compiledPlan.queueSyncEdges[syncEdge].waitStage);
		}

		for (uint32_t syncEdge : inSignals)
		{
			CHECK_TRUE(syncEdge < queueSyncDependencies.size(), "Invalid render graph queue signal sync edge!");
			CHECK_TRUE(queueSyncDependencies[syncEdge] != nullptr, "Render graph signal dependency is missing!");
			syncInfo.AddSignalQueueDependency(*queueSyncDependencies[syncEdge]);
		}

		return syncInfo;
	};

	auto funcAppendExternalSync = [&](SubmissionSyncInfo& inoutSyncInfo, uint32_t inSubmitIndex, RenderGraph::QueueType inQueue)
	{
		const size_t index = static_cast<size_t>(inSubmitIndex) * 2 + (inQueue == RenderGraph::QueueType::GRAPHICS ? 0 : 1);
		for (QueueDependency* dependency : externalWaits[index])
		{
			CHECK_TRUE(dependency != nullptr, "External queue wait dependency is null!");
			inoutSyncInfo.AddWaitQueueDependency(*dependency, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
		}
		for (QueueDependency* dependency : externalSignals[index])
		{
			CHECK_TRUE(dependency != nullptr, "External queue signal dependency is null!");
			inoutSyncInfo.AddSignalQueueDependency(*dependency);
		}
	};

	try
	{
		for (uint32_t submitIndex = 0; submitIndex < m_compiledPlan.submitBatches.size(); ++submitIndex)
		{
			const CompiledSubmitBatch& submitBatch = m_compiledPlan.submitBatches[submitIndex];
			auto graphicsCommandBuffers = buildCommandBuffers(submitBatch.graphicsGroups);
			auto computeCommandBuffers = buildCommandBuffers(submitBatch.computeGroups);

			if (!submitBatch.graphicsGroups.empty())
			{
				SubmissionSyncInfo syncInfo = funcFillSyncInfo(submitBatch.graphicsWaitSyncs, submitBatch.graphicsSignalSyncs);
				funcAppendExternalSync(syncInfo, submitIndex, RenderGraph::QueueType::GRAPHICS);
				if (submitIndex == graphBoundary.lastGraphicsSubmit)
				{
					syncInfo.SetFence(*inExecuteInfo.m_graphicsCompletionFence);
				}
				submitGraphBatch(QueueFamilyType::GRAPHICS, std::move(graphicsCommandBuffers), syncInfo);
			}
			if (!submitBatch.computeGroups.empty())
			{
				SubmissionSyncInfo syncInfo = funcFillSyncInfo(submitBatch.computeWaitSyncs, submitBatch.computeSignalSyncs);
				funcAppendExternalSync(syncInfo, submitIndex, RenderGraph::QueueType::COMPUTE);
				if (submitIndex == graphBoundary.lastComputeSubmit)
				{
					syncInfo.SetFence(*inExecuteInfo.m_computeCompletionFence);
				}
				submitGraphBatch(QueueFamilyType::COMPUTE, std::move(computeCommandBuffers), syncInfo);
			}
		}
		for (const std::unique_ptr<QueueDependency>& dependency : queueSyncDependencies)
		{
			CHECK_TRUE(dependency != nullptr && !dependency->HasPendingSignal(),
				"Render graph execution left a pending queue dependency!");
		}
	}
	catch (...)
	{
		if (submissionStarted) std::terminate();
		throw;
	}
}

#endif // MY_VULKAN_ENABLE_RENDER_GRAPH
