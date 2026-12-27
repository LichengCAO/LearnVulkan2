#include "common.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string_view>
#include <thread>
#include <utility>
#include "my_vulkan/render_context/private/submission_manager.h"
#include "utility/task_scheduler.h"
#include "utility/utils.h"

#if MY_VULKAN_ENABLE_RENDER_GRAPH
#include "utility/render_graph/render_graph.h"
#include "utility/render_graph/render_graph_instance.h"
#include <concepts>
#endif

#if MY_VULKAN_ENABLE_RENDER_GRAPH
template <typename Argument>
concept ResolvesRenderGraphBuffer = requires(RenderGraphInstance::ExecutionContext& inContext, const Argument& inArgument)
{
	{ inContext.ResolveBuffer(inArgument) } -> std::same_as<Buffer*>;
};

template <typename Argument>
concept ResolvesRenderGraphImage = requires(RenderGraphInstance::ExecutionContext& inContext, const Argument& inArgument)
{
	{ inContext.ResolveImage(inArgument) } -> std::same_as<Image*>;
};

static_assert(ResolvesRenderGraphBuffer<RenderGraph::BufferHandle>);
static_assert(ResolvesRenderGraphImage<RenderGraph::ImageHandle>);
static_assert(!ResolvesRenderGraphBuffer<RenderGraph::ImageHandle>);
static_assert(!ResolvesRenderGraphImage<RenderGraph::BufferHandle>);
static_assert(!ResolvesRenderGraphBuffer<uint32_t>);
static_assert(!ResolvesRenderGraphImage<uint32_t>);

struct RenderGraphTestProbe
{
	static void AppendBorrowedCommands(CommandBuffer& inBuffer, const Command* const* inCommands, size_t inCount)
	{
		inBuffer._AppendCommands(inCommands, inCount);
	}
	static void BeginRenderPass(CommandBuffer& inBuffer,
		const BeginRenderPassCommand::Parameters& inParameters, uint32_t inSubpassCount = 1)
	{
			RenderPassDesc pass;
			for (uint32_t index = 0; index < inSubpassCount; ++index)
				pass.AddSubpass(std::to_string(index), SubpassDescription{});
			pass.Finalize();
			FramebufferDesc framebuffer;
			framebuffer.CustomizeSize(1, 1);
			inBuffer.BeginRenderPass(pass, framebuffer, 0, 0, 1, 1, inParameters.clearValues, inParameters.contents);
	}
	struct GraphicsGroupSummary
	{
		std::vector<std::string> passes;
		bool managedRenderPass = false;
		uint32_t attachmentCount = 0;
		uint32_t subpassCount = 0;
		std::vector<uint32_t> preserveCounts;
		std::vector<VkAttachmentLoadOp> loadOps;
		std::vector<VkAttachmentStoreOp> storeOps;
	};

	static auto GetGraphicsGroups(const RenderGraph& inGraph) -> std::vector<GraphicsGroupSummary>
	{
		std::vector<GraphicsGroupSummary> summaries;
		for (const RenderGraph::SubmitBatch& submitBatch : inGraph.m_buildResult->submitBatches)
		{
			for (const RenderGraph::SubmitBatch::PassGroupPlan& group : submitBatch.graphicsGroups)
			{
				GraphicsGroupSummary summary;
				summary.managedRenderPass = group.managedRenderPass;
				for (RenderGraph::PassIndex passIndex : group.passes)
				{
					summary.passes.push_back(inGraph.m_buildResult->GetPass(passIndex).name);
				}
				if (group.renderPassPlan.has_value())
				{
					summary.attachmentCount = static_cast<uint32_t>(group.renderPassPlan->attachments.size());
					summary.subpassCount = static_cast<uint32_t>(group.renderPassPlan->subpasses.size());
					for (const auto& attachment : group.renderPassPlan->attachments)
					{
						summary.loadOps.push_back(attachment.loadOp);
						summary.storeOps.push_back(attachment.storeOp);
					}
					for (const auto& subpass : group.renderPassPlan->subpasses)
					{
						summary.preserveCounts.push_back(static_cast<uint32_t>(subpass.preserveAttachments.size()));
					}
				}
				summaries.push_back(std::move(summary));
			}
		}
		return summaries;
	}

	static auto GetBuiltImageUsage(const RenderGraph& inGraph, const std::string& inName) -> VkImageUsageFlags
	{
		return inGraph.m_buildResult->GetImageInfo(inGraph.m_buildResult->GetImageIndex(inName)).m_usage;
	}

	static auto GetManagedSubpassPlan(
		const RenderGraph& inGraph,
		const std::string& inPassName) -> RenderGraph::SubmitBatch::ManagedSubpassPlan
	{
		const RenderGraph::PassIndex passIndex = inGraph.m_buildResult->GetPassIndex(inPassName);
		for (const RenderGraph::SubmitBatch& submitBatch : inGraph.m_buildResult->submitBatches)
		{
			for (const RenderGraph::SubmitBatch::PassGroupPlan& group : submitBatch.graphicsGroups)
			{
				if (!group.renderPassPlan.has_value())
				{
					continue;
				}
				for (const auto& subpass : group.renderPassPlan->subpasses)
				{
					if (subpass.pass == passIndex)
					{
						return subpass;
					}
				}
			}
		}
		CHECK_TRUE(false, "Managed subpass plan was not found!");
		return {};
	}

	static auto ReplayImagePrologueBarriers(
		const RenderGraph::BuildResult& inPlan,
		const RenderGraph::SubmitBatch::PassGroupPlan& inGroup,
		RenderGraph::ImageIndex inImage,
		const RenderGraph::ImageSubresourceRange& inRange,
		VkImageLayout& inoutLayout) -> std::vector<RenderGraph::BarrierMasks>
	{
		std::vector<RenderGraph::BarrierMasks> scopes;
		bool transitioned = false;
		for (const auto& barrier : inGroup.prologueBarriers)
		{
			if (barrier.image != inImage || !barrier.subresourceRange.Overlap(inRange))
				continue;
			CHECK_TRUE(barrier.subresourceRange == inRange, "Barrier must target the used mip and array layer!");
			const auto masks = inPlan.GetBarrierMasks(barrier);
			if (masks.oldLayout != masks.newLayout)
			{
				CHECK_TRUE(!transitioned && masks.oldLayout == inoutLayout,
					"An image prologue must transition a physical subresource once from its current layout!");
				inoutLayout = masks.newLayout;
				transitioned = true;
			}
			scopes.push_back(masks);
		}
		return scopes;
	}

	static auto OpaqueGraphicsPreservesRenderPassScope() -> bool
	{
		RenderGraph graph;
		RenderGraph::GraphicsPassInfo graphicsPass;
		graphicsPass.SetNeverCull();
		graph.AddPass("opaque", graphicsPass);
		graph.Build();

		RenderGraphInstance instance(graph.GetBuildResult());
		RenderGraphInstance::PassInfo passInfo;
		passInfo.SetProcess([](RenderGraphInstance::ExecutionContext& inContext)
		{
			inContext.RecordCommands([](CommandBuffer& inCommandBuffer)
			{
				BeginRenderPassCommand::Parameters parameters;
				parameters.renderPass = (VkRenderPass)1;
				parameters.framebuffer = (VkFramebuffer)1;
				RenderGraphTestProbe::BeginRenderPass(inCommandBuffer, parameters);
				inCommandBuffer.EndRenderPass();
			});
		});
		RenderGraphInstance::ExecuteInfo executeInfo;
		executeInfo.SetUpPass("opaque", passInfo);
		instance._ApplyPasses(executeInfo);
		CommandBuffer commands;
		instance._AppendPassCommands(graph.m_buildResult->GetPassIndex("opaque"), commands);
		return commands.m_commands.size() == 2 &&
			dynamic_cast<const BeginRenderPassCommand*>(commands.m_commands[0]) != nullptr &&
			dynamic_cast<const EndRenderPassCommand*>(commands.m_commands[1]) != nullptr;
	}

	static auto PassInfoClearOverridesCanBeCustomized() -> bool
	{
		RenderGraphInstance::PassInfo passInfo;
		VkClearColorValue clear{};
		clear.float32[0] = 0.25f;
		passInfo.CustomizeColorClearValue(0, clear);
		VkClearDepthStencilValue depth{ 0.5f, 1 };
		passInfo.CustomizeDepthStencilClearValue(depth);
		return passInfo.m_colorClearValueOverrides.size() == 1 &&
			passInfo.m_depthStencilClearValueOverride.has_value() &&
			passInfo.m_depthStencilClearValueOverride->depth == depth.depth &&
			passInfo.m_depthStencilClearValueOverride->stencil == depth.stencil;
	}

	static void ApplyPasses(
		RenderGraphInstance& inInstance,
		const RenderGraphInstance::ExecuteInfo& inExecuteInfo)
	{
		inInstance._ApplyPasses(inExecuteInfo);
	}

	static auto SharedExternalDependenciesAreAggregated() -> bool
	{
		RenderGraph graph;
		RenderGraph::BufferInfo buffer;
		buffer.SetAsExternal(RenderGraph::QueueType::COMPUTE);
		graph.AddBuffer("a", buffer);
		graph.AddBuffer("b", buffer);

		RenderGraph::ComputePassInfo pass;
		pass.AddDescriptorStorageBuffer("a", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		pass.AddDescriptorStorageBuffer("b", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("write", pass);
		graph.Build();

		QueueDependency sharedDependency;
		RenderGraphInstance::ExternalBufferInfo bufferA;
		bufferA.pBuffer = reinterpret_cast<Buffer*>(static_cast<uintptr_t>(1));
		bufferA.pAcquireDependency = &sharedDependency;
		bufferA.pReleaseDependency = &sharedDependency;
		RenderGraphInstance::ExternalBufferInfo bufferB = bufferA;
		bufferB.pBuffer = reinterpret_cast<Buffer*>(static_cast<uintptr_t>(2));

		RenderGraphInstance::ExecuteInfo executeInfo;
		executeInfo.SetUpExternalBuffer("a", bufferA);
		executeInfo.SetUpExternalBuffer("b", bufferB);

		RenderGraphInstance instance(graph.GetBuildResult());
		instance._ApplyExternalResources(executeInfo);
		const std::vector<RenderGraphInstance::ExternalDependencyBinding> bindings =
			instance._BuildExternalDependencyBindings();
		return bindings.size() == 1 &&
			bindings.front().dependency == &sharedDependency &&
			bindings.front().queue == RenderGraph::QueueType::COMPUTE &&
			bindings.front().waitSubmit != RenderGraph::INVALID_INDEX &&
			bindings.front().signalSubmit != RenderGraph::INVALID_INDEX;
	}

	static auto GetScheduledPassNames(const RenderGraph& inGraph) -> std::vector<std::string>
	{
		std::vector<std::string> names;

		for (uint32_t submitIndex = 0; submitIndex < inGraph.m_buildResult->GetSubmitBatchCount(); ++submitIndex)
		{
			const RenderGraph::SubmitBatch& submitBatch = inGraph.m_buildResult->GetSubmitBatch(submitIndex);
			auto funcCollectGroupNames = [&](const std::vector<RenderGraph::SubmitBatch::PassGroupPlan>& inGroups)
			{
				for (const RenderGraph::SubmitBatch::PassGroupPlan& group : inGroups)
				{
					for (const RenderGraph::PassIndex passIndex : group.passes)
					{
						CHECK_TRUE(passIndex < inGraph.m_passes.size(), "Invalid scheduled render graph pass!");
						names.push_back(inGraph.m_passes[passIndex].name);
					}
				}
			};

			funcCollectGroupNames(submitBatch.graphicsGroups);
			funcCollectGroupNames(submitBatch.computeGroups);
		}

		return names;
	}

	struct CrossQueueBuildSummary
	{
		uint32_t submitBatchCount = 0;
		uint32_t graphicsReleaseBarrierCount = 0;
		uint32_t graphicsAcquireBarrierCount = 0;
		uint32_t graphicsSignalPlanCount = 0;
		uint32_t graphicsWaitPlanCount = 0;
		uint32_t computeReleaseBarrierCount = 0;
		uint32_t computeAcquireBarrierCount = 0;
		uint32_t computeSignalPlanCount = 0;
		uint32_t computeWaitPlanCount = 0;
	};

	static auto SummarizeCrossQueueBuild(const RenderGraph& inGraph) -> CrossQueueBuildSummary
	{
		CrossQueueBuildSummary summary;
		summary.submitBatchCount = static_cast<uint32_t>(inGraph.m_buildResult->GetSubmitBatchCount());

		for (uint32_t submitIndex = 0; submitIndex < inGraph.m_buildResult->GetSubmitBatchCount(); ++submitIndex)
		{
			const RenderGraph::SubmitBatch& submitBatch = inGraph.m_buildResult->GetSubmitBatch(submitIndex);
			for (const RenderGraph::SubmitBatch::PassGroupPlan& group : submitBatch.graphicsGroups)
			{
				summary.graphicsReleaseBarrierCount += static_cast<uint32_t>(group.queueReleaseBarriers.size());
				summary.graphicsSignalPlanCount += static_cast<uint32_t>(group.queueSignalPlans.size());
				summary.graphicsWaitPlanCount += static_cast<uint32_t>(group.queueWaitPlans.size());
				for (const RenderGraph::BarrierPlan& plan : group.prologueBarriers)
				{
					if (plan.before < inGraph.m_passes.size() &&
						inGraph.m_passes[plan.before].queue != RenderGraph::QueueType::GRAPHICS)
					{
						++summary.graphicsAcquireBarrierCount;
					}
				}
			}

			for (const RenderGraph::SubmitBatch::PassGroupPlan& group : submitBatch.computeGroups)
			{
				summary.computeReleaseBarrierCount += static_cast<uint32_t>(group.queueReleaseBarriers.size());
				summary.computeSignalPlanCount += static_cast<uint32_t>(group.queueSignalPlans.size());
				summary.computeWaitPlanCount += static_cast<uint32_t>(group.queueWaitPlans.size());
				for (const RenderGraph::BarrierPlan& plan : group.prologueBarriers)
				{
					if (plan.before < inGraph.m_passes.size() &&
						inGraph.m_passes[plan.before].queue != RenderGraph::QueueType::COMPUTE)
					{
						++summary.computeAcquireBarrierCount;
					}
				}
			}
		}

		return summary;
	}

	static auto GetBuiltBufferIndex(const RenderGraph& inGraph, const std::string& inName) -> RenderGraph::BufferIndex
	{
		return inGraph.m_buildResult->GetBufferIndex(inName);
	}

	static auto GetBuiltImageIndex(const RenderGraph& inGraph, const std::string& inName) -> RenderGraph::ImageIndex
	{
		return inGraph.m_buildResult->GetImageIndex(inName);
	}

	static auto GetBuiltBufferCount(const RenderGraph& inGraph) -> size_t
	{
		return inGraph.m_buildResult->GetBufferCount();
	}

	static auto GetBuiltImageCount(const RenderGraph& inGraph) -> size_t
	{
		return inGraph.m_buildResult->GetImageCount();
	}

	static auto GetInputBufferUsageIndex(
		const RenderGraph& inGraph,
		const std::string& inPassName,
		const std::string& inBufferName) -> RenderGraph::BufferIndex
	{
		const RenderGraph::PassRecord& pass = inGraph.m_passes[inGraph._GetPassIndex(inPassName)];
		for (const RenderGraph::BufferUsage& usage : pass.bufferUsages)
		{
			if (usage.buffer == inBufferName)
			{
				return usage.bufferIndex;
			}
		}
		return RenderGraph::INVALID_INDEX;
	}

	static auto GetInputImageUsageIndex(
		const RenderGraph& inGraph,
		const std::string& inPassName,
		const std::string& inImageName) -> RenderGraph::ImageIndex
	{
		const RenderGraph::PassRecord& pass = inGraph.m_passes[inGraph._GetPassIndex(inPassName)];
		for (const RenderGraph::ImageUsage& usage : pass.imageUsages)
		{
			if (usage.image == inImageName)
			{
				return usage.imageIndex;
			}
		}
		return RenderGraph::INVALID_INDEX;
	}

	static auto GetBuiltBufferUsageIndex(
		const RenderGraph& inGraph,
		const std::string& inPassName,
		const std::string& inBufferName) -> RenderGraph::BufferIndex
	{
		const RenderGraph::PassRecord& pass = inGraph.m_buildResult->GetPass(inGraph.m_buildResult->GetPassIndex(inPassName));
		for (const RenderGraph::BufferUsage& usage : pass.bufferUsages)
		{
			if (usage.buffer == inBufferName)
			{
				return usage.bufferIndex;
			}
		}
		return RenderGraph::INVALID_INDEX;
	}

	static auto GetBuiltImageUsageIndex(
		const RenderGraph& inGraph,
		const std::string& inPassName,
		const std::string& inImageName) -> RenderGraph::ImageIndex
	{
		const RenderGraph::PassRecord& pass = inGraph.m_buildResult->GetPass(inGraph.m_buildResult->GetPassIndex(inPassName));
		for (const RenderGraph::ImageUsage& usage : pass.imageUsages)
		{
			if (usage.image == inImageName)
			{
				return usage.imageIndex;
			}
		}
		return RenderGraph::INVALID_INDEX;
	}

	static auto GetInputPassAdjacencyCount(const RenderGraph& inGraph, const std::string& inPassName) -> size_t
	{
		return inGraph.m_passes[inGraph._GetPassIndex(inPassName)].adjacency.size();
	}

	static auto FindFirstImagePrologueBarrierRange(
		const RenderGraph& inGraph,
		const std::string& inName) -> std::optional<RenderGraph::ImageSubresourceRange>
	{
		const RenderGraph::ImageIndex imageIndex = inGraph.m_buildResult->GetImageIndex(inName);
		for (uint32_t submitIndex = 0; submitIndex < inGraph.m_buildResult->GetSubmitBatchCount(); ++submitIndex)
		{
			const RenderGraph::SubmitBatch& submitBatch = inGraph.m_buildResult->GetSubmitBatch(submitIndex);
			auto funcFindInGroups = [&](const std::vector<RenderGraph::SubmitBatch::PassGroupPlan>& inGroups) -> std::optional<RenderGraph::ImageSubresourceRange>
			{
				for (const RenderGraph::SubmitBatch::PassGroupPlan& group : inGroups)
				{
					for (const RenderGraph::BarrierPlan& plan : group.prologueBarriers)
					{
						if (plan.resourceType == RenderGraph::ResourceType::IMAGE && plan.image == imageIndex)
						{
							return plan.subresourceRange;
						}
					}
				}

				return std::nullopt;
			};

			if (std::optional<RenderGraph::ImageSubresourceRange> range = funcFindInGroups(submitBatch.graphicsGroups))
			{
				return range;
			}
			if (std::optional<RenderGraph::ImageSubresourceRange> range = funcFindInGroups(submitBatch.computeGroups))
			{
				return range;
			}
		}

		return std::nullopt;
	}
};
#endif // MY_VULKAN_ENABLE_RENDER_GRAPH

struct CommandQueueManagerTestProbe
{
	static auto DeduplicatesAliasedQueueRoles()->bool
	{
		SubmissionManager manager(SubmissionManager::UninitializedTag{});
		const VkQueue queue = reinterpret_cast<VkQueue>(static_cast<uintptr_t>(1));
		const VkQueue transferHandle = reinterpret_cast<VkQueue>(static_cast<uintptr_t>(2));
		const size_t graphicsQueue = manager._RegisterQueue(QueueFamilyType::GRAPHICS, queue);
		const size_t computeQueue = manager._RegisterQueue(QueueFamilyType::COMPUTE, queue);
		const size_t transferQueue = manager._RegisterQueue(QueueFamilyType::TRANSFER, transferHandle);
		return graphicsQueue == computeQueue &&
			transferQueue != graphicsQueue &&
			manager.m_queueStateCount == 2;
	}

	static auto AliasedRolesShareSubmissionVersions()->bool
	{
		SubmissionManager manager(SubmissionManager::UninitializedTag{});
		const VkQueue queue = reinterpret_cast<VkQueue>(static_cast<uintptr_t>(1));
		manager._RegisterQueue(QueueFamilyType::GRAPHICS, queue);
		manager._RegisterQueue(QueueFamilyType::COMPUTE, queue);
		auto [queueStateIndex, state] = manager._GetQueueState(QueueFamilyType::GRAPHICS);
		state.tailFrontier.Advance(queueStateIndex);
		state.tailFrontier.Advance(queueStateIndex);
		const auto [computeQueueStateIndex, computeState] =
			manager._GetQueueState(QueueFamilyType::COMPUTE);
		(void)computeState;
		return state.tailFrontier.GetVersion(queueStateIndex) == 2 &&
			computeQueueStateIndex == queueStateIndex;
	}

};

namespace
{
	void TestSubmissionFrontierPropagation()
	{
		SubmissionFrontier graphicsFrontier;
		graphicsFrontier.Advance(0);

		SubmissionFrontier computeFrontier;
		computeFrontier.Merge(graphicsFrontier);
		computeFrontier.Advance(1);

		SubmissionFrontier completedFrontier;
		completedFrontier.Merge(computeFrontier);
		CHECK_TRUE(completedFrontier.Covers(0, 1),
			"Compute completion must cover the graphics dependency it waited on!");
		CHECK_TRUE(completedFrontier.Covers(1, 1),
			"Compute completion must cover its own submission version!");
		CHECK_TRUE(completedFrontier.Covers(computeFrontier),
			"A completion frontier must cover every dependency component of the submission!");
		CHECK_TRUE(!completedFrontier.Covers(0, 2),
			"A completion frontier must not cover a newer graphics submission!");

		SubmissionFrontier independentComputeFrontier;
		independentComputeFrontier.Advance(1);
		CHECK_TRUE(!independentComputeFrontier.Covers(0, 1),
			"An unrelated compute completion must not advance graphics completion!");
	}

	void TestCommandQueueRoleDeduplication()
	{
		CHECK_TRUE(CommandQueueManagerTestProbe::DeduplicatesAliasedQueueRoles(),
			"Logical queue roles sharing one Vulkan queue must share one queue state!");
		CHECK_TRUE(CommandQueueManagerTestProbe::AliasedRolesShareSubmissionVersions(),
			"Aliased queue roles must share one submission version sequence!");
	}

	void TestTaskSchedulerDependencies()
	{
		std::atomic_uint completedRoots = 0;
		std::atomic_bool joinedBoth = false;
		bool completedChain = false;
		MySinglThreadTask first([&] { ++completedRoots; });
		MyMultiThreadTask second([&](uint32_t, uint32_t, uint32_t) { ++completedRoots; });
		MyMultiThreadTask join([&](uint32_t, uint32_t, uint32_t) { joinedBoth = completedRoots.load() == 2; });
		MySinglThreadTask finish([&] { completedChain = joinedBoth.load(); });
		join.DependOn(first);
		join.DependOn(second);
		finish.DependOn(first);
		finish.DependOn(join);

		auto& scheduler = MyTaskScheduler::GetInstance();
		scheduler.Create();
		scheduler.AddSingleThreadTask(first);
		bool externalWaitRejected = false;
		std::thread external([&]
		{
			try { scheduler.WaitForTask(first); }
			catch (const std::runtime_error&) { externalWaitRejected = true; }
		});
		external.join();
		scheduler.AddMutiThreadTask(second);
		scheduler.WaitForTask(finish);
		scheduler.Destroy();
		CHECK_TRUE(externalWaitRejected, "An unregistered host thread cannot wait on the scheduler!");
		CHECK_TRUE(completedChain, "A dependent task must run after all of its prerequisites!");
	}

	void TestFileUtilities()
	{
		CHECK_TRUE(common_utils::GetFileExtension("v1.0/README").empty() &&
			common_utils::GetFileExtension("v1.0/.config").empty() &&
			common_utils::GetFileExtension("v1.0/archive.tar.gz") == "gz",
			"File extensions must be taken from the final filename!");

		const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
		const auto directory = std::filesystem::temp_directory_path() / ("learn_vulkan_file_" + std::to_string(stamp));
		CHECK_TRUE(std::filesystem::create_directory(directory), "Cannot create test directory!");
		const auto cleanup = [](const std::filesystem::path* path)
		{
			std::error_code error;
			std::filesystem::remove_all(*path, error);
		};
		const std::unique_ptr<const std::filesystem::path, decltype(cleanup)> owner(&directory, cleanup);
		const auto path = directory / "bytes";
		std::vector<uint8_t> bytes{42};
		bool rejected = false;
		try { common_utils::ReadFile(path.string(), bytes); }
		catch (const std::runtime_error&) { rejected = true; }
		CHECK_TRUE(rejected && bytes == std::vector<uint8_t>{42}, "A failed read must preserve the output!");
		{ std::ofstream file(path, std::ios::binary); }
		common_utils::ReadFile(path.string(), bytes);
		CHECK_TRUE(bytes.empty(), "An empty file must replace the previous output!");
		{ std::ofstream file(path, std::ios::binary); file.write("A\0B", 3); }
		common_utils::ReadFile(path.string(), bytes);
		CHECK_TRUE((bytes == std::vector<uint8_t>{'A', 0, 'B'}), "Binary reads must preserve embedded zeroes!");
	}

#if MY_VULKAN_ENABLE_RENDER_GRAPH

#if defined(VK_EXT_mesh_shader)
	void TestRenderGraphGraphicsStageOrder()
	{
		RenderGraph graph;
		auto addWriter = [&](const char* name, VkPipelineStageFlags2 stages)
		{
			RenderGraph::BufferInfo buffer;
			buffer.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
			graph.AddBuffer(name, buffer);
			RenderGraph::GraphicsPassInfo pass;
			pass.AddDescriptorStorageBuffer(name, stages);
			graph.AddPass(name, pass);
		};
		// Independent passes, declared in reverse order of their earliest stage.
		addWriter("fragment", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
		addWriter("mesh", VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT);
		addWriter("task", VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
		addWriter("vertex", VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT);

		const auto plan = graph.Build();
		std::vector<std::string> names;
		for (uint32_t i = 0; i < plan->GetSubmitBatchCount(); ++i)
			for (const auto& group : plan->GetSubmitBatch(i).graphicsGroups)
				for (const auto pass : group.passes)
					names.push_back(plan->GetPass(pass).name);
		const std::vector<std::string> expected{ "vertex", "task", "mesh", "fragment" };
		CHECK_TRUE(names == expected, "Ready graphics passes must consider task and mesh before fragment!");
	}
#endif

	void TestSharedExternalDependenciesAreAggregated()
	{
		CHECK_TRUE(RenderGraphTestProbe::SharedExternalDependenciesAreAggregated(),
			"External resources sharing one queue dependency must produce one aggregated binding!");
	}

	void ExpectThrows(const std::function<void()>& inProcess, const std::string& inMessageFragment)
	{
		try
		{
			inProcess();
		}
		catch (const std::exception& exception)
		{
			const std::string message = exception.what();
			CHECK_TRUE(
				message.find(inMessageFragment) != std::string::npos,
				std::string("Unexpected exception: ") + message);
			return;
		}

		CHECK_TRUE(false, "Expected exception was not thrown!");
	}

	void TestRenderGraphBuildSnapshotsOutliveSource()
	{
		const auto original = []
		{
			RenderGraph graph;
			RenderGraph::GraphicsPassInfo graphics;
			graphics.SetNeverCull();
			graph.AddPass("graphics", graphics);
			const auto snapshot = graph.Build();
			CHECK_TRUE(graph.Build() == snapshot && graph.GetBuildResult() == snapshot,
				"Repeated Build calls must share one snapshot until the source graph changes!");

			RenderGraph::ComputePassInfo compute;
			compute.SetNeverCull();
			graph.AddPass("compute", compute);
			ExpectThrows([&] { (void)graph.GetBuildResult(); }, "must be built");
			CHECK_TRUE(snapshot->GetPassCount() == 1, "Editing the graph must preserve earlier snapshots!");

			const auto rebuilt = graph.Build();
			CHECK_TRUE(rebuilt->GetPassCount() == 2 &&
				rebuilt->GetPass(rebuilt->GetPassIndex("compute")).name == "compute",
				"Rebuilding must capture the edited graph!");

			graph.AddExtraPassDependency("graphics", "compute");
			graph.AddExtraPassDependency("compute", "graphics");
			ExpectThrows([&] { (void)graph.Build(); }, "dependency cycle");
			ExpectThrows([&] { (void)graph.GetBuildResult(); }, "must be built");
			CHECK_TRUE(rebuilt->GetPassCount() == 2, "A failed rebuild must preserve the prior snapshot!");
			return snapshot;
		}();

		CHECK_TRUE(original->GetPassCount() == 1 &&
			original->GetPass(original->GetPassIndex("graphics")).name == "graphics" &&
			original->GetGraphSubmitBoundary().lastComputeSubmit == RenderGraph::INVALID_INDEX,
			"The original schedule must survive rebuilding and destroying its source graph!");
	}

	void CheckRenderGraphBufferBarriers(VkPipelineStageFlags2 stages, VkPipelineStageFlags expectedStages)
	{
		RenderGraph graph;
		RenderGraph::BufferInfo buffer;
		buffer.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
		graph.AddBuffer("data", buffer);
		RenderGraph::GraphicsPassInfo pass;
		pass.AddDescriptorStorageBuffer("data", stages);
		graph.AddPass("write", pass);

		const auto plan = graph.Build();
		const auto writer = plan->GetPassIndex("write");
		const auto data = plan->GetBufferIndex("data");
		const auto state = plan->GetBufferAccessState(writer, data);
		CHECK_TRUE(state.stage == stages && state.reads && state.writes &&
			state.access == (VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
			"Storage buffer usage must retain its exact shader stages and access!");

		const auto& group = plan->GetSubmitBatch(0).graphicsGroups.at(0);
		CHECK_TRUE(group.prologueBarriers.size() == 1 && group.epilogueBarriers.size() == 1);
		const auto& before = group.prologueBarriers.front();
		const auto& after = group.epilogueBarriers.front();
		CHECK_TRUE(before.external && before.buffer == data && before.after == writer &&
			before.before == RenderGraph::INVALID_INDEX);
		CHECK_TRUE(after.external && after.buffer == data && after.before == writer &&
			after.after == RenderGraph::INVALID_INDEX);

		const auto emptyEnter = plan->GetBarrierMasks(before);
		const auto emptyLeave = plan->GetBarrierMasks(after);
		CHECK_TRUE(emptyEnter.srcStageMask == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT && emptyEnter.srcAccessMask == 0);
		CHECK_TRUE(emptyLeave.dstStageMask == VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT && emptyLeave.dstAccessMask == 0);
		ExpectThrows([&] { plan->GetBarrierMasks(before, 0, VK_ACCESS_2_TRANSFER_WRITE_BIT); },
			"External access requires a pipeline stage");
		ExpectThrows([&]
		{
			plan->GetBarrierMasks(after, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | (VkAccessFlags2{1} << 63));
		}, "Unsupported render graph access");

		const auto enter = plan->GetBarrierMasks(before, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
		const auto leave = plan->GetBarrierMasks(after, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
		constexpr VkAccessFlags storage = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
		CHECK_TRUE(enter.srcStageMask == VK_PIPELINE_STAGE_TRANSFER_BIT && enter.srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT &&
			enter.dstStageMask == expectedStages && enter.dstAccessMask == storage,
			"Entering barrier lost shader or transfer synchronization!");
		CHECK_TRUE(leave.srcStageMask == expectedStages && leave.srcAccessMask == storage &&
			leave.dstStageMask == VK_PIPELINE_STAGE_TRANSFER_BIT && leave.dstAccessMask == VK_ACCESS_TRANSFER_READ_BIT,
			"Leaving barrier lost shader or transfer synchronization!");

#if defined(VK_KHR_acceleration_structure)
		const auto build = plan->GetBarrierMasks(before, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
		const auto read = plan->GetBarrierMasks(after, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
		CHECK_TRUE(build.srcStageMask == VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR &&
			build.srcAccessMask == VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR && build.dstStageMask == expectedStages,
			"Acceleration structure build writes must reach the graph!");
		CHECK_TRUE(read.dstStageMask == VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR &&
			read.dstAccessMask == VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR && read.srcStageMask == expectedStages,
			"Acceleration structure build reads must see graph writes!");
#endif
	}

	void TestRenderGraphBarrierMasks()
	{
		CheckRenderGraphBufferBarriers(VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT);
#if defined(VK_EXT_mesh_shader)
		CheckRenderGraphBufferBarriers(VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT, VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT);
		CheckRenderGraphBufferBarriers(VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT, VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT);
		CheckRenderGraphBufferBarriers(
			VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
			VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
#endif
#if defined(VK_KHR_ray_tracing_pipeline)
		CheckRenderGraphBufferBarriers(VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR, VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR);
#endif
		ExpectThrows([]
		{
			CheckRenderGraphBufferBarriers(VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | (VkPipelineStageFlags2{1} << 63),
				VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
		}, "Unsupported render graph pipeline stage");
	}

	void TestRenderGraphImageBarrierMasks()
	{
		RenderGraph graph;
		RenderGraph::ImageInfo image;
		image.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
		graph.AddImage("color", image);
		RenderGraph::GraphicsPassInfo writer;
		writer.AddStorageImage("color", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
		graph.AddPass("produce", writer);
		RenderGraph::GraphicsPassInfo reader;
		reader.SetNeverCull();
#if defined(VK_EXT_mesh_shader)
		reader.AddSampledImage("color", VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT);
		constexpr auto readStage = VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT;
#else
		reader.AddSampledImage("color", VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT);
		constexpr auto readStage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
#endif
		graph.AddPass("consume", reader);

		const auto plan = graph.Build();
		const auto& groups = plan->GetSubmitBatch(0).graphicsGroups;
		const auto initial = plan->GetBarrierMasks(groups.at(0).prologueBarriers.at(0));
		CHECK_TRUE(initial.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && initial.newLayout == VK_IMAGE_LAYOUT_GENERAL &&
			initial.srcStageMask == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT && initial.srcAccessMask == 0);
		const auto& edge = groups.at(1).prologueBarriers.at(0);
		CHECK_TRUE(edge.before == plan->GetPassIndex("produce") && edge.after == plan->GetPassIndex("consume"));
		const auto read = plan->GetBarrierMasks(edge);
		CHECK_TRUE(read.srcStageMask == VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT && read.dstStageMask == readStage &&
			read.srcAccessMask == (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT) &&
			read.dstAccessMask == VK_ACCESS_SHADER_READ_BIT && read.oldLayout == VK_IMAGE_LAYOUT_GENERAL &&
			read.newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			"Storage-to-sampled barrier must preserve the precise shader scopes and layout transition!");
	}

	void TestRenderGraphMultiReaderLayouts()
	{
		RenderGraph graph;
		RenderGraph::ImageInfo image;
		image.CustomizeMipLevels(2);
		image.CustomizeArrayLayers(2);
		image.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
		graph.AddImage("color", image);

		const RenderGraph::ImageSubresourceRange cell(1, 1);
		constexpr auto writeStage = VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT;
		constexpr VkPipelineStageFlags readStages =
			VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
		RenderGraph::GraphicsPassInfo writer;
		writer.SetNeverCull();
		writer.AddStorageImage("color", VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT, cell);
		graph.AddPass("write", writer);

		RenderGraph::GraphicsPassInfo vertexReader;
		vertexReader.SetNeverCull();
		vertexReader.AddSampledImage("color", VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, cell);
		graph.AddPass("read_vertex", vertexReader);
		RenderGraph::GraphicsPassInfo fragmentReader;
		fragmentReader.SetNeverCull();
		fragmentReader.AddSampledImage("color", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, cell);
		graph.AddPass("read_fragment", fragmentReader);
		graph.AddExtraPassDependency("read_vertex", "read_fragment");
		graph.AddPass("overwrite", writer);

		const auto plan = graph.Build();
		const auto color = plan->GetImageIndex("color");
		const std::vector expectedPasses{
			plan->GetPassIndex("write"), plan->GetPassIndex("read_vertex"),
			plan->GetPassIndex("read_fragment"), plan->GetPassIndex("overwrite")
		};
		const std::vector<VkImageLayout> expectedLayouts{
			VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL
		};
		VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
		size_t passCount = 0;
		for (uint32_t i = 0; i < plan->GetSubmitBatchCount(); ++i)
		{
			for (const auto& group : plan->GetSubmitBatch(i).graphicsGroups)
			{
				CHECK_TRUE(group.passes.size() == 1 && group.passes.front() == expectedPasses.at(passCount),
					"Both readers must run between the initial write and overwrite!");
				for (const auto& barrier : group.prologueBarriers)
				{
					CHECK_TRUE(barrier.image != color || barrier.subresourceRange == cell,
						"Other mips and layers must stay untouched!");
				}
				const auto scopes = RenderGraphTestProbe::ReplayImagePrologueBarriers(*plan, group, color, cell, layout);
				CHECK_TRUE(layout == expectedLayouts.at(passCount), "Each pass must see the layout its image usage requires!");
				if (passCount == 1)
				{
					const auto transition = std::find_if(scopes.begin(), scopes.end(), [](const auto& masks) -> bool
					{
						return masks.oldLayout != masks.newLayout;
					});
					CHECK_TRUE(transition != scopes.end() &&
						(transition->srcStageMask & writeStage) != 0 &&
						(transition->srcAccessMask & VK_ACCESS_SHADER_WRITE_BIT) != 0 &&
						(transition->dstStageMask & readStages) == readStages &&
						(transition->dstAccessMask & VK_ACCESS_SHADER_READ_BIT) != 0,
						"The sampled layout transition and preceding write must be visible to both reader stages!");
				}
				if (passCount == 3)
				{
					VkPipelineStageFlags sourceStages = 0;
					for (const auto& masks : scopes)
						sourceStages |= masks.srcStageMask;
					CHECK_TRUE((sourceStages & readStages) == readStages, "The overwrite must wait for both reader stages!");
				}
				++passCount;
			}
		}
		CHECK_TRUE(passCount == expectedPasses.size(), "All four image passes must be scheduled!");
	}

	void TestRenderGraphRemainingImageSubresources()
	{
		struct ExpectedCell
		{
			RenderGraph::ImageSubresourceRange range;
			uint32_t writer;
			bool hasInitialBarrier = false;
			bool hasReadBarrier = false;
		};

		RenderGraph::ImageSubresourceRange expectedReadRange(1, 2);
		expectedReadRange.levelCount = 3;
		expectedReadRange.layerCount = 2;
		const std::array<std::pair<uint32_t, uint32_t>, 5> countModes{{
			{3, 2},
			{0, 0},
			{VK_REMAINING_MIP_LEVELS, VK_REMAINING_ARRAY_LAYERS},
			{0, VK_REMAINING_ARRAY_LAYERS},
			{VK_REMAINING_MIP_LEVELS, 0},
		}};
		for (const auto& [levelCount, layerCount] : countModes)
		{
			RenderGraph graph;
			RenderGraph::ImageInfo image;
			image.CustomizeMipLevels(4);
			image.CustomizeArrayLayers(4);
			graph.AddImage("color", image);

			auto readRange = expectedReadRange;
			readRange.levelCount = levelCount;
			readRange.layerCount = layerCount;
			RenderGraph::GraphicsPassInfo readPass;
			readPass.SetNeverCull();
			readPass.AddSampledImage("color", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, readRange);
			graph.AddPass("read", readPass);

			auto addWriter = [&](const std::string& name, const RenderGraph::ImageSubresourceRange& range)
			{
				RenderGraph::GraphicsPassInfo writePass;
				writePass.AddStorageImage("color", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, range);
				graph.AddPass(name, writePass);
			};
			RenderGraph::ImageSubresourceRange firstWriterRange(1, 2);
			firstWriterRange.levelCount = 2;
			addWriter("write_first_mips", firstWriterRange);
			addWriter("write_last_mip", {3, 2});
			RenderGraph::ImageSubresourceRange secondLayerRange(1, 3);
			secondLayerRange.levelCount = levelCount;
			addWriter("write_second_layer", secondLayerRange);
			addWriter("write_unused_mip", {0, 2});
			addWriter("write_unused_layer", {1, 1});

			const auto plan = graph.Build();
			const auto color = plan->GetImageIndex("color");
			const auto reader = plan->GetPassIndex("read");
			const auto firstMipWriter = plan->GetPassIndex("write_first_mips");
			const auto lastMipWriter = plan->GetPassIndex("write_last_mip");
			const auto secondLayerWriter = plan->GetPassIndex("write_second_layer");
			CHECK_TRUE(plan->GetPass(reader).imageUsages.at(0).subresourceRange == expectedReadRange,
				"Image access must keep the bases and use concrete counts for the remaining mip levels and layers!");
			const auto state = plan->GetImageAccessState(reader, color, readRange);
			CHECK_TRUE(state.reads && !state.writes && state.access == VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
				"State queries must accept the same count modes as pass declarations!");
			auto invalidQuery = readRange;
			invalidQuery.levelCount = expectedReadRange.levelCount + 1;
			ExpectThrows([&] { plan->GetImageAccessState(reader, color, invalidQuery); },
				"subresource mip range is out of bounds");

			std::array cells{
				ExpectedCell{{1, 2}, firstMipWriter},
				ExpectedCell{{2, 2}, firstMipWriter},
				ExpectedCell{{3, 2}, lastMipWriter},
				ExpectedCell{{1, 3}, secondLayerWriter},
				ExpectedCell{{2, 3}, secondLayerWriter},
				ExpectedCell{{3, 3}, secondLayerWriter},
			};
			std::vector<uint32_t> scheduledPasses;
			for (uint32_t i = 0; i < plan->GetSubmitBatchCount(); ++i)
			{
				plan->GetSubmitBatch(i).ForEachGroup([&](const auto& group)
				{
					scheduledPasses.insert(scheduledPasses.end(), group.passes.begin(), group.passes.end());
					for (const auto& barrier : group.prologueBarriers)
					{
						const auto cell = std::find_if(cells.begin(), cells.end(), [&](const auto& expected)
						{
							return expected.range == barrier.subresourceRange;
						});
						CHECK_TRUE(barrier.image == color && cell != cells.end(),
							"Each barrier must target exactly one selected mip/layer cell!");
						if (barrier.before == RenderGraph::INVALID_INDEX)
						{
							CHECK_TRUE(barrier.after == cell->writer && !cell->hasInitialBarrier,
								"Each cell must have one initial barrier for its writer!");
							cell->hasInitialBarrier = true;
						}
						else
						{
							CHECK_TRUE(barrier.before == cell->writer && barrier.after == reader && !cell->hasReadBarrier,
								"Each cell must have one read barrier from its own writer!");
							const auto masks = plan->GetBarrierMasks(barrier);
							CHECK_TRUE(masks.oldLayout == VK_IMAGE_LAYOUT_GENERAL &&
								masks.newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
								"The sampled barrier must transition its cell from GENERAL to SHADER_READ_ONLY_OPTIMAL!");
							cell->hasReadBarrier = true;
						}
					}
				});
			}
			CHECK_TRUE(scheduledPasses.size() == 4 && scheduledPasses.back() == reader,
				"Only the selected writers and reader must be scheduled, with the reader after its writers!");
			const std::vector<uint32_t> expectedDependency{reader};
			for (const auto writer : {firstMipWriter, lastMipWriter, secondLayerWriter})
			{
				CHECK_TRUE(plan->GetPass(writer).adjacency == expectedDependency &&
					std::count(scheduledPasses.begin(), scheduledPasses.end(), writer) == 1,
					"Each writer of selected mip/layer cells must run once before the sampled reader!");
			}
			for (const auto& cell : cells)
			{
				CHECK_TRUE(cell.hasInitialBarrier && cell.hasReadBarrier,
					"Every selected mip/layer cell must have both writer and reader barriers!");
			}
		}
	}

	void TestRenderGraphImageSubresourceIntervals()
	{
		constexpr uint32_t max = std::numeric_limits<uint32_t>::max();
		RenderGraph::ImageSubresourceRange range(max - 2, max - 2);
		range.levelCount = 3;
		range.layerCount = 3;
		const RenderGraph::ImageSubresourceRange lastCell(max, max);
		CHECK_TRUE(range.Overlap(lastCell) && lastCell.Overlap(range) && range.Intersect(lastCell) == lastCell,
			"Concrete interval endpoints must support the highest mip and layer without wrapping!");
		CHECK_TRUE(!range.Overlap({max - 3, max - 2}) && !range.Overlap({max - 2, max - 3}),
			"Intervals that only touch in either axis must be disjoint!");

		RenderGraph::ImageSubresourceRange emptyMip(max - 1, max - 1);
		emptyMip.levelCount = 0;
		RenderGraph::ImageSubresourceRange emptyLayer(max - 1, max - 1);
		emptyLayer.layerCount = 0;
		CHECK_TRUE(!range.Overlap(emptyMip) && !range.Overlap(emptyLayer),
			"An empty interval in either axis must be disjoint even when its base is inside another range!");
		ExpectThrows([&] { range.Intersect(emptyMip); }, "Cannot intersect non-overlapping image subresource ranges");
	}

	void TestRenderGraphInvalidImageSubresources()
	{
		constexpr uint32_t dimension = 4;
		constexpr uint32_t max = std::numeric_limits<uint32_t>::max();
		const std::array<std::pair<uint32_t, uint32_t>, 7> invalidIntervals{{
			{dimension, 1},
			{dimension, 0},
			{dimension, VK_REMAINING_MIP_LEVELS},
			{max, 0},
			{max, VK_REMAINING_ARRAY_LAYERS},
			{dimension - 1, 2},
			{2, max - 1},
		}};

		auto expectInvalidRange = [&](const RenderGraph::ImageSubresourceRange& range, const char* message)
		{
			RenderGraph graph;
			RenderGraph::ImageInfo image;
			image.CustomizeMipLevels(dimension);
			image.CustomizeArrayLayers(dimension);
			graph.AddImage("color", image);

			RenderGraph::GraphicsPassInfo writer;
			writer.SetNeverCull();
			writer.AddStorageImage("color", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, range);
			graph.AddPass("write", writer);

			ExpectThrows([&] { graph.Build(); }, message);
		};
		for (const auto& [base, count] : invalidIntervals)
		{
			RenderGraph::ImageSubresourceRange mipRange(base, 0);
			mipRange.levelCount = count;
			expectInvalidRange(mipRange, "subresource mip range is out of bounds");

			RenderGraph::ImageSubresourceRange layerRange(0, base);
			layerRange.layerCount = count;
			expectInvalidRange(layerRange, "subresource array layer range is out of bounds");
		}

		RenderGraph graph;
		RenderGraph::ImageInfo image;
		image.CustomizeMipLevels(65536);
		image.CustomizeArrayLayers(65536);
		graph.AddImage("too_many_subresources", image);
		ExpectThrows([&] { graph.Build(); }, "image subresource count is too large");
	}

	void TestRenderGraphExternalImageLayouts()
	{
		RenderGraph graph;
		RenderGraph::ImageInfo image;
		image.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
		graph.AddImage("color", image);
		RenderGraph::GraphicsPassInfo pass;
		pass.AddStorageImage("color", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
		graph.AddPass("write", pass);

		const auto plan = graph.Build();
		const auto& group = plan->GetSubmitBatch(0).graphicsGroups.at(0);
		const auto& edge = group.epilogueBarriers.at(0);
		const auto enter = plan->GetBarrierMasks(group.prologueBarriers.at(0));
		CHECK_TRUE(enter.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED && enter.newLayout == VK_IMAGE_LAYOUT_GENERAL);
		ExpectThrows([&] { plan->GetBarrierMasks(edge); }, "Invalid external image leaving layout");
		ExpectThrows([&] { plan->GetBarrierMasks(edge, 0, 0, VK_IMAGE_LAYOUT_PREINITIALIZED); },
			"Invalid external image leaving layout");
#if defined(VK_EXT_zero_initialize_device_memory)
		ExpectThrows([&] { plan->GetBarrierMasks(edge, 0, 0, VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT); },
			"Invalid external image leaving layout");
#endif
		const auto leave = plan->GetBarrierMasks(edge, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
			VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		CHECK_TRUE(leave.oldLayout == VK_IMAGE_LAYOUT_GENERAL && leave.newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
			leave.dstStageMask == VK_PIPELINE_STAGE_TRANSFER_BIT && leave.dstAccessMask == VK_ACCESS_TRANSFER_READ_BIT);
	}

	void TestRenderGraphExternalImageReaderScopes()
	{
		RenderGraph graph;
		RenderGraph::ImageInfo image;
		image.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
		image.AddUsage(VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
		graph.AddImage("input", image);

		RenderGraph::GraphicsPassInfo vertex;
		vertex.AddSampledImage("input", VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT);
		vertex.AddSampledImage("input", VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT);
		graph.AddPass("read_vertex", vertex);
		RenderGraph::GraphicsPassInfo fragment;
		fragment.AddSampledImage("input", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
		graph.AddPass("read_fragment", fragment);

		const auto plan = graph.Build();
		const auto& groups = plan->GetSubmitBatch(0).graphicsGroups;
		CHECK_TRUE(groups.size() == 2, "Both external image readers must be scheduled!");
		CHECK_TRUE(groups.front().prologueBarriers.size() == 1 && groups.back().epilogueBarriers.size() == 1,
			"Duplicate reads of one subresource must still have a single entering and leaving transition!");
		constexpr VkPipelineStageFlags readStages =
			VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
		const auto enter = plan->GetBarrierMasks(groups.front().prologueBarriers.front(),
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
		CHECK_TRUE(enter.oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
			enter.newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
			enter.srcStageMask == VK_PIPELINE_STAGE_TRANSFER_BIT && enter.srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT &&
			(enter.dstStageMask & readStages) == readStages && (enter.dstAccessMask & VK_ACCESS_SHADER_READ_BIT) != 0,
			"The external transfer write must be visible to both reader stages after one transition!");

		const auto leave = plan->GetBarrierMasks(groups.back().epilogueBarriers.front(),
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		CHECK_TRUE(leave.oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
			leave.newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL &&
			(leave.srcStageMask & readStages) == readStages && leave.dstStageMask == VK_PIPELINE_STAGE_TRANSFER_BIT &&
			leave.dstAccessMask == VK_ACCESS_TRANSFER_READ_BIT,
			"The leaving transition must wait for both readers of the physical subresource!");
	}

	void TestExternalStorageBufferReaderScopes()
	{
		using AccessMode = RenderGraph::AccessMode;
		constexpr VkPipelineStageFlags readers = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
		for (const bool addWriter : {false, true})
		{
			RenderGraph graph;
			RenderGraph::BufferInfo buffer;
			buffer.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
			graph.AddBuffer("buffer", buffer);
			if (addWriter)
			{
				RenderGraph::GraphicsPassInfo writer;
				writer.AddDescriptorStorageBuffer("buffer", VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT, AccessMode::Write);
				graph.AddPass("write", writer);
			}
			RenderGraph::GraphicsPassInfo vertex;
			vertex.AddDescriptorStorageBuffer("buffer", VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, AccessMode::Read);
			graph.AddPass("read_vertex", vertex);
			RenderGraph::GraphicsPassInfo fragment;
			fragment.AddDescriptorStorageBuffer("buffer", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, AccessMode::Read);
			graph.AddPass("read_fragment", fragment);

			const auto plan = graph.Build();
			const auto& groups = plan->GetSubmitBatch(0).graphicsGroups;
			if (!addWriter)
			{
				const auto enter = plan->GetBarrierMasks(groups.front().prologueBarriers.at(0),
					VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
				CHECK_TRUE(enter.srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT &&
					enter.dstStageMask == readers && enter.dstAccessMask == VK_ACCESS_SHADER_READ_BIT,
					"The entering storage buffer barrier must make an external write visible to both reader stages!");
			}
			const auto leave = plan->GetBarrierMasks(groups.back().epilogueBarriers.at(0),
				VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
			CHECK_TRUE((leave.srcStageMask & readers) == readers,
				"The leaving storage buffer barrier must include both reader stages!");
			if (addWriter)
			{
				CHECK_TRUE((leave.srcStageMask & VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT) != 0 &&
					(leave.srcAccessMask & VK_ACCESS_SHADER_WRITE_BIT) != 0 && leave.dstAccessMask == VK_ACCESS_TRANSFER_READ_BIT,
					"The leaving barrier after storage reads must still make the storage write visible to external users!");
			}
		}
	}

	void TestExternalStorageBufferWriteAfterRead()
	{
		using AccessMode = RenderGraph::AccessMode;
		RenderGraph graph;
		RenderGraph::BufferInfo buffer;
		buffer.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
		graph.AddBuffer("buffer", buffer);
		RenderGraph::GraphicsPassInfo reader;
		reader.AddDescriptorStorageBuffer("buffer", VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, AccessMode::Read);
		graph.AddPass("read", reader);
		RenderGraph::GraphicsPassInfo writer;
		writer.AddDescriptorStorageBuffer("buffer", VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT, AccessMode::Write);
		graph.AddPass("overwrite", writer);

		const auto plan = graph.Build();
		const auto& groups = plan->GetSubmitBatch(0).graphicsGroups;
		const auto enter = plan->GetBarrierMasks(groups.at(0).prologueBarriers.at(0),
			VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
		CHECK_TRUE(enter.srcStageMask == VK_PIPELINE_STAGE_TRANSFER_BIT && enter.srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT &&
			enter.dstStageMask == (VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT) &&
			enter.dstAccessMask == (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT),
			"The entering barrier must synchronize an external storage buffer write with both the reader and the overwrite!");
		const auto war = plan->GetBarrierMasks(groups.at(1).prologueBarriers.at(0));
		CHECK_TRUE(war.srcStageMask == VK_PIPELINE_STAGE_VERTEX_SHADER_BIT && war.dstStageMask == VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT &&
			war.srcAccessMask == 0 && war.dstAccessMask == 0, "The in-graph overwrite only needs an execution dependency on the reader!");
	}

	void TestRenderGraphWriteAfterRead()
	{
		RenderGraph graph;
		RenderGraph::BufferInfo buffer;
		buffer.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
		graph.AddBuffer("data", buffer);
		RenderGraph::GraphicsPassInfo reader;
		reader.AddDescriptorUniformBuffer("data", VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT);
		graph.AddPass("read", reader);
		RenderGraph::GraphicsPassInfo writer;
		writer.AddDescriptorStorageBuffer("data", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
		graph.AddPass("overwrite", writer);

		const auto plan = graph.Build();
		const auto& groups = plan->GetSubmitBatch(0).graphicsGroups;
		const auto enter = plan->GetBarrierMasks(groups.at(0).prologueBarriers.at(0));
		CHECK_TRUE(enter.dstAccessMask == VK_ACCESS_UNIFORM_READ_BIT);
		const auto& edge = groups.at(1).prologueBarriers.at(0);
		CHECK_TRUE(edge.before == plan->GetPassIndex("read") && edge.after == plan->GetPassIndex("overwrite"));
		const auto war = plan->GetBarrierMasks(edge);
		CHECK_TRUE(war.srcStageMask == VK_PIPELINE_STAGE_VERTEX_SHADER_BIT && war.dstStageMask == VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT &&
			war.srcAccessMask == 0 && war.dstAccessMask == 0, "Write after read only needs an execution dependency!");
	}

	void TestExecuteInfoOwnsTransientPassBindings()
	{
		RenderGraph graph;
		RenderGraph::GraphicsPassInfo graphPass;
		graphPass.SetNeverCull();
		graph.AddPass("draw", graphPass);
		graph.Build();

		RenderGraphInstance::PassInfo passInfo;
		passInfo.SetProcess([](RenderGraphInstance::ExecutionContext&) {});

		RenderGraphInstance::ExecuteInfo executeInfo;
		executeInfo.SetUpPass("draw", passInfo);
		ExpectThrows(
			[&executeInfo, &passInfo]()
			{
				executeInfo.SetUpPass("draw", passInfo);
			},
			"already set up");

		RenderGraphInstance instance(graph.GetBuildResult());
		ExpectThrows([&] { instance.Execute(executeInfo); }, "Render graph execution requires a device context");
		RenderGraphTestProbe::ApplyPasses(instance, executeInfo);

		const RenderGraphInstance::ExecuteInfo emptyExecuteInfo;
		ExpectThrows(
			[&instance, &emptyExecuteInfo]()
			{
				RenderGraphTestProbe::ApplyPasses(instance, emptyExecuteInfo);
			},
			"Active render graph pass is not set up for this execution");
	}

	void TestInternalSampledImageRequiresWriter()
	{
		RenderGraph graph;

		RenderGraph::ImageInfo image;
		image.AddUsage(VK_IMAGE_USAGE_SAMPLED_BIT);
		graph.AddImage("image", image);

		RenderGraph::GraphicsPassInfo readPass;
		readPass.AddSampledImage("image", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
		graph.AddPass("read", readPass);

		ExpectThrows(
			[&graph]()
			{
				graph.Build();
			},
			"Internal render graph image cannot be read before it is written");
	}

	void TestCommandBufferRenderingScopeStateTransitions()
	{
		CommandBuffer commandBuffer;
		ExpectThrows(
			[&commandBuffer]()
			{
				commandBuffer.NextSubpass();
			},
			"NextSubpass requires an active render pass");
		ExpectThrows(
			[&commandBuffer]()
			{
				commandBuffer.EndRenderPass();
			},
			"EndRenderPass requires an active render pass");

		BeginRenderPassCommand::Parameters parameters;
		parameters.renderPass = (VkRenderPass)1;
		parameters.framebuffer = (VkFramebuffer)1;
		BeginRenderPassCommand directBegin;
		const Command* directCommand = &directBegin;
		ExpectThrows(
			[&commandBuffer, &directCommand]()
			{
				RenderGraphTestProbe::AppendBorrowedCommands(commandBuffer, &directCommand, 1);
			},
			"must be appended through CommandBuffer members");

		RenderGraphTestProbe::BeginRenderPass(commandBuffer, parameters, 2);

		ExpectThrows(
			[&commandBuffer, &parameters]()
			{
				RenderGraphTestProbe::BeginRenderPass(commandBuffer, parameters);
			},
			"A rendering scope is already active");

		commandBuffer.NextSubpass();
		ExpectThrows(
			[&commandBuffer]()
			{
				commandBuffer.NextSubpass();
			},
			"No next subpass exists");
		commandBuffer.EndRenderPass();

		// Ending a scope resets the state machine and permits a new scope.
		RenderGraphTestProbe::BeginRenderPass(commandBuffer, parameters);
		commandBuffer.EndRenderPass();
	}

	void TestInternalAttachmentLoadRequiresWriter()
	{
		RenderGraph graph;

		RenderGraph::ImageInfo image;
		image.AddUsage(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
		graph.AddImage("color", image);

		RenderGraph::SubpassInfo subpass;
		RenderGraph::AttachmentInfo attachment;
		attachment.SetLoadStoreOperations(VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
		subpass.AddColorAttachment(0, "color", attachment);
		graph.AddPass("load", subpass);

		ExpectThrows(
			[&graph]()
			{
				graph.Build();
			},
			"Internal render graph attachment cannot use LOAD before it is written");
	}

	void TestInternalStorageImageCanBeFirstWriter()
	{
		RenderGraph graph;

		RenderGraph::ImageInfo image;
		image.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT);
		graph.AddImage("image", image);

		RenderGraph::ComputePassInfo writePass;
		writePass.AddStorageImage("image", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, {});
		writePass.SetNeverCull();
		graph.AddPass("write", writePass);

		const auto plan = graph.Build();
		const auto state = plan->GetImageAccessState(plan->GetPassIndex("write"), plan->GetImageIndex("image"), {0, 0});
		CHECK_TRUE(state.reads && state.writes &&
			state.access == (VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT),
			"The legacy storage image declaration with an empty range must default to read-write!");
	}

	void TestExplicitStorageAccessScopes()
	{
		using AccessMode = RenderGraph::AccessMode;
		RenderGraph graph;
		RenderGraph::ImageInfo image;
		image.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT);
		graph.AddImage("image", image);
		RenderGraph::BufferInfo buffer;
		buffer.SetSize(256);
		buffer.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		graph.AddBuffer("buffer", buffer);

		struct Use
		{
			const char* name;
			AccessMode mode;
			VkPipelineStageFlags2 stage;
			VkAccessFlags2 access;
		};
		constexpr VkAccessFlags2 read = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
		constexpr VkAccessFlags2 write = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
		const Use uses[] = {
			{"read_forward", AccessMode::Read, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, read},
			{"initialize", AccessMode::Write, VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT, write},
			{"read_second", AccessMode::Read, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, read},
			{"modify", AccessMode::ReadWrite, VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, read | write},
		};
		for (const auto& use : uses)
		{
			RenderGraph::GraphicsPassInfo pass;
			pass.AddStorageImage("image", use.stage, {}, use.mode);
			pass.AddDescriptorStorageBuffer("buffer", use.stage, use.mode);
			pass.SetNeverCull();
			graph.AddPass(use.name, pass);
		}

		const auto plan = graph.Build();
		const auto imageIndex = plan->GetImageIndex("image");
		const auto bufferIndex = plan->GetBufferIndex("buffer");
		for (const auto& use : uses)
		{
			const auto pass = plan->GetPassIndex(use.name);
			const auto imageState = plan->GetImageAccessState(pass, imageIndex, {0, 0});
			const auto bufferState = plan->GetBufferAccessState(pass, bufferIndex);
			CHECK_TRUE(imageState.layout == VK_IMAGE_LAYOUT_GENERAL, "Every storage image mode must use GENERAL!");
			for (const auto& state : {imageState, bufferState})
			{
				CHECK_TRUE(state.stage == use.stage && state.access == use.access &&
					state.reads == ((use.access & read) != 0) && state.writes == ((use.access & write) != 0),
					"Storage access must match the declared mode and stage!");
			}
		}

		const auto names = RenderGraphTestProbe::GetScheduledPassNames(graph);
		CHECK_TRUE(names.size() == 4 && names.front() == "initialize" && names.back() == "modify",
			"Both readers must execute between the initializing and subsequent writes!");
		const auto writer = plan->GetPassIndex("initialize");
		const auto forwardRead = plan->GetPassIndex("read_forward");
		const auto secondRead = plan->GetPassIndex("read_second");
		VkPipelineStageFlags imageReadStages = 0;
		VkPipelineStageFlags bufferReadStages = 0;
		for (const auto& group : plan->GetSubmitBatch(0).graphicsGroups)
		{
			for (const auto& barrier : group.prologueBarriers)
			{
				const bool toReader = barrier.after == forwardRead || barrier.after == secondRead;
				CHECK_TRUE(!toReader || (barrier.before != forwardRead && barrier.before != secondRead),
					"Read-only accesses in the same queue and layout need no barrier between them!");
				if (barrier.before != writer || !toReader)
					continue;
				const auto masks = plan->GetBarrierMasks(barrier);
				CHECK_TRUE(masks.srcAccessMask == VK_ACCESS_SHADER_WRITE_BIT && masks.dstAccessMask == VK_ACCESS_SHADER_READ_BIT,
					"Storage writes must be made visible to storage readers with precise access masks!");
				if (barrier.image == imageIndex)
					imageReadStages |= masks.dstStageMask;
				if (barrier.buffer == bufferIndex)
					bufferReadStages |= masks.dstStageMask;
			}
		}
		constexpr VkPipelineStageFlags readers = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
		CHECK_TRUE(imageReadStages == readers && bufferReadStages == readers,
			"The initialization barriers must cover both storage reader stages!");
	}

	void TestInternalStorageReadsRequireInitializedResources()
	{
		constexpr auto stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		using AccessMode = RenderGraph::AccessMode;
		{
			RenderGraph graph;
			RenderGraph::BufferInfo buffer;
			buffer.SetSize(256);
			buffer.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
			graph.AddBuffer("buffer", buffer);
			RenderGraph::ComputePassInfo pass;
			pass.AddDescriptorStorageBuffer("buffer", stage, AccessMode::Read);
			pass.SetNeverCull();
			graph.AddPass("read", pass);
			ExpectThrows([&] { graph.Build(); }, "Internal render graph buffer cannot be read before it is written");
		}
		{
			RenderGraph graph;
			RenderGraph::ImageInfo image;
			image.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT);
			image.CustomizeMipLevels(2);
			graph.AddImage("image", image);
			RenderGraph::ComputePassInfo writer;
			writer.AddStorageImage("image", stage, {0, 0}, AccessMode::Write);
			graph.AddPass("initialize_first_mip", writer);
			RenderGraph::ComputePassInfo reader;
			reader.AddStorageImage("image", stage, {}, AccessMode::Read);
			reader.SetNeverCull();
			graph.AddPass("read_whole_image", reader);
			ExpectThrows([&] { graph.Build(); }, "Internal render graph image cannot be read before it is written");
		}
	}

	void TestImageSubresourceBarrierUsesMipRange()
	{
		RenderGraph graph;

		RenderGraph::ImageInfo image;
		image.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
		image.CustomizeMipLevels(2);
		graph.AddImage("image", image);

		RenderGraph::ComputePassInfo writePass;
		RenderGraph::ImageSubresourceRange mip0(0, 0);
		writePass.AddStorageImage("image", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, mip0);
		graph.AddPass("write", writePass);

		RenderGraph::ComputePassInfo readPass;
		readPass.AddSampledImage("image", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, mip0);
		readPass.SetNeverCull();
		graph.AddPass("read", readPass);

		graph.Build();

		const std::optional<RenderGraph::ImageSubresourceRange> range =
			RenderGraphTestProbe::FindFirstImagePrologueBarrierRange(graph, "image");
		CHECK_TRUE(range.has_value(), "Expected an image prologue barrier!");
		CHECK_TRUE(range->baseMipLevel == 0, "Barrier should target mip 0!");
		CHECK_TRUE(range->levelCount == 1, "Barrier should target one mip!");
		CHECK_TRUE(range->baseArrayLayer == 0, "Barrier should target layer 0!");
		CHECK_TRUE(range->layerCount == 1, "Barrier should target one layer!");
	}

	void TestInternalImageReadFromUntouchedMipStillFails()
	{
		RenderGraph graph;

		RenderGraph::ImageInfo image;
		image.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
		image.CustomizeMipLevels(2);
		graph.AddImage("image", image);

		RenderGraph::ComputePassInfo writePass;
		RenderGraph::ImageSubresourceRange mip0(0, 0);
		writePass.AddStorageImage("image", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, mip0);
		graph.AddPass("write", writePass);

		RenderGraph::ComputePassInfo readPass;
		RenderGraph::ImageSubresourceRange mip1(1, 0);
		readPass.AddSampledImage("image", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, mip1);
		graph.AddPass("read", readPass);

		ExpectThrows(
			[&graph]()
			{
				graph.Build();
			},
			"Internal render graph image cannot be read before it is written");
	}

	void TestExternalImageRejectsAccessFromAnotherQueue()
	{
		RenderGraph graph;

		RenderGraph::ImageInfo image;
		image.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
		image.CustomizeMipLevels(2);
		image.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
		graph.AddImage("image", image);

		RenderGraph::GraphicsPassInfo writePass;
		RenderGraph::ImageSubresourceRange mip0(0, 0);
		writePass.AddStorageImage("image", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, mip0);
		graph.AddPass("graphics_write", writePass);

		RenderGraph::ComputePassInfo readPass;
		RenderGraph::ImageSubresourceRange mip1(1, 0);
		readPass.AddSampledImage("image", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, mip1);
		graph.AddPass("compute_read", readPass);

		ExpectThrows(
			[&graph]()
			{
				graph.Build();
			},
			"External render graph image can only be accessed from its declared queue");
	}

	void TestImageSubresourceCrossQueueSyncForSameMip()
	{
		RenderGraph graph;

		RenderGraph::ImageInfo image;
		image.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT);
		image.CustomizeMipLevels(2);
		graph.AddImage("image", image);

		RenderGraph::GraphicsPassInfo writePass;
		RenderGraph::ImageSubresourceRange mip0(0, 0);
		writePass.AddStorageImage("image", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, mip0, RenderGraph::AccessMode::Write);
		graph.AddPass("graphics_write", writePass);

		RenderGraph::ComputePassInfo readPass;
		readPass.AddStorageImage("image", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, mip0, RenderGraph::AccessMode::Read);
		readPass.SetNeverCull();
		graph.AddPass("compute_read", readPass);

		graph.Build();
		const auto summary = RenderGraphTestProbe::SummarizeCrossQueueBuild(graph);
		CHECK_TRUE(summary.graphicsSignalPlanCount == 1 && summary.computeWaitPlanCount == 1,
			"Cross-queue storage access to the same mip must signal and wait!");
		CHECK_TRUE(summary.graphicsReleaseBarrierCount == 1 && summary.computeAcquireBarrierCount == 1,
			"Cross-queue storage access to the same mip must release and acquire ownership!");
	}

	void TestGraphicsToComputeImageDependencyBuildsCrossQueueSync()
	{
		RenderGraph graph;

		RenderGraph::ImageInfo image;
		image.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
		graph.AddImage("image", image);

		RenderGraph::BufferInfo output;
		output.SetAsExternal(RenderGraph::QueueType::COMPUTE);
		graph.AddBuffer("output", output);

		RenderGraph::GraphicsPassInfo writePass;
		writePass.AddStorageImage("image", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
		graph.AddPass("graphics_write", writePass);

		RenderGraph::ComputePassInfo readPass;
		readPass.AddSampledImage("image", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		readPass.AddDescriptorStorageBuffer("output", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("compute_read", readPass);

		graph.Build();

		const RenderGraphTestProbe::CrossQueueBuildSummary summary =
			RenderGraphTestProbe::SummarizeCrossQueueBuild(graph);
		CHECK_TRUE(summary.submitBatchCount == 2, "Graphics-to-compute dependency should split submit batches!");
		CHECK_TRUE(summary.graphicsReleaseBarrierCount == 1, "Graphics producer should record one queue release barrier!");
		CHECK_TRUE(summary.computeAcquireBarrierCount == 1, "Compute consumer should record one queue acquire barrier!");
		CHECK_TRUE(summary.graphicsSignalPlanCount == 1, "Graphics producer should signal one queue sync plan!");
		CHECK_TRUE(summary.computeWaitPlanCount == 1, "Compute consumer should wait on one queue sync plan!");
	}

	void TestComputeToGraphicsBufferDependencyBuildsCrossQueueSync()
	{
		RenderGraph graph;

		RenderGraph::BufferInfo buffer;
		buffer.SetSize(256);
		buffer.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
		graph.AddBuffer("buffer", buffer);

		RenderGraph::ImageInfo output;
		output.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
		graph.AddImage("output", output);

		RenderGraph::ComputePassInfo writePass;
		writePass.AddDescriptorStorageBuffer("buffer", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("compute_write", writePass);

		RenderGraph::GraphicsPassInfo readPass;
		readPass.AddDescriptorUniformBuffer("buffer", VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT);
		readPass.AddStorageImage("output", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
		graph.AddPass("graphics_read", readPass);

		graph.Build();

		const RenderGraphTestProbe::CrossQueueBuildSummary summary =
			RenderGraphTestProbe::SummarizeCrossQueueBuild(graph);
		CHECK_TRUE(summary.submitBatchCount == 2, "Compute-to-graphics dependency should split submit batches!");
		CHECK_TRUE(summary.computeReleaseBarrierCount == 1, "Compute producer should record one queue release barrier!");
		CHECK_TRUE(summary.graphicsAcquireBarrierCount == 1, "Graphics consumer should record one queue acquire barrier!");
		CHECK_TRUE(summary.computeSignalPlanCount == 1, "Compute producer should signal one queue sync plan!");
		CHECK_TRUE(summary.graphicsWaitPlanCount == 1, "Graphics consumer should wait on one queue sync plan!");
	}

	void TestCrossQueueWriteAfterWriteBuildsSync()
	{
		RenderGraph graph;

		RenderGraph::ImageInfo image;
		image.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT);
		graph.AddImage("image", image);

		RenderGraph::BufferInfo output;
		output.SetAsExternal(RenderGraph::QueueType::COMPUTE);
		graph.AddBuffer("output", output);

		RenderGraph::GraphicsPassInfo graphicsWritePass;
		graphicsWritePass.AddStorageImage("image", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
		graph.AddPass("graphics_write", graphicsWritePass);

		RenderGraph::ComputePassInfo computeWritePass;
		computeWritePass.AddStorageImage("image", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		computeWritePass.AddDescriptorStorageBuffer("output", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("compute_write", computeWritePass);

		graph.Build();

		const RenderGraphTestProbe::CrossQueueBuildSummary summary =
			RenderGraphTestProbe::SummarizeCrossQueueBuild(graph);
		CHECK_TRUE(summary.submitBatchCount == 2, "Cross-queue write-after-write should split submit batches!");
		CHECK_TRUE(summary.graphicsReleaseBarrierCount == 1, "Cross-queue write-after-write should record a queue release barrier!");
		CHECK_TRUE(summary.computeAcquireBarrierCount == 1, "Cross-queue write-after-write should record a queue acquire barrier!");
		CHECK_TRUE(summary.graphicsSignalPlanCount == 1, "Cross-queue write-after-write should signal one queue sync plan!");
		CHECK_TRUE(summary.computeWaitPlanCount == 1, "Cross-queue write-after-write should wait on one queue sync plan!");
	}

	void TestRenderGraphCrossQueueReleaseFollowsLastSourceRead()
	{
		using AccessMode = RenderGraph::AccessMode;
		for (const bool addGraphicsReader : {false, true})
		{
			RenderGraph graph;
			RenderGraph::BufferInfo buffer;
			buffer.SetSize(256);
			buffer.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
			graph.AddBuffer("shared", buffer);

			RenderGraph::GraphicsPassInfo writer;
			writer.AddDescriptorStorageBuffer("shared", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, AccessMode::Write);
			graph.AddPass("write", writer);
			if (addGraphicsReader)
			{
				RenderGraph::GraphicsPassInfo reader;
				reader.AddDescriptorStorageBuffer("shared", VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, AccessMode::Read);
				reader.SetNeverCull();
				graph.AddPass("graphics_read", reader);
			}

			RenderGraph::ComputePassInfo reader;
			reader.AddDescriptorStorageBuffer("shared", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, AccessMode::Read);
			reader.SetNeverCull();
			graph.AddPass("compute_read", reader);

			const auto plan = graph.Build();
			const auto shared = plan->GetBufferIndex("shared");
			const auto computeReader = plan->GetPassIndex("compute_read");
			bool writerScheduled = false;
			bool graphicsReaderScheduled = false;
			bool bufferReleased = false;
			bool bufferReleasedEarly = false;
			bool computeWaits = false;
			bool computeAcquires = false;
			for (uint32_t i = 0; i < plan->GetSubmitBatchCount(); ++i)
			{
				const auto& batch = plan->GetSubmitBatch(i);
				for (const auto& group : batch.graphicsGroups)
				{
					for (const auto pass : group.passes)
					{
						const auto& name = plan->GetPass(pass).name;
						writerScheduled |= name == "write";
						if (name == "graphics_read")
						{
							CHECK_TRUE(writerScheduled, "The graphics reader must follow the writer!");
							graphicsReaderScheduled = true;
						}
					}
					for (const auto& barrier : group.queueReleaseBarriers)
					{
						if (barrier.buffer != shared)
							continue;
						CHECK_TRUE(writerScheduled, "Graphics must write the buffer before releasing it!");
						const auto masks = plan->GetBarrierMasks(barrier);
						CHECK_TRUE((masks.srcAccessMask & VK_ACCESS_SHADER_WRITE_BIT) != 0 &&
							masks.dstAccessMask == VK_ACCESS_SHADER_READ_BIT,
							"The handoff must make the storage write visible to the destination storage reader!");
						bufferReleased = true;
						bufferReleasedEarly |= addGraphicsReader && !graphicsReaderScheduled;
					}
				}
				for (const auto& group : batch.computeGroups)
				{
					if (std::ranges::find(group.passes, computeReader) == group.passes.end())
						continue;
					computeWaits |= std::ranges::any_of(group.queueWaitPlans, [](const auto& wait)
					{
						return wait.srcQueue == RenderGraph::QueueType::GRAPHICS;
					});
					computeAcquires |= std::ranges::any_of(group.prologueBarriers, [shared](const auto& barrier)
					{
						return barrier.buffer == shared;
					});
				}
			}
			CHECK_TRUE(bufferReleased && computeWaits && computeAcquires,
				"The compute reader must wait for graphics and acquire the released buffer!");
			CHECK_TRUE(graphicsReaderScheduled == addGraphicsReader, "The added graphics reader must remain scheduled!");
			CHECK_TRUE(!bufferReleasedEarly, "The buffer release must follow the last graphics read!");
		}
	}

	void TestRenderGraphRejectsConcurrentInternalBuffers()
	{
		RenderGraph graph;
		RenderGraph::BufferInfo buffer;
		buffer.SetSize(256);
		buffer.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		buffer.CustomizeSharingMode(VK_SHARING_MODE_CONCURRENT);
		graph.AddBuffer("buffer", buffer);
		RenderGraph::ComputePassInfo write;
		write.AddDescriptorStorageBuffer("buffer", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		write.SetNeverCull();
		graph.AddPass("write", write);

		ExpectThrows([&] { graph.Build(); }, "require exclusive sharing mode");
	}

	void TestRenderGraphPrunesDeadScratch()
	{
		for (const bool keepScratchPass : {false, true})
		{
			RenderGraph graph;
			RenderGraph::BufferInfo scratch;
			scratch.SetSize(256);
			scratch.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
			graph.AddBuffer("scratch", scratch);
			RenderGraph::ImageInfo scratchImage;
			scratchImage.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT);
			graph.AddImage("scratch_image", scratchImage);

			RenderGraph::BufferInfo output;
			output.SetAsExternal(RenderGraph::QueueType::COMPUTE);
			graph.AddBuffer("output", output);

			RenderGraph::ComputePassInfo scratchPass;
			scratchPass.AddDescriptorStorageBuffer("scratch", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
			scratchPass.AddStorageImage("scratch_image", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
			scratchPass.SetNeverCull(keepScratchPass);
			graph.AddPass("write_scratch", scratchPass);

			RenderGraph::ComputePassInfo outputPass;
			outputPass.AddDescriptorStorageBuffer("output", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
			graph.AddPass("write_output", outputPass);

			const auto plan = graph.Build();
			std::vector<std::string> scheduled;
			for (uint32_t i = 0; i < plan->GetSubmitBatchCount(); ++i)
				plan->GetSubmitBatch(i).ForEachGroup([&](const auto& group)
				{
					for (const auto pass : group.passes)
						scheduled.push_back(plan->GetPass(pass).name);
				});
			CHECK_TRUE(scheduled.size() == (keepScratchPass ? 2u : 1u) &&
				std::ranges::find(scheduled, "write_output") != scheduled.end(), "The external output must be scheduled!");
			CHECK_TRUE((std::ranges::find(scheduled, "write_scratch") != scheduled.end()) == keepScratchPass,
				"Only the never-cull scratch writer must be scheduled!");
			const auto& scratchRecord = plan->GetPass(plan->GetPassIndex("write_scratch"));
			CHECK_TRUE(scratchRecord.name == "write_scratch" && scratchRecord.active == keepScratchPass &&
				scratchRecord.bufferUsages.at(0).buffer == "scratch" &&
				scratchRecord.imageUsages.at(0).image == "scratch_image",
				"The scratch pass and its named resource declarations must remain available for diagnostics!");

			const auto outputIndex = plan->GetBufferIndex("output");
			CHECK_TRUE(!plan->GetBufferSubmitBoundary(outputIndex).IsEmpty(),
				"The external output must have a live submit boundary!");
			CHECK_TRUE(plan->GetBufferCount() == (keepScratchPass ? 2u : 1u) &&
				plan->GetImageCount() == (keepScratchPass ? 1u : 0u),
				"The physical plan must contain only resources used by scheduled passes!");
			ExpectThrows([&] { plan->GetBufferIndex("missing"); }, "buffer name is not registered");
			ExpectThrows([&] { plan->GetImageIndex("missing"); }, "image name is not registered");
			ExpectThrows([&] { (void)plan->GetBufferHandle("missing"); }, "buffer name is not registered");
			ExpectThrows([&] { (void)plan->GetImageHandle("missing"); }, "image name is not registered");
			ExpectThrows([&] { (void)plan->GetBufferHandle("scratch_image"); }, "buffer name is not registered");
			ExpectThrows([&] { (void)plan->GetImageHandle("output"); }, "image name is not registered");
			if (keepScratchPass)
			{
				const auto scratchIndex = plan->GetBufferIndex("scratch");
				CHECK_TRUE(scratchIndex < plan->GetBufferCount() && scratchIndex != outputIndex &&
					plan->GetImageIndex("scratch_image") < plan->GetImageCount(),
					"Live scratch names must resolve to physical resources alongside the external output!");
			}
			else
			{
				CHECK_TRUE(scratchRecord.bufferUsages.front().bufferIndex == RenderGraph::INVALID_INDEX &&
					scratchRecord.imageUsages.front().imageIndex == RenderGraph::INVALID_INDEX,
					"Culled pass diagnostics must not identify another resource's physical slot!");
				ExpectThrows([&] { plan->GetBufferIndex("scratch"); }, "buffer has no active use");
				ExpectThrows([&] { plan->GetImageIndex("scratch_image"); }, "image has no active use");
				ExpectThrows([&] { (void)plan->GetBufferHandle("scratch"); }, "buffer has no active use");
				ExpectThrows([&] { (void)plan->GetImageHandle("scratch_image"); }, "image has no active use");
			}
		}
	}

	void TestNeverCullPassWithoutExternalUsageIsScheduled()
	{
		RenderGraph graph;

		RenderGraph::BufferInfo scratch;
		scratch.SetSize(256);
		scratch.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		graph.AddBuffer("scratch", scratch);

		RenderGraph::ComputePassInfo sideEffectPass;
		sideEffectPass.SetNeverCull();
		sideEffectPass.AddDescriptorStorageBuffer("scratch", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("side_effect", sideEffectPass);

		graph.Build();

		const std::vector<std::string> names = RenderGraphTestProbe::GetScheduledPassNames(graph);
		CHECK_TRUE(names.size() == 1, "Never-cull pass should be scheduled without external resource usage!");
		CHECK_TRUE(names.front() == "side_effect", "Never-cull pass should be the scheduled pass!");
	}

	void TestCullKeepsExternalUsageDependencies()
	{
		RenderGraph graph;

		RenderGraph::BufferInfo intermediate;
		intermediate.SetSize(256);
		intermediate.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
		graph.AddBuffer("intermediate", intermediate);

		RenderGraph::BufferInfo output;
		output.SetAsExternal(RenderGraph::QueueType::COMPUTE);
		graph.AddBuffer("output", output);

		RenderGraph::ComputePassInfo producerPass;
		producerPass.AddDescriptorStorageBuffer("intermediate", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("producer", producerPass);

		RenderGraph::ComputePassInfo outputPass;
		outputPass.AddDescriptorUniformBuffer("intermediate", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		outputPass.AddDescriptorStorageBuffer("output", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("output", outputPass);

		graph.Build();

		const std::vector<std::string> names = RenderGraphTestProbe::GetScheduledPassNames(graph);
		CHECK_TRUE(names.size() == 2, "The external output pass and its dependency should be scheduled!");
		CHECK_TRUE(names[0] == "producer", "The dependency should be scheduled before the external output pass!");
		CHECK_TRUE(names[1] == "output", "The external output pass should be scheduled!");
	}

	void TestStorageOverwriteCulling()
	{
		using AccessMode = RenderGraph::AccessMode;
		constexpr auto stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		for (const bool useImage : {false, true})
		{
			for (const auto overwriteMode : {AccessMode::Write, AccessMode::ReadWrite})
			{
				RenderGraph graph;
				if (useImage)
				{
					RenderGraph::ImageInfo image;
					image.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT);
					graph.AddImage("data", image);
				}
				else
				{
					RenderGraph::BufferInfo buffer;
					buffer.SetSize(256);
					buffer.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
					graph.AddBuffer("data", buffer);
				}
				auto addPass = [&](const char* name, AccessMode mode, bool keep = false)
				{
					RenderGraph::ComputePassInfo pass;
					if (useImage)
						pass.AddStorageImage("data", stage, {}, mode);
					else
						pass.AddDescriptorStorageBuffer("data", stage, mode);
					pass.SetNeverCull(keep);
					graph.AddPass(name, pass);
				};
				addPass("initialize", AccessMode::ReadWrite);
				addPass("unused_read", AccessMode::Read);
				addPass("overwrite", overwriteMode);
				addPass("consume", AccessMode::Read, true);
				graph.Build();

				const auto names = RenderGraphTestProbe::GetScheduledPassNames(graph);
				const std::vector<std::string> expected = overwriteMode == AccessMode::Write
					? std::vector<std::string>{"overwrite", "consume"}
					: std::vector<std::string>{"initialize", "overwrite", "consume"};
				CHECK_TRUE(names == expected,
					"A storage overwrite keeps the previous producer only when it reads the previous value!");
			}
		}
	}

	void TestNonOverlappingInternalBuffersAliasByDefault()
	{
		RenderGraph graph;

		RenderGraph::BufferInfo scratch;
		scratch.SetSize(256);
		scratch.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
		graph.AddBuffer("scratch_a", scratch);
		graph.AddBuffer("scratch_b", scratch);

		RenderGraph::BufferInfo output;
		output.SetAsExternal(RenderGraph::QueueType::COMPUTE);
		graph.AddBuffer("output", output);

		RenderGraph::ComputePassInfo writeA;
		writeA.AddDescriptorStorageBuffer("scratch_a", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, RenderGraph::AccessMode::Write);
		graph.AddPass("write_a", writeA);

		RenderGraph::ComputePassInfo readA;
		readA.AddDescriptorStorageBuffer("scratch_a", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, RenderGraph::AccessMode::Read);
		readA.AddDescriptorStorageBuffer("output", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("read_a", readA);

		RenderGraph::ComputePassInfo writeB;
		writeB.AddDescriptorStorageBuffer("scratch_b", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, RenderGraph::AccessMode::Write);
		graph.AddPass("write_b", writeB);

		RenderGraph::ComputePassInfo readB;
		readB.AddDescriptorStorageBuffer("scratch_b", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, RenderGraph::AccessMode::Read);
		readB.AddDescriptorStorageBuffer("output", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("read_b", readB);

		graph.AddExtraPassDependency("read_a", "write_b");
		graph.Build();

		CHECK_TRUE(
			RenderGraphTestProbe::GetBuiltBufferIndex(graph, "scratch_a") ==
			RenderGraphTestProbe::GetBuiltBufferIndex(graph, "scratch_b"),
			"Non-overlapping compatible internal buffers should alias by default!");
		CHECK_TRUE(
			RenderGraphTestProbe::GetBuiltBufferIndex(graph, "scratch_a") ==
			RenderGraphTestProbe::GetBuiltBufferIndex(graph, "scratch_b"),
			"Aliased buffers should resolve to the same compact physical resource!");
	}

	void TestAliasingMaterializationPreservesLogicalInputs()
	{
		RenderGraph graph;

		RenderGraph::BufferInfo scratch;
		scratch.SetSize(256);
		scratch.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
		graph.AddBuffer("unused_scratch", scratch);
		graph.AddBuffer("scratch_a", scratch);
		graph.AddBuffer("scratch_b", scratch);

		RenderGraph::BufferInfo output;
		output.SetAsExternal(RenderGraph::QueueType::COMPUTE);
		graph.AddBuffer("output", output);

		RenderGraph::ComputePassInfo writeA;
		writeA.AddDescriptorStorageBuffer("scratch_a", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("write_a", writeA);

		RenderGraph::ComputePassInfo readA;
		readA.AddDescriptorUniformBuffer("scratch_a", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		readA.AddDescriptorStorageBuffer("output", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("read_a", readA);

		RenderGraph::ComputePassInfo writeB;
		writeB.AddDescriptorStorageBuffer("scratch_b", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("write_b", writeB);

		RenderGraph::ComputePassInfo readB;
		readB.AddDescriptorUniformBuffer("scratch_b", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		readB.AddDescriptorStorageBuffer("output", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("read_b", readB);

		graph.AddExtraPassDependency("read_a", "write_b");
		graph.Build();

		const auto physicalScratchA = RenderGraphTestProbe::GetBuiltBufferIndex(graph, "scratch_a");
		const auto physicalScratchB = RenderGraphTestProbe::GetBuiltBufferIndex(graph, "scratch_b");
		const auto physicalOutput = RenderGraphTestProbe::GetBuiltBufferIndex(graph, "output");

		CHECK_TRUE(physicalScratchA == physicalScratchB, "Aliased logical buffers must share one physical index!");
		CHECK_TRUE(physicalScratchA < RenderGraphTestProbe::GetBuiltBufferCount(graph), "Build buffer index is out of bounds!");
		CHECK_TRUE(physicalOutput < RenderGraphTestProbe::GetBuiltBufferCount(graph), "External build buffer index is out of bounds!");
		CHECK_TRUE(RenderGraphTestProbe::GetBuiltBufferCount(graph) == 2, "Two logical scratch buffers should compact to one build buffer plus output!");

		CHECK_TRUE(
			RenderGraphTestProbe::GetInputBufferUsageIndex(graph, "write_a", "scratch_a") == ~0u,
			"Build must not write resolved indices into the original pass input!");
		CHECK_TRUE(
			RenderGraphTestProbe::GetInputBufferUsageIndex(graph, "write_b", "scratch_b") == ~0u,
			"Build must not write resolved indices into the original pass input!");
		CHECK_TRUE(
			RenderGraphTestProbe::GetInputBufferUsageIndex(graph, "read_a", "output") == ~0u,
			"Build must not write resolved indices into the original pass input!");
		CHECK_TRUE(
			RenderGraphTestProbe::GetInputPassAdjacencyCount(graph, "write_a") == 0,
			"Build must not write dependency edges into the original pass input!");

		CHECK_TRUE(
			RenderGraphTestProbe::GetBuiltBufferUsageIndex(graph, "write_a", "scratch_a") == physicalScratchA,
			"Built pass should use the physical buffer index!");

		graph.Build();
		CHECK_TRUE(
			RenderGraphTestProbe::GetBuiltBufferIndex(graph, "scratch_a") == physicalScratchA &&
			RenderGraphTestProbe::GetBuiltBufferIndex(graph, "scratch_b") == physicalScratchB,
			"Repeated builds should preserve materialized resource mapping!");
	}

	void TestOverlappingInternalBuffersDoNotAlias()
	{
		RenderGraph graph;

		RenderGraph::BufferInfo scratch;
		scratch.SetSize(256);
		scratch.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
		graph.AddBuffer("scratch_a", scratch);
		graph.AddBuffer("scratch_b", scratch);

		RenderGraph::BufferInfo output;
		output.SetAsExternal(RenderGraph::QueueType::COMPUTE);
		graph.AddBuffer("output", output);

		RenderGraph::ComputePassInfo writeA;
		writeA.AddDescriptorStorageBuffer("scratch_a", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("write_a", writeA);

		RenderGraph::ComputePassInfo writeB;
		writeB.AddDescriptorStorageBuffer("scratch_b", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("write_b", writeB);

		RenderGraph::ComputePassInfo readBoth;
		readBoth.AddDescriptorUniformBuffer("scratch_a", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		readBoth.AddDescriptorUniformBuffer("scratch_b", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		readBoth.AddDescriptorStorageBuffer("output", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("read_both", readBoth);

		graph.Build();

		CHECK_TRUE(
			RenderGraphTestProbe::GetBuiltBufferIndex(graph, "scratch_a") !=
			RenderGraphTestProbe::GetBuiltBufferIndex(graph, "scratch_b"),
			"Overlapping internal buffers must not alias!");
	}

	void TestCrossQueueInternalBuffersDoNotAlias()
	{
		RenderGraph graph;

		RenderGraph::BufferInfo scratch;
		scratch.SetSize(256);
		scratch.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
		graph.AddBuffer("scratch_compute", scratch);
		graph.AddBuffer("scratch_graphics", scratch);

		RenderGraph::ImageInfo output;
		output.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
		graph.AddImage("output", output);

		RenderGraph::ComputePassInfo computeWrite;
		computeWrite.AddDescriptorStorageBuffer("scratch_compute", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("compute_write", computeWrite);

		RenderGraph::ComputePassInfo computeRead;
		computeRead.AddDescriptorUniformBuffer("scratch_compute", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("compute_read", computeRead);

		RenderGraph::GraphicsPassInfo graphicsWrite;
		graphicsWrite.AddDescriptorStorageBuffer("scratch_graphics", VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT);
		graph.AddPass("graphics_write", graphicsWrite);

		RenderGraph::GraphicsPassInfo graphicsRead;
		graphicsRead.AddDescriptorUniformBuffer("scratch_graphics", VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT);
		graphicsRead.AddStorageImage("output", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
		graph.AddPass("graphics_read", graphicsRead);

		graph.AddExtraPassDependency("compute_read", "graphics_write");
		graph.Build();

		CHECK_TRUE(
			RenderGraphTestProbe::GetBuiltBufferIndex(graph, "scratch_compute") !=
			RenderGraphTestProbe::GetBuiltBufferIndex(graph, "scratch_graphics"),
			"Internal buffers used by different queues must not alias!");
	}

	void TestResourceAliasingCanBeDisabled()
	{
		RenderGraph graph;
		graph.EnableResourceAliasing(false);

		RenderGraph::BufferInfo scratch;
		scratch.SetSize(256);
		scratch.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
		graph.AddBuffer("scratch_a", scratch);
		graph.AddBuffer("scratch_b", scratch);

		RenderGraph::BufferInfo output;
		output.SetAsExternal(RenderGraph::QueueType::COMPUTE);
		graph.AddBuffer("output", output);

		RenderGraph::ComputePassInfo writeA;
		writeA.AddDescriptorStorageBuffer("scratch_a", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("write_a", writeA);

		RenderGraph::ComputePassInfo readA;
		readA.AddDescriptorUniformBuffer("scratch_a", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		readA.AddDescriptorStorageBuffer("output", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("read_a", readA);

		RenderGraph::ComputePassInfo writeB;
		writeB.AddDescriptorStorageBuffer("scratch_b", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("write_b", writeB);

		RenderGraph::ComputePassInfo readB;
		readB.AddDescriptorUniformBuffer("scratch_b", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		readB.AddDescriptorStorageBuffer("output", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("read_b", readB);

		graph.AddExtraPassDependency("read_a", "write_b");
		graph.Build();

		CHECK_TRUE(
			RenderGraphTestProbe::GetBuiltBufferIndex(graph, "scratch_a") !=
			RenderGraphTestProbe::GetBuiltBufferIndex(graph, "scratch_b"),
			"Disabled resource aliasing should keep internal buffers independent!");
	}

	void TestNonOverlappingInternalImagesAliasWhenDescriptorsMatch()
	{
		RenderGraph graph;

		RenderGraph::ImageInfo scratch;
		scratch.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
		graph.AddImage("unused_scratch", scratch);
		graph.AddImage("scratch_a", scratch);
		graph.AddImage("scratch_b", scratch);

		RenderGraph::BufferInfo output;
		output.SetAsExternal(RenderGraph::QueueType::COMPUTE);
		graph.AddBuffer("output", output);

		RenderGraph::ComputePassInfo writeA;
		writeA.AddStorageImage("scratch_a", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("write_a", writeA);

		RenderGraph::ComputePassInfo readA;
		readA.AddSampledImage("scratch_a", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		readA.AddDescriptorStorageBuffer("output", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("read_a", readA);

		RenderGraph::ComputePassInfo writeB;
		writeB.AddStorageImage("scratch_b", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("write_b", writeB);

		RenderGraph::ComputePassInfo readB;
		readB.AddSampledImage("scratch_b", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		readB.AddDescriptorStorageBuffer("output", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("read_b", readB);

		graph.AddExtraPassDependency("read_a", "write_b");
		const auto plan = graph.Build();

		CHECK_TRUE(
			RenderGraphTestProbe::GetBuiltImageIndex(graph, "scratch_a") ==
			RenderGraphTestProbe::GetBuiltImageIndex(graph, "scratch_b"),
			"Non-overlapping compatible internal images should alias!");
		CHECK_TRUE(
			RenderGraphTestProbe::GetBuiltImageIndex(graph, "scratch_a") ==
			RenderGraphTestProbe::GetBuiltImageIndex(graph, "scratch_b"),
			"Aliased images should resolve to the same compact physical resource!");
		CHECK_TRUE(
			RenderGraphTestProbe::GetBuiltImageCount(graph) == 1,
			"Two aliased logical images should compact to one physical image!");
		CHECK_TRUE(
			RenderGraphTestProbe::GetInputImageUsageIndex(graph, "write_a", "scratch_a") == ~0u,
			"Build must not write resolved image indices into the original pass input!");
		CHECK_TRUE(
			RenderGraphTestProbe::GetBuiltImageUsageIndex(graph, "write_a", "scratch_a") ==
			RenderGraphTestProbe::GetBuiltImageIndex(graph, "scratch_a"),
			"Built image pass should use the physical image index!");

		const auto& groups = plan->GetSubmitBatch(0).computeGroups;
		CHECK_TRUE(groups.size() == 4, "Both logical images must have a writer and a reader!");
		const auto physical = plan->GetImageIndex("scratch_a");
		const RenderGraph::ImageSubresourceRange cell(0, 0);
		const std::vector<VkImageLayout> expectedLayouts{
			VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
		};
		VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
		for (size_t groupIndex = 0; groupIndex < groups.size(); ++groupIndex)
		{
			RenderGraphTestProbe::ReplayImagePrologueBarriers(*plan, groups[groupIndex], physical, cell, layout);
			CHECK_TRUE(layout == expectedLayouts[groupIndex],
				"Reusing an aliased image must preserve the layout history of its physical subresource!");
		}
	}

	void TestInternalImagesWithDifferentDescriptorsDoNotAlias()
	{
		RenderGraph graph;

		RenderGraph::ImageInfo scratchA;
		scratchA.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
		scratchA.CustomizeSize2D(64, 64);
		graph.AddImage("scratch_a", scratchA);

		RenderGraph::ImageInfo scratchB;
		scratchB.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
		scratchB.CustomizeSize2D(128, 64);
		graph.AddImage("scratch_b", scratchB);

		RenderGraph::BufferInfo output;
		output.SetAsExternal(RenderGraph::QueueType::COMPUTE);
		graph.AddBuffer("output", output);

		RenderGraph::ComputePassInfo writeA;
		writeA.AddStorageImage("scratch_a", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("write_a", writeA);

		RenderGraph::ComputePassInfo readA;
		readA.AddSampledImage("scratch_a", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		readA.AddDescriptorStorageBuffer("output", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("read_a", readA);

		RenderGraph::ComputePassInfo writeB;
		writeB.AddStorageImage("scratch_b", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("write_b", writeB);

		RenderGraph::ComputePassInfo readB;
		readB.AddSampledImage("scratch_b", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		readB.AddDescriptorStorageBuffer("output", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
		graph.AddPass("read_b", readB);

		graph.AddExtraPassDependency("read_a", "write_b");
		graph.Build();

		CHECK_TRUE(
			RenderGraphTestProbe::GetBuiltImageIndex(graph, "scratch_a") !=
			RenderGraphTestProbe::GetBuiltImageIndex(graph, "scratch_b"),
			"Internal images with different descriptors must not alias!");
	}

	void TestGraphicsPassIsOpaqueAndPreservesRenderPassScope()
	{
		RenderGraph graph;
		RenderGraph::GraphicsPassInfo pass;
		pass.SetNeverCull();
		graph.AddPass("opaque", pass);
		graph.Build();

		const auto groups = RenderGraphTestProbe::GetGraphicsGroups(graph);
		CHECK_TRUE(groups.size() == 1, "Opaque graphics pass should create one graphics group!");
		CHECK_TRUE(!groups.front().managedRenderPass, "GraphicsPassInfo must remain unmanaged!");
		CHECK_TRUE(RenderGraphTestProbe::OpaqueGraphicsPreservesRenderPassScope(), "Opaque graphics pass must preserve caller render pass scopes!");
	}

	void TestRenderPassInfoIsAHardGroupBoundary()
	{
		RenderGraph graph;
		RenderGraph::ImageInfo image;
		image.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
		graph.AddImage("color", image);

		RenderGraph::SubpassInfo before;
		before.AddColorAttachment(0, "color");
		before.SetNeverCull();
		graph.AddPass("before", before);

		RenderGraph::RenderPassInfo middle;
		middle.AddColorAttachment(0, "color");
		middle.SetNeverCull();
		graph.AddPass("middle", middle);

		RenderGraph::SubpassInfo after;
		after.AddColorAttachment(0, "color");
		after.SetNeverCull();
		graph.AddPass("after", after);
		graph.Build();

		const auto groups = RenderGraphTestProbe::GetGraphicsGroups(graph);
		CHECK_TRUE(groups.size() == 3, "RenderPassInfo must split neighboring SubpassInfo groups!");
		for (const auto& group : groups)
		{
			CHECK_TRUE(group.managedRenderPass, "All attachment passes should be managed!");
			CHECK_TRUE(group.passes.size() == 1, "RenderPassInfo boundary should keep every group independent!");
			CHECK_TRUE(group.subpassCount == 1, "Each independent managed group should have one subpass!");
		}
	}

	void CheckManagedRenderPassImageLayoutHistory(bool inLoad)
	{
		RenderGraph graph;
		RenderGraph::ImageInfo image;
		image.CustomizeArrayLayers(2);
		graph.AddImage("input", image);
		image.CustomizeArrayLayers(1);
		graph.AddImage("output", image);

		const RenderGraph::ImageSubresourceRange cell(0, 0);
		RenderGraph::AttachmentInfo clear;
		clear.SetSubresourceRange(cell);
		clear.SetLoadStoreOperations(VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
		RenderGraph::RenderPassInfo writer;
		writer.AddColorAttachment(0, "input", clear);
		graph.AddPass("write", writer);

		RenderGraph::SubpassInfo vertexReader;
		vertexReader.AddColorAttachment(0, "output");
		vertexReader.AddSampledImage("input", VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, cell);
		graph.AddPass("read_vertex", vertexReader);
		RenderGraph::SubpassInfo fragmentReader;
		fragmentReader.AddColorAttachment(0, "output");
		fragmentReader.AddSampledImage("input", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, cell);
		graph.AddPass("read_fragment", fragmentReader);
		graph.AddExtraPassDependency("read_vertex", "read_fragment");

		const auto finalLoadOp = inLoad ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
		RenderGraph::ImageSubresourceRange finalRange = cell;
		finalRange.layerCount = inLoad ? 1 : 2;
		RenderGraph::AttachmentInfo finalAttachment;
		finalAttachment.SetSubresourceRange(finalRange);
		finalAttachment.SetLoadStoreOperations(finalLoadOp, VK_ATTACHMENT_STORE_OP_STORE);
		RenderGraph::RenderPassInfo overwrite;
		overwrite.AddColorAttachment(0, "input", finalAttachment);
		overwrite.SetNeverCull();
		graph.AddPass("overwrite", overwrite);

		const auto plan = graph.Build();
		const auto& groups = plan->GetSubmitBatch(0).graphicsGroups;
		CHECK_TRUE(groups.size() == 3 && groups.at(1).passes.size() == 2,
			"Both sampled readers must share a managed render pass prologue!");
		const auto input = plan->GetImageIndex("input");
		VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
		RenderGraphTestProbe::ReplayImagePrologueBarriers(*plan, groups.front(), input, cell, layout);
		const auto& first = groups.front().renderPassPlan.value().attachments.at(0);
		CHECK_TRUE(first.image == input && first.initialLayout == layout && first.finalLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			"The first attachment must establish the layout tracked after the render pass!");
		layout = first.finalLayout;

		const auto scopes = RenderGraphTestProbe::ReplayImagePrologueBarriers(*plan, groups.at(1), input, cell, layout);
		CHECK_TRUE(layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, "The merged readers must share one sampled layout transition!");
		VkPipelineStageFlags visibleReadStages = 0;
		for (const auto& masks : scopes)
		{
			if ((masks.srcStageMask & VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT) != 0 &&
				(masks.srcAccessMask & VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT) != 0 &&
				(masks.dstAccessMask & VK_ACCESS_SHADER_READ_BIT) != 0)
			{
				visibleReadStages |= masks.dstStageMask;
			}
		}
		constexpr VkPipelineStageFlags readStages =
			VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
		CHECK_TRUE((visibleReadStages & readStages) == readStages, "The shared prologue must make the write visible to both subpasses!");

		RenderGraphTestProbe::ReplayImagePrologueBarriers(*plan, groups.back(), input, cell, layout);
		const auto& last = groups.back().renderPassPlan.value().attachments.at(0);
		CHECK_TRUE(last.image == input && last.loadOp == finalLoadOp &&
			last.initialLayout == layout && layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			"The prologue must restore the physical attachment layout before the render pass!");
		if (!inLoad)
		{
			const RenderGraph::ImageSubresourceRange untouched(0, 1);
			VkImageLayout untouchedLayout = VK_IMAGE_LAYOUT_UNDEFINED;
			RenderGraphTestProbe::ReplayImagePrologueBarriers(*plan, groups.back(), input, untouched, untouchedLayout);
			CHECK_TRUE(untouchedLayout == last.initialLayout,
				"A newly used array layer must start in the same initial layout as the rest of the attachment!");
		}
	}

	void TestManagedRenderPassImageLayoutHistory()
	{
		CheckManagedRenderPassImageLayoutHistory(true);
		CheckManagedRenderPassImageLayoutHistory(false);
	}

	void TestCompatibleSubpassesMergeAndRepeatedClearSplits()
	{
		RenderGraph graph;
		RenderGraph::ImageInfo image;
		image.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
		graph.AddImage("color", image);

		RenderGraph::AttachmentInfo firstAttachment;
		firstAttachment.SetLoadStoreOperations(VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_DONT_CARE);
		RenderGraph::SubpassInfo first;
		first.AddColorAttachment(0, "color", firstAttachment);
		first.SetNeverCull();
		graph.AddPass("first", first);

		RenderGraph::AttachmentInfo loadAttachment;
		loadAttachment.SetLoadStoreOperations(VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
		RenderGraph::SubpassInfo second;
		second.AddColorAttachment(0, "color", loadAttachment);
		second.SetNeverCull();
		graph.AddPass("second", second);
		graph.Build();

		const auto mergedGroups = RenderGraphTestProbe::GetGraphicsGroups(graph);
		CHECK_TRUE(mergedGroups.size() == 1, "Compatible SubpassInfo passes should merge!");
		CHECK_TRUE(mergedGroups.front().passes.size() == 2, "Merged render pass should contain two passes!");
		CHECK_TRUE(mergedGroups.front().subpassCount == 2, "Merged render pass should contain two subpasses!");
		CHECK_TRUE(mergedGroups.front().loadOps.front() == VK_ATTACHMENT_LOAD_OP_CLEAR, "Merged attachment must use the first subpass loadOp!");
		CHECK_TRUE(mergedGroups.front().storeOps.front() == VK_ATTACHMENT_STORE_OP_STORE, "Merged attachment must use the last subpass storeOp!");

		RenderGraph clearGraph;
		clearGraph.AddImage("color", image);
		RenderGraph::AttachmentInfo clearAttachment;
		clearAttachment.SetLoadStoreOperations(VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
		RenderGraph::SubpassInfo clearFirst;
		clearFirst.AddColorAttachment(0, "color", clearAttachment);
		clearFirst.SetNeverCull();
		clearGraph.AddPass("clear_first", clearFirst);
		RenderGraph::SubpassInfo clearSecond;
		clearSecond.AddColorAttachment(0, "color", clearAttachment);
		clearSecond.SetNeverCull();
		clearGraph.AddPass("clear_second", clearSecond);
		clearGraph.Build();
		CHECK_TRUE(RenderGraphTestProbe::GetGraphicsGroups(clearGraph).size() == 2, "A later CLEAR of the same attachment must split the render pass!");
	}

	void TestIncompatibleAttachmentRangesRolesAndResourceAccessSplit()
	{
		RenderGraph rangeGraph;
		RenderGraph::ImageInfo layeredImage;
		layeredImage.CustomizeArrayLayers(2);
		layeredImage.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
		rangeGraph.AddImage("image", layeredImage);
		RenderGraph::AttachmentInfo bothLayers;
		RenderGraph::ImageSubresourceRange bothRange;
		bothRange.layerCount = 2;
		bothLayers.SetSubresourceRange(bothRange);
		RenderGraph::SubpassInfo rangeFirst;
		rangeFirst.AddColorAttachment(0, "image", bothLayers);
		rangeFirst.SetNeverCull();
		rangeGraph.AddPass("first", rangeFirst);
		RenderGraph::AttachmentInfo secondLayer;
		secondLayer.SetSubresourceRange(RenderGraph::ImageSubresourceRange(0, 1));
		RenderGraph::SubpassInfo rangeSecond;
		rangeSecond.AddColorAttachment(0, "image", secondLayer);
		rangeSecond.SetNeverCull();
		rangeGraph.AddPass("second", rangeSecond);
		rangeGraph.Build();
		CHECK_TRUE(RenderGraphTestProbe::GetGraphicsGroups(rangeGraph).size() == 2, "Overlapping unequal attachment ranges must split managed groups!");

		RenderGraph roleGraph;
		RenderGraph::ImageInfo roleImage;
		roleImage.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
		roleGraph.AddImage("image", roleImage);
		RenderGraph::SubpassInfo colorPass;
		colorPass.AddColorAttachment(0, "image");
		colorPass.SetNeverCull();
		roleGraph.AddPass("color", colorPass);
		RenderGraph::SubpassInfo depthPass;
		depthPass.SetDepthStencilAttachment("image");
		depthPass.SetNeverCull();
		roleGraph.AddPass("depth", depthPass);
		roleGraph.Build();
		CHECK_TRUE(RenderGraphTestProbe::GetGraphicsGroups(roleGraph).size() == 2, "Attachment role conflicts must split managed groups!");

		RenderGraph accessGraph;
		RenderGraph::ImageInfo attachmentImage;
		attachmentImage.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
		accessGraph.AddImage("attachment", attachmentImage);
		RenderGraph::ImageInfo sharedImage;
		sharedImage.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
		accessGraph.AddImage("shared", sharedImage);
		RenderGraph::SubpassInfo readPass;
		readPass.AddColorAttachment(0, "attachment");
		readPass.AddSampledImage("shared", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
		readPass.SetNeverCull();
		accessGraph.AddPass("read", readPass);
		RenderGraph::SubpassInfo writePass;
		writePass.AddColorAttachment(0, "attachment");
		writePass.AddStorageImage("shared", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
		writePass.SetNeverCull();
		accessGraph.AddPass("write", writePass);
		accessGraph.Build();
		CHECK_TRUE(RenderGraphTestProbe::GetGraphicsGroups(accessGraph).size() == 2, "Incompatible non-attachment image access must split managed groups!");
	}

	void TestManagedPlanUsesExactLayersAndPreserveAttachments()
	{
		RenderGraph graph;
		RenderGraph::ImageInfo imageA;
		imageA.CustomizeArrayLayers(2);
		graph.AddImage("a", imageA);
		RenderGraph::ImageInfo imageB;
		graph.AddImage("b", imageB);

		RenderGraph::AttachmentInfo layer0;
		layer0.SetSubresourceRange(RenderGraph::ImageSubresourceRange(0, 0));
		RenderGraph::SubpassInfo first;
		first.AddColorAttachment(0, "a", layer0);
		first.SetNeverCull();
		graph.AddPass("first", first);

		RenderGraph::SubpassInfo middle;
		middle.AddColorAttachment(0, "b");
		middle.SetNeverCull();
		graph.AddPass("middle", middle);

		RenderGraph::AttachmentInfo layer1;
		layer1.SetSubresourceRange(RenderGraph::ImageSubresourceRange(0, 1));
		RenderGraph::SubpassInfo last;
		last.AddColorAttachment(0, "a", layer1);
		last.SetNeverCull();
		graph.AddPass("last", last);
		graph.AddExtraPassDependency("first", "middle");
		graph.AddExtraPassDependency("middle", "last");
		graph.Build();

		const auto groups = RenderGraphTestProbe::GetGraphicsGroups(graph);
		CHECK_TRUE(groups.size() == 1, "Compatible exact layer views should share one render pass!");
		CHECK_TRUE(groups.front().attachmentCount == 3, "Different layer views must remain distinct attachments!");

		RenderGraph preserveGraph;
		preserveGraph.AddImage("a", imageB);
		preserveGraph.AddImage("b", imageB);
		RenderGraph::SubpassInfo preserveFirst;
		preserveFirst.AddColorAttachment(0, "a");
		preserveFirst.SetNeverCull();
		preserveGraph.AddPass("first", preserveFirst);
		RenderGraph::SubpassInfo preserveMiddle;
		preserveMiddle.AddColorAttachment(0, "b");
		preserveMiddle.SetNeverCull();
		preserveGraph.AddPass("middle", preserveMiddle);
		RenderGraph::SubpassInfo preserveLast;
		preserveLast.AddColorAttachment(0, "a");
		preserveLast.SetNeverCull();
		preserveGraph.AddPass("last", preserveLast);
		preserveGraph.AddExtraPassDependency("first", "middle");
		preserveGraph.AddExtraPassDependency("middle", "last");
		preserveGraph.Build();

		const auto preserveGroups = RenderGraphTestProbe::GetGraphicsGroups(preserveGraph);
		CHECK_TRUE(preserveGroups.size() == 1, "Preserve test subpasses should merge!");
		CHECK_TRUE(preserveGroups.front().preserveCounts.size() == 3, "Preserve test should have three subpass plans!");
		CHECK_TRUE(preserveGroups.front().preserveCounts[1] == 1, "Middle subpass must preserve an attachment used again later!");
	}

	void TestResolvePlanAndInferredImageUsages()
	{
		RenderGraph graph;
		RenderGraph::ImageInfo multisampled;
		multisampled.CustomizeSampleCount(VK_SAMPLE_COUNT_4_BIT);
		graph.AddImage("msaa", multisampled);
		RenderGraph::ImageInfo resolved;
		resolved.CustomizeSampleCount(VK_SAMPLE_COUNT_1_BIT);
		graph.AddImage("resolved", resolved);

		RenderGraph::RenderPassInfo pass;
		pass.AddColorAttachment(2, "msaa");
		pass.SetResolveAttachment(2, "resolved");
		pass.SetNeverCull();
		graph.AddPass("resolve", pass);
		graph.Build();

		const auto subpass = RenderGraphTestProbe::GetManagedSubpassPlan(graph, "resolve");
		CHECK_TRUE(subpass.colorAttachments.size() == 3 && subpass.colorAttachments[2] != ~0u, "Color location must be preserved in the managed plan!");
		CHECK_TRUE(subpass.resolveAttachments.size() == 3 && subpass.resolveAttachments[2] != ~0u, "Resolve location must match its source color location!");
		CHECK_TRUE((RenderGraphTestProbe::GetBuiltImageUsage(graph, "msaa") & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0, "Color attachment usage should be inferred!");
		CHECK_TRUE((RenderGraphTestProbe::GetBuiltImageUsage(graph, "resolved") & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0, "Resolve attachment usage should be inferred!");
	}

	void TestManagedAttachmentDeclarationValidation()
	{
		RenderGraph::SubpassInfo duplicateColor;
		duplicateColor.AddColorAttachment(0, "a");
		ExpectThrows([&]() { duplicateColor.AddColorAttachment(0, "b"); }, "already used");

		RenderGraph::SubpassInfo duplicateDepth;
		duplicateDepth.SetDepthStencilAttachment("a");
		ExpectThrows([&]() { duplicateDepth.SetDepthStencilAttachment("b"); }, "only have one");

		RenderGraph emptyGraph;
		RenderGraph::RenderPassInfo emptyPass;
		ExpectThrows([&]() { emptyGraph.AddPass("empty", emptyPass); }, "at least one attachment");

		RenderGraph resolveGraph;
		RenderGraph::ImageInfo image;
		resolveGraph.AddImage("resolved", image);
		RenderGraph::SubpassInfo resolveOnly;
		resolveOnly.SetResolveAttachment(0, "resolved");
		ExpectThrows([&]() { resolveGraph.AddPass("resolve", resolveOnly); }, "no color attachment");

		CHECK_TRUE(RenderGraphTestProbe::PassInfoClearOverridesCanBeCustomized(), "PassInfo clear overrides must support customization!");
	}
#endif // MY_VULKAN_ENABLE_RENDER_GRAPH
}

void RunShaderBindingTests();

void RunCommandBufferTests();
void RunGraphicsPipelineAllocatorTests();
void RunComputeRayTracingPipelineAllocatorTests();
void RunClasPipelineTests();
void RunClasResourceTests();
void RunClasGpuTests();
void RunPartitionedAccelerationStructureTests();
void RunPartitionedAccelerationStructureGpuTests();
void RunAccelerationStructureGpuLayoutTests();
void RunCreateInfoFinalizeTests();
void RunHostCreateInfoFinalizeTests();
void RunRenderPassFinalizeTests();
void RunResourceLifetimeTests();
void RunResourceSubmissionTests();
#if MY_VULKAN_ENABLE_RENDER_GRAPH
void RunRenderGraphSubmitFailureCase(size_t inFailAtSubmit);
void RunRenderGraphRecordingBenchmark();
#endif
void RunInlineExecutionTests();
void RunSwapchainTests();
void RunDescriptorPoolTests();
auto RunDescriptorPoolFatalCase(std::string_view argument) -> int;
void RunSamplerCreationTests();
void RunCommandPoolTests();
void RunBufferAllocationTests();

auto main(int argc, char** argv) -> int
{
	if (argc == 2)
	{
		const int fatalResult = RunDescriptorPoolFatalCase(argv[1]);
		if (fatalResult >= 0) return fatalResult;
	}
	try
	{
#if MY_VULKAN_ENABLE_RENDER_GRAPH
		if (argc == 2)
		{
			const std::string_view argument(argv[1]);
			if (argument == "--render-graph-first-submit-failure") RunRenderGraphSubmitFailureCase(1);
			if (argument == "--render-graph-partial-submit-failure") RunRenderGraphSubmitFailureCase(2);
			if (argument == "--render-graph-recording-benchmark")
			{
				RunRenderGraphRecordingBenchmark();
				return EXIT_SUCCESS;
			}
		}
#endif
		if (argc == 2 && std::string_view(argv[1]) == "--swapchain")
		{
			RunSwapchainTests();
			RunInlineExecutionTests();
			std::cout << "Swapchain and inline execution tests passed." << std::endl;
			return EXIT_SUCCESS;
		}
		RunGraphicsPipelineAllocatorTests();
		if (argc == 2 && std::string_view(argv[1]) == "--graphics-pipeline-allocator")
		{
			std::cout << "Graphics pipeline allocator tests passed." << std::endl;
			return EXIT_SUCCESS;
		}
		RunComputeRayTracingPipelineAllocatorTests();
		if (argc == 2 && std::string_view(argv[1]) == "--pipeline-allocators")
		{
			std::cout << "Pipeline allocator tests passed." << std::endl;
			return EXIT_SUCCESS;
		}
		RunCreateInfoFinalizeTests();
		if (argc == 2 && std::string_view(argv[1]) == "--shared-caches")
		{
			RunResourceSubmissionTests();
			RunDescriptorPoolTests();
			RunSamplerCreationTests();
			std::cout << "Shared cache tests passed." << std::endl;
			return EXIT_SUCCESS;
		}
		RunHostCreateInfoFinalizeTests();
		RunRenderPassFinalizeTests();
		RunCommandBufferTests();
		RunClasPipelineTests();
		RunClasResourceTests();
		RunPartitionedAccelerationStructureTests();
		RunAccelerationStructureGpuLayoutTests();
		RunClasGpuTests();
		RunPartitionedAccelerationStructureGpuTests();
		RunResourceLifetimeTests();
		RunResourceSubmissionTests();
		RunInlineExecutionTests();
		RunSwapchainTests();
		RunDescriptorPoolTests();
		RunSamplerCreationTests();
		RunCommandPoolTests();
		RunBufferAllocationTests();
		RunShaderBindingTests();
		TestSubmissionFrontierPropagation();
		TestCommandQueueRoleDeduplication();
		TestTaskSchedulerDependencies();
		TestFileUtilities();

#if MY_VULKAN_ENABLE_RENDER_GRAPH
		TestRenderGraphBuildSnapshotsOutliveSource();
		TestRenderGraphBarrierMasks();
		TestRenderGraphImageBarrierMasks();
		TestRenderGraphMultiReaderLayouts();
		TestRenderGraphRemainingImageSubresources();
		TestRenderGraphImageSubresourceIntervals();
		TestRenderGraphInvalidImageSubresources();
		TestRenderGraphExternalImageLayouts();
		TestRenderGraphExternalImageReaderScopes();
		TestExternalStorageBufferReaderScopes();
		TestExternalStorageBufferWriteAfterRead();
		TestRenderGraphWriteAfterRead();
#if defined(VK_EXT_mesh_shader)
		TestRenderGraphGraphicsStageOrder();
#endif
		TestSharedExternalDependenciesAreAggregated();
		TestExecuteInfoOwnsTransientPassBindings();
		TestCommandBufferRenderingScopeStateTransitions();
		TestInternalSampledImageRequiresWriter();
		TestInternalAttachmentLoadRequiresWriter();
		TestInternalStorageImageCanBeFirstWriter();
		TestExplicitStorageAccessScopes();
		TestInternalStorageReadsRequireInitializedResources();
		TestImageSubresourceBarrierUsesMipRange();
		TestInternalImageReadFromUntouchedMipStillFails();
		TestExternalImageRejectsAccessFromAnotherQueue();
		TestImageSubresourceCrossQueueSyncForSameMip();
		TestGraphicsToComputeImageDependencyBuildsCrossQueueSync();
		TestComputeToGraphicsBufferDependencyBuildsCrossQueueSync();
		TestCrossQueueWriteAfterWriteBuildsSync();
		TestRenderGraphCrossQueueReleaseFollowsLastSourceRead();
		TestRenderGraphRejectsConcurrentInternalBuffers();
		TestRenderGraphPrunesDeadScratch();
		TestNeverCullPassWithoutExternalUsageIsScheduled();
		TestCullKeepsExternalUsageDependencies();
		TestStorageOverwriteCulling();
		TestNonOverlappingInternalBuffersAliasByDefault();
		TestAliasingMaterializationPreservesLogicalInputs();
		TestOverlappingInternalBuffersDoNotAlias();
		TestCrossQueueInternalBuffersDoNotAlias();
		TestResourceAliasingCanBeDisabled();
		TestNonOverlappingInternalImagesAliasWhenDescriptorsMatch();
		TestInternalImagesWithDifferentDescriptorsDoNotAlias();
		TestGraphicsPassIsOpaqueAndPreservesRenderPassScope();
		TestRenderPassInfoIsAHardGroupBoundary();
		TestManagedRenderPassImageLayoutHistory();
		TestCompatibleSubpassesMergeAndRepeatedClearSplits();
		TestIncompatibleAttachmentRangesRolesAndResourceAccessSplit();
		TestManagedPlanUsesExactLayersAndPreserveAttachments();
		TestResolvePlanAndInferredImageUsages();
		TestManagedAttachmentDeclarationValidation();
#endif // MY_VULKAN_ENABLE_RENDER_GRAPH
	}
	catch (const std::exception& e)
	{
		std::cerr << e.what() << std::endl;
		return EXIT_FAILURE;
	}

	return EXIT_SUCCESS;
}
