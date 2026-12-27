#pragma once
#include "common.h"

#if MY_VULKAN_ENABLE_RENDER_GRAPH

#include "render_graph.h"

class DeviceContext;
class GraphicsPipelineStateInfo;
class HostFence;
class QueueDependency;

class RenderGraphInstance
{
	friend struct RenderGraphTestProbe;

private:
	using BufferIndex = RenderGraph::BufferIndex;
	using ImageIndex = RenderGraph::ImageIndex;
	using PassIndex = RenderGraph::PassIndex;

public:
	struct ExternalBufferInfo
	{
		Buffer* pBuffer{};
		QueueDependency* pAcquireDependency = nullptr;
		QueueDependency* pReleaseDependency = nullptr;
		VkPipelineStageFlags2 enteringStage = 0;
		VkAccessFlags2 enteringAccess = 0;
		VkPipelineStageFlags2 leavingStage = 0;
		VkAccessFlags2 leavingAccess = 0;
	};

	struct ExternalImageInfo
	{
		Image* pImage{};
		QueueDependency* pAcquireDependency = nullptr;
		QueueDependency* pReleaseDependency = nullptr;
		VkImageLayout enteringLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		VkPipelineStageFlags2 enteringStage = 0;
		VkAccessFlags2 enteringAccess = 0;
		// Required for an external image. Supply a valid barrier destination layout.
		VkImageLayout leavingLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		VkPipelineStageFlags2 leavingStage = 0;
		VkAccessFlags2 leavingAccess = 0;
	};

	class ExecutionContext
	{
		friend class RenderGraphInstance;

	private:
		RenderGraphInstance* m_pInstance = nullptr;
		CommandBuffer* m_pCommandBuffer = nullptr;
		const RenderPassDesc* m_pRenderPass = nullptr;
		PassIndex m_currentPass = INVALID_INDEX;
		uint32_t m_currentSubpass = INVALID_INDEX;

	private:
		ExecutionContext() = default;

	public:
		auto ResolveBuffer(const std::string& inName) -> Buffer*;
		auto ResolveImage(const std::string& inName) -> Image*;
		// The handle must come from this instance's build snapshot.
		auto ResolveBuffer(const RenderGraph::BufferHandle& inHandle) -> Buffer*;
		auto ResolveImage(const RenderGraph::ImageHandle& inHandle) -> Image*;
		void ConfigureGraphicsPipelineState(GraphicsPipelineStateInfo& inoutStateInfo) const;
		void RecordCommands(std::function<void(CommandBuffer&)> inProcess);
	};

	using PassProcess = std::function<void(ExecutionContext&)>;

	class PassInfo
	{
		friend class RenderGraphInstance;
		friend struct RenderGraphTestProbe;

	private:
		PassProcess m_process;
		std::unordered_map<uint32_t, VkClearColorValue> m_colorClearValueOverrides;
		std::optional<VkClearDepthStencilValue> m_depthStencilClearValueOverride;

	public:
		void SetProcess(PassProcess inProcess);
		void CustomizeColorClearValue(uint32_t inLocation, const VkClearColorValue& inClearValue);
		void CustomizeDepthStencilClearValue(const VkClearDepthStencilValue& inClearValue);
	};

	class ExecuteInfo final
	{
		friend class RenderGraphInstance;
		friend struct RenderGraphTestProbe;

	private:
		struct PassBinding
		{
			std::string name;
			PassInfo info;
		};

		struct ExternalBufferBinding
		{
			std::string name;
			ExternalBufferInfo info;
		};

		struct ExternalImageBinding
		{
			std::string name;
			ExternalImageInfo info;
		};

		std::vector<PassBinding> m_passes;
		std::vector<ExternalBufferBinding> m_externalBuffers;
		std::vector<ExternalImageBinding> m_externalImages;
		DeviceContext* m_deviceContext = nullptr;
		HostFence* m_graphicsCompletionFence = nullptr;
		HostFence* m_computeCompletionFence = nullptr;
		bool m_independentPassGroupRecording = false;

	public:
		// Use the context on its owning thread with an active frame. Submit
		// pending recordings on the queues used by the graph before Execute.
		// Acquire dependencies must have been signaled on this context.
		void SetDeviceContext(DeviceContext& inContext) { m_deviceContext = &inContext; }
		// Enable when each PassGroup can start with fresh native command buffer state
		// and its deferred recording callbacks can run concurrently with other groups.
		// PassProcess callbacks still run on the context thread in graph order.
		void CustomizeIndependentPassGroupRecording(bool inEnabled) { m_independentPassGroupRecording = inEnabled; }
		void SetUpPass(
			const std::string& inName,
			const PassInfo& inPassInfo);
		// Execute requires bindings for external resources used by active passes.
		// An unused external resource may have a binding without queue dependencies.
		void SetUpExternalBuffer(
			const std::string& inName,
			const ExternalBufferInfo& inBufferInfo);
		void SetUpExternalImage(
			const std::string& inName,
			const ExternalImageInfo& inImageInfo);
		// The caller owns completion fences and must keep them alive until the
		// associated queue submissions complete.
		void SetGraphicsCompletionFence(HostFence& inCompletionFence);
		void SetComputeCompletionFence(HostFence& inCompletionFence);
	};

private:
	static constexpr uint32_t INVALID_INDEX = RenderGraph::INVALID_INDEX;

	struct ManagedRenderPass
	{
		std::unique_ptr<RenderPassDesc> renderPass;
		std::unique_ptr<FramebufferDesc> framebuffer;
		VkRect2D renderArea{};
	};

	struct ClearAttachment
	{
		PassIndex pass;
		uint32_t attachment;
		uint32_t colorLocation = INVALID_INDEX;
	};

	struct CompiledBarrier
	{
		std::unique_ptr<Command> command;
		uint32_t dynamicIndex = INVALID_INDEX;
	};

	struct BarrierCommandData;
	struct DynamicBarrier
	{
		std::unique_ptr<BarrierCommandData> fixedData;
		std::vector<RenderGraph::BarrierPlan> plans;
	};

	struct CompiledPassGroup
	{
		std::vector<PassIndex> passes;
		std::optional<ManagedRenderPass> renderPass;
		uint32_t dynamicRenderPass = INVALID_INDEX;
		std::vector<ClearAttachment> clearAttachments;
		CompiledBarrier queueAcquire;
		CompiledBarrier prologue;
		CompiledBarrier epilogue;
		CompiledBarrier queueRelease;
	};

	struct CompiledQueueSyncEdge
	{
		uint32_t srcSubmit = INVALID_INDEX;
		uint32_t dstSubmit = INVALID_INDEX;
		RenderGraph::QueueType srcQueue = RenderGraph::QueueType::GRAPHICS;
		RenderGraph::QueueType dstQueue = RenderGraph::QueueType::GRAPHICS;
		VkPipelineStageFlags2 waitStage = 0;
	};

	struct CompiledSubmitBatch
	{
		std::vector<CompiledPassGroup> graphicsGroups;
		std::vector<CompiledPassGroup> computeGroups;
		std::vector<uint32_t> graphicsSignalSyncs;
		std::vector<uint32_t> computeSignalSyncs;
		std::vector<uint32_t> graphicsWaitSyncs;
		std::vector<uint32_t> computeWaitSyncs;
	};

	struct CompiledGraphPlan
	{
		std::vector<CompiledSubmitBatch> submitBatches;
		std::vector<CompiledQueueSyncEdge> queueSyncEdges;
		std::vector<DynamicBarrier> dynamicBarriers;
		std::vector<const RenderGraph::SubmitBatch::PassGroupPlan*> dynamicRenderPasses;
	};

	struct ExternalDependencyBinding
	{
		QueueDependency* dependency = nullptr;
		RenderGraph::QueueType queue = RenderGraph::QueueType::GRAPHICS;
		uint32_t waitSubmit = INVALID_INDEX;
		uint32_t signalSubmit = INVALID_INDEX;
	};

	enum class BarrierCommandMode
	{
		NORMAL,
		QUEUE_RELEASE,
		QUEUE_ACQUIRE,
	};

	const RenderGraph::BuildSnapshot m_buildResult;
	std::vector<std::unique_ptr<Buffer>> m_internalBuffers;
	std::vector<std::unique_ptr<Image>> m_internalImages;
	std::vector<Buffer*> m_buffers;
	std::vector<Image*> m_images;
	std::vector<std::optional<ExternalBufferInfo>> m_externalBufferInfos;
	std::vector<std::optional<ExternalImageInfo>> m_externalImageInfos;
	std::vector<PassInfo> m_passInfos;
	CompiledGraphPlan m_compiledPlan;

private:
	void _ApplyPasses(const ExecuteInfo& inExecuteInfo);
	void _ApplyExternalResources(const ExecuteInfo& inExecuteInfo);
	void _SetUpInternalResources();
	void _BindExternalResources();
	void _BuildCompiledGraphPlan();
	void _CompileManagedRenderPass(const RenderGraph::SubmitBatch::PassGroupPlan& inGroup, CompiledPassGroup& inoutGroup);
	auto _CreateManagedRenderPass(const RenderGraph::SubmitBatch::PassGroupPlan& inGroup) const -> ManagedRenderPass;
	auto _BuildExternalDependencyBindings() const->std::vector<ExternalDependencyBinding>;
	auto _GetBuffer(BufferIndex inIndex) const -> Buffer*;
	auto _GetImage(ImageIndex inIndex) const -> Image*;
	void _AppendPassCommands(PassIndex inPassIndex, CommandBuffer& inCommandBuffer);
	void _AppendRenderPassCommands(const CompiledPassGroup& inGroup, const ManagedRenderPass& inRenderPass, CommandBuffer& inCommandBuffer);
	auto _CompileBarrier(
		const std::vector<RenderGraph::BarrierPlan>& inBarrierPlans,
		BarrierCommandMode inMode = BarrierCommandMode::NORMAL) -> CompiledBarrier;
	void _CollectBarrierData(const std::vector<RenderGraph::BarrierPlan>& inBarrierPlans,
		BarrierCommandMode inMode, BarrierCommandData& inoutData) const;
	static auto _CreateBarrierCommand(BarrierCommandData inData) -> std::unique_ptr<Command>;

public:
	explicit RenderGraphInstance(RenderGraph::BuildSnapshot inBuildResult);
	~RenderGraphInstance();
	// Execution checks the frame, used queues and fences, and external bindings
	// before queuing any graph commands. A preflight failure can be retried.
	// After the first batch is queued for recording, an execution failure terminates the process.
	// Use a separate instance for each in-flight execution. Complete every queue's
	// submission through its DeviceContext before reusing or destroying the instance.
	void Execute(const ExecuteInfo& inExecuteInfo);
};

using ExecuteInfo = RenderGraphInstance::ExecuteInfo;

#endif // MY_VULKAN_ENABLE_RENDER_GRAPH
