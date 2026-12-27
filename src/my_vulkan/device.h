#pragma once
#include "common.h"
#include "common_enums.h"
#include <VkBootstrap.h>
#include "image.h"
#include "sampler.h"
#include <mutex>
#include <utility>

class MemoryAllocator;
class DeviceContext;
class DescriptorSetLayoutAllocator;
namespace VulkanDetail
{
	struct ClusterSizeQuery;
	class RenderTargetCache;
    class ShaderModuleAllocator;
	struct RenderPassSnapshot;
	struct ResolvedFramebufferDesc;
}
class PipelineLayoutAllocator;
class GraphicsPipelineAllocator;
class ComputePipelineAllocator;
class RayTracingPipelineAllocator;
class SamplerAllocator;
class DescriptorSetLayout;
class DescriptorSetLayoutCreateInfo;
class PipelineLayout;
class PipelineLayoutCreateInfo;
class RenderPassDesc;
class FramebufferDesc;
class BeginRenderPassCommand;
class ComputeShaderProgram;
class ComputeShaderProgramCreateInfo;
class GraphicsShaderProgram;
class GraphicsShaderProgramCreateInfo;
class RayTracingShaderProgram;
class RayTracingShaderProgramCreateInfo;
class ShaderModule;
class ShaderModuleCreateInfo;
namespace ShaderDetail
{
    struct FinalizedShaders;
    void CreateStages(const FinalizedShaders&, std::vector<std::unique_ptr<ShaderModule>>&,
        std::vector<VkPipelineShaderStageCreateInfo>&);
}

struct UserInput
{
	bool W = false;
	bool S = false;
	bool A = false;
	bool D = false;
	bool Q = false;
	bool E = false;
	bool LMB = false;
	bool RMB = false;
	double xPos = 0.0;
	double yPos = 0.0;
};

class MyDevice final
{
	friend struct InlineExecutionTestProbe;
	friend struct SwapchainTestProbe;
	friend struct WindowTestProbe;
	friend struct DeviceCoreTestProbe;
	friend class SubmissionManager;
	friend class Buffer;
	friend class CommandBuffer;
    friend struct ResourceSubmissionTestProbe;
	friend struct ShaderBindingTestProbe;
	friend struct ResourceLifetimeTestProbe;
	friend struct CreateInfoFinalizeTestProbe;
	friend struct DescriptorPoolTestProbe;
	friend struct SamplerCreationTestProbe;
	friend struct CommandBufferTestProbe;
	friend struct BufferAllocationTestProbe;
	friend struct ClusterAccelerationStructureTestProbe;
	friend struct ClusterAccelerationStructureGpuTestProbe;
	friend struct ClasPipelineTestProbe;
	friend class PartitionedTopLevelAccelStruct;
	friend struct PartitionedAccelerationStructureTestProbe;
	friend struct PartitionedAccelerationStructureGpuTestProbe;
	friend struct VulkanDetail::ClusterSizeQuery;
	friend class GraphicsShaderProgram;
    friend class ComputeShaderProgram;
	friend class RayTracingShaderProgram;
    friend void ShaderDetail::CreateStages(const ShaderDetail::FinalizedShaders&,
        std::vector<std::unique_ptr<ShaderModule>>&, std::vector<VkPipelineShaderStageCreateInfo>&);
	friend class BeginRenderPassCommand;
public:
	struct QueueFamilyIndices
	{
		std::optional<uint32_t> graphicsFamily;
		std::optional<uint32_t> presentFamily;
		std::optional<uint32_t> graphicsAndComputeFamily;
		std::optional<uint32_t> transferFamily;
		auto isComplete() const noexcept -> bool
		{
			return graphicsFamily.has_value()
				&& presentFamily.has_value()
				&& graphicsAndComputeFamily.has_value()
				&& transferFamily.has_value();
		}
	};

private:
	// GLFW stores this object's address for callbacks. Keep it stable for the
	// entire window lifetime, including synchronous event delivery.
	struct WindowOwner
	{
		GLFWwindow* handle = nullptr;
		double xPos = 0.0;
		double yPos = 0.0;
		bool framebufferResized = false;

		WindowOwner() = default;
		WindowOwner(const WindowOwner&) = delete;
		auto operator=(const WindowOwner&) -> WindowOwner& = delete;
		~WindowOwner();

		void Create();
		void Destroy() noexcept;
		auto ShouldClose() const -> bool;
		void PollEvents() const;
		void WaitEvents() const;
		auto GetFramebufferSize() const -> std::pair<int, int>;
		auto GetUserInput() const -> UserInput;
		auto GetTime() const -> double;
	};

	// Keep the window alive through surface destruction and the native device
	// alive through all swapchain, cache and allocator cleanup.
	struct CoreOwner
	{
		vkb::Instance instance;
		vkb::Device device;
		vkb::DispatchTable dispatchTable;
		QueueFamilyIndices familyIndices;
		VkQueue presentQueue = VK_NULL_HANDLE;
		VkQueue graphicsQueue = VK_NULL_HANDLE;
		VkQueue computeQueue = VK_NULL_HANDLE;
		VkQueue transferQueue = VK_NULL_HANDLE;
		VkPhysicalDeviceRayTracingPipelinePropertiesKHR rayTracingProperties{
			VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR };
		bool clusterAccelerationStructureEnabled = false;
		uint32_t clusterAccelerationStructureRevision = 0;
		bool partitionedAccelerationStructureEnabled = false;

		CoreOwner() = default;
		CoreOwner(const CoreOwner&) = delete;

		static void InitializeVolk();
		void Create(GLFWwindow* window);
		void Destroy() noexcept;

	private:
		auto operator=(CoreOwner&&) -> CoreOwner& = default;
	};

	struct SwapchainOwner
	{
		// Generation outlives the wrappers even when a pending replacement unwinds.
		IntrusivePtr<VulkanDetail::SwapchainResource> generation;
		std::vector<std::unique_ptr<SwapchainImage>> images;
		VkExtent2D extent{};
		VkFormat format = VK_FORMAT_UNDEFINED;
		bool needRecreate = false;

		void Replace(const MyDevice& device);
		void Reset() noexcept;
		auto Acquire(VkDevice device, VkSemaphore acquireSemaphore) -> SwapchainImage*;
		void Present(const MyDevice& device, const SwapchainImage& image);
	};

private:
	static std::unique_ptr<MyDevice> s_uptrInstance;

	WindowOwner			m_window;
	CoreOwner			m_core;
	SwapchainOwner		m_swapchain;
	mutable std::array<std::mutex, 4> m_queueHostMutexes;
	struct InlineExecution;
	std::mutex m_inlineExecutionMutex;
	std::unique_ptr<InlineExecution> m_inlineExecution;
	bool				m_initialized = false;
	std::unique_ptr<MemoryAllocator> m_uptrMemoryAllocator;
	std::unique_ptr<DescriptorSetLayoutAllocator> m_uptrDescriptorSetLayoutAllocator;
	std::mutex m_renderTargetCacheMutex;
	std::unique_ptr<VulkanDetail::RenderTargetCache> m_uptrRenderTargetCache;
	std::unique_ptr<PipelineLayoutAllocator> m_uptrPipelineLayoutAllocator;
	std::unique_ptr<GraphicsPipelineAllocator> m_uptrGraphicsPipelineAllocator;
	std::unique_ptr<ComputePipelineAllocator> m_uptrComputePipelineAllocator;
	std::unique_ptr<RayTracingPipelineAllocator> m_uptrRayTracingPipelineAllocator;
	std::unique_ptr<SamplerAllocator> m_uptrSamplerAllocator;
    std::unique_ptr<VulkanDetail::ShaderModuleAllocator> m_uptrShaderModuleAllocator;

private:
	MyDevice();
	MyDevice(const MyDevice& _other) = delete;
	auto _GetNativeQueues() const -> std::array<VkQueue, 4>;
	auto _AcquireQueueHostLock(VkQueue inQueue) const -> std::unique_lock<std::mutex>;
	static auto _WaitForFenceCompletion(VkDevice inDevice, VkFence inFence) -> VkResult;
	void _ExecuteInlineAndWait(std::function<void(VkCommandBuffer)> inRecord);
	void _DestroyInlineExecution() noexcept;
	void _RequireComputeBuildQueue(QueueFamilyType inQueue) const;

	void _CreateDescriptorSetLayoutAllocator();
	void _DestroyDescriptorSetLayoutAllocator();
	void _CreateRenderTargetCache();
	void _DestroyRenderTargetCache();
	// These overloads acquire the render-target mutex once; cache helpers do not lock.
	auto _GetOrCreateRenderPass(const VulkanDetail::RenderPassSnapshot& inSnapshot) -> VkRenderPass;
	auto _GetOrCreateFramebuffer(const VulkanDetail::RenderPassSnapshot& inSnapshot,
		const VulkanDetail::ResolvedFramebufferDesc& inDescription) -> VkFramebuffer;
	void _CreatePipelineLayoutAllocator();
	void _DestroyPipelineLayoutAllocator();
	void _CreatePipelineAllocators();
	void _DestroyPipelineAllocators();
    void _CreateShaderModuleAllocator();
    void _DestroyShaderModuleAllocator();
    // Caller serializes this shared cache with Program creation and Device teardown.
    void _GetOrCreateShaderModule(ShaderModule& outModule, const ShaderModuleCreateInfo& inCreateInfo);
	void _CreateSwapchain();
	void _DestroySwapchain() noexcept;
	void _CreateMemoryAllocator();
	void _DestroyMemoryAllocator();
	void _CreateSamplerAllocator();
	void _DestroySamplerAllocator();

public:
	// Borrowed until Device teardown. Getters do not retain resources or
	// synchronize access with Create/Destroy. Copy indices to save a snapshot.
	auto GetVkInstance() const noexcept -> VkInstance { return m_core.instance.instance; }
	auto GetVkSurface() const noexcept -> VkSurfaceKHR { return m_core.device.surface; }
	auto GetVkPhysicalDevice() const noexcept -> VkPhysicalDevice { return m_core.device.physical_device.physical_device; }
	auto GetVkDevice() const noexcept -> VkDevice { return m_core.device.device; }
	auto GetQueueFamilyIndices() const noexcept -> const QueueFamilyIndices& { return m_core.familyIndices; }

	~MyDevice();

	void Create();
	
	void Destroy();
	
	// Serialize swapchain access, resize callbacks and final generation release.
	// Acquired image pointers are borrowed until replacement or teardown.
	void RecreateSwapchain();
	
	auto GetNextAvailableSwapchainImage(VkSemaphore acquireSemaphore) -> SwapchainImage*;
	void PresentSwapchainImage(const SwapchainImage& inImage);
	
	auto NeedRecreateSwapchain() const -> bool;
	
	// Use GLFW and sample input on the main thread. The window is borrowed
	// until Destroy. Preserve its user pointer and chain the installed callbacks.
	auto GetWindow() const noexcept -> GLFWwindow*;
	auto NeedCloseWindow() const -> bool;
	
	void StartFrame() const;
	
	auto GetSwapchainExtent() const -> VkExtent2D;
	
	auto FindSupportFormat(const std::vector<VkFormat>& candidates, VkImageTiling tilling, VkFormatFeatureFlags features) const -> VkFormat;
	
	auto GetDepthFormat() const -> VkFormat;
	
	auto GetSwapchainFormat() const -> VkFormat;
	
	auto GetUserInput() const -> UserInput;

	void WaitIdle() const;
	
	// Get time, in seconds
	auto GetTime() const -> double;

	auto GetMemoryAllocator() -> MemoryAllocator*;

	// Synchronous creation and publication are internally serialized by a dedicated
	// render-target cache mutex. Inputs must remain stable; RenderPassDesc must be
	// finalized. Returned handles borrow Device-owned native objects until teardown.
	// Framebuffer attachments remain caller-owned through all native uses. Device
	// teardown still requires exclusive access and completed GPU work.
	auto GetOrCreateRenderPass(const RenderPassDesc& inDescription) -> VkRenderPass;
	auto GetOrCreateFramebuffer(const RenderPassDesc& inRenderPass, const FramebufferDesc& inDescription) -> VkFramebuffer;

	// Caller excludes concurrent access to this device's descriptor layout cache,
	// including cache destruction. Wrapper value operations do not access it.
	// The target must be empty; success publishes its handle and binding snapshot.
	void GetOrCreateDescriptorSetLayout(DescriptorSetLayout& outLayout,
		const DescriptorSetLayoutCreateInfo& inCreateInfo);

	// Caller serializes this device's pipeline-layout cache and, when used,
	// descriptor-layout cache with all other accesses, including teardown.
	// Requires finalized input and an empty target; publishes only on success.
	void GetOrCreatePipelineLayout(PipelineLayout& outLayout,
		const PipelineLayoutCreateInfo& inCreateInfo);

	// Synchronous creation; requires finalized input, an empty target and live
	// Device/allocators. Failure leaves the target unchanged and retryable.
	// Caller coordinates the shader-module cache, both layout caches, the compute
	// pipeline cache and supplied VkPipelineCache with every other access, including teardown.
	// Program destruction calls DestroyPipeline, which also searches the graphics
	// cache (and the ray tracing cache if preceding searches miss). Coordinate
	// those accesses too. No internal locking or automatic GPU synchronization.
	void CreateComputeShaderProgram(ComputeShaderProgram& outProgram,
		const ComputeShaderProgramCreateInfo& inCreateInfo);

	// Caller coordinates the shader-module, layout and graphics pipeline caches and all
	// related release paths. The render-target cache has its own internal mutex.
	// DestroyPipeline probes the Graphics, Compute and RayTracing caches.
	// GetVkPipeline mutates program-local state without internal locking and must
	// be serialized with access to that instance. No automatic GPU synchronization.
	void CreateGraphicsShaderProgram(GraphicsShaderProgram& outProgram,
		const GraphicsShaderProgramCreateInfo& inCreateInfo);

	// Caller coordinates the shader-module cache, both layout caches, the ray tracing
	// pipeline cache and supplied VkPipelineCache with all related accesses and teardown.
	// Include Graphics and Compute cache probes during creation: a failure after
	// pipeline acquisition destroys the temporary Program via DestroyPipeline,
	// just like normal Program destruction.
	// An opted-in CLAS pipeline requires the enabled clusterAccelerationStructure feature.
	// No internal locking or GPU wait.
	void CreateRayTracingShaderProgram(RayTracingShaderProgram& outProgram,
		const RayTracingShaderProgramCreateInfo& inCreateInfo);

	// Caller excludes concurrent access to this device's sampler cache, including
	// cache destruction. Borrowed Sampler value operations do not access it.
	void GetOrCreateSampler(Sampler& outSampler, const SamplerCreateInfo& inCreateInfo);

	// Get queue family index by the function,
	// https://github.com/KhronosGroup/Vulkan-Guide/blob/main/chapters/queues.adoc
	auto GetQueueFamilyIndexOfType(QueueFamilyType inType) const -> uint32_t;

	// Borrowed native queue. Callers of raw Vulkan queue functions must externally
	// exclude conflicting RHI access, including submission, present and WaitIdle.
	auto GetQueueOfType(QueueFamilyType inType) const -> VkQueue;

	auto GetQueueByQueueFamilyIndex(uint32_t inQueueFamilyIndex) const -> VkQueue;

	// Get queue family index by VkCommandPool handle

	// Return if the loaded pipeline cache is valid
	auto IsPipelineCacheValid(const VkPipelineCacheHeaderVersionOne& inCacheHeader) const -> bool;

	void GetPhysicalDeviceRayTracingProperties(VkPhysicalDeviceRayTracingPipelinePropertiesKHR& outProperties) const;
	auto GetCachedPhysicalDeviceProperties() const -> const VkPhysicalDeviceProperties&;

#pragma region VulkanFunctions
	// Thin wraps for device Vulkan functions
	//---------------------------------------------
	// Create a VkFence, _pCreateInfo is optional, if it's not nullptr, VkFence will be created based on it
	auto CreateVkFence(
		VkFenceCreateFlags inFlags = VK_FENCE_CREATE_SIGNALED_BIT, 
		const void* inNextPtr = nullptr, 
		const VkAllocationCallbacks* inCallbacks = nullptr) -> VkFence;

	// Destroy _fence on device, set it to VK_NULL_HANDLE
	void DestroyVkFence(VkFence& _fence);

	// Create a VkSemaphore, _pCreateInfo is optional, if it's not nullptr, VkSemaphore will be created based on it
	auto CreateVkSemaphore(const VkSemaphoreCreateInfo* _pCreateInfo = nullptr) -> VkSemaphore;

	// Destroy _semaphore on device, set it to VK_NULL_HANDLE
	void DestroyVkSemaphore(VkSemaphore& _semaphore);

	// Allocate VkCommandBuffer
	auto AllocateCommandBuffer(
		VkCommandPool inCommandPool, 
		VkCommandBufferLevel inBufferLevel = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		const void* inNextPtr = nullptr) -> VkCommandBuffer;

	void FreeCommandBuffer(VkCommandPool inCommandPool, VkCommandBuffer inCommandBuffer);

	auto CreateDescriptorSetLayout(
		const VkDescriptorSetLayoutCreateInfo& inCreateInfo, 
		const VkAllocationCallbacks* inCallbacks = nullptr) -> VkDescriptorSetLayout;

	void DestroyDescriptorSetLayout(
		VkDescriptorSetLayout inDescriptorSetLayout,
		const VkAllocationCallbacks* inCallbacks = nullptr);

	auto CreateDescriptorPool(
		const VkDescriptorPoolCreateInfo& inCreateInfo,
		const VkAllocationCallbacks* inCallbacks = nullptr) -> VkDescriptorPool;
	
	auto CreateDescriptorPool(
		const VkDescriptorPoolCreateInfo& inCreateInfo,
		VkResult& outResult,
		const VkAllocationCallbacks* inCallbacks = nullptr) -> VkDescriptorPool;

	void DestroyDescriptorPool(
		VkDescriptorPool inPoolToDestroy, 
		const VkAllocationCallbacks* pCallbacks = nullptr);

	auto AllocateDescriptorSet(
		VkDescriptorSetLayout inLayout,
		VkDescriptorPool inPool,
		const void* inNextPtr = nullptr) -> VkDescriptorSet;
	
	auto AllocateDescriptorSet(
		VkDescriptorSetLayout inLayout,
		VkDescriptorPool inPool,
		VkResult& outResult,
		const void* inNextPtr = nullptr) -> VkDescriptorSet;

	auto ResetDescriptorPool(VkDescriptorPool inDescriptorPool, VkDescriptorPoolResetFlags inFlags = 0) -> VkResult;
	auto FreeDescriptorSet(VkDescriptorPool inPool, VkDescriptorSet inSet) -> VkResult;

	// https://docs.vulkan.org/refpages/latest/refpages/source/vkUpdateDescriptorSets.html
	void UpdateDescriptorSets(
		const std::vector<VkWriteDescriptorSet>& inWriteUpdates, 
		const std::vector<VkCopyDescriptorSet>& inCopyUpdates);
	
	void UpdateDescriptorSets(
		const std::vector<VkWriteDescriptorSet>& inWriteUpdates);
	
	void UpdateDescriptorSets(
		const std::vector<VkCopyDescriptorSet>& inCopyUpdates);

	// https://docs.vulkan.org/refpages/latest/refpages/source/vkCreatePipelineCache.html
	auto CreatePipelineCache(
		const VkPipelineCacheCreateInfo& inCreateInfo,
		const VkAllocationCallbacks* pCallbacks = nullptr) -> VkPipelineCache;
	auto CreatePipelineCache(
		const VkPipelineCacheCreateInfo& inCreateInfo,
		VkResult& outResult,
		const VkAllocationCallbacks* pCallbacks = nullptr) -> VkPipelineCache;

	void DestroyPipelineCache(VkPipelineCache inPipelineCache, const VkAllocationCallbacks* pCallback = nullptr);

	auto GetPipelineCacheData(VkPipelineCache inPipelineCache, std::vector<char>& outCacheData) -> VkResult;

	// Synchronous. Callers serialize access to the supplied VkPipelineCache and,
	// with null allocation callbacks, the Device graphics pipeline cache, including
	// DestroyPipeline lookups and teardown. The latter cache owns the returned handle.
	auto CreateGraphicsPipeline(
		const VkGraphicsPipelineCreateInfo& inCreateInfo,
		VkPipelineCache inCache = VK_NULL_HANDLE,
		const VkAllocationCallbacks* pAllocator = nullptr) -> VkPipeline;

	// Callers serialize access to the supplied VkPipelineCache and, with null
	// callbacks, the Device compute pipeline cache. That cache owns the result.
	auto CreateComputePipeline(
		const VkComputePipelineCreateInfo& inCreateInfo,
		VkPipelineCache inCache = VK_NULL_HANDLE,
		const VkAllocationCallbacks* pAllocator = nullptr) -> VkPipeline;

	// Callers serialize access to the supplied VkPipelineCache and, with null
	// callbacks, the Device ray tracing pipeline cache. That cache owns the result.
	// Use a null deferred operation for synchronous creation.
	auto CreateRayTracingPipeline(
		const VkRayTracingPipelineCreateInfoKHR& inCreateInfo,
		VkPipelineCache inCache = VK_NULL_HANDLE,
		VkDeferredOperationKHR inDeferredOperation = VK_NULL_HANDLE,
		const VkAllocationCallbacks* pAllocator = nullptr) -> VkPipeline;

	// With null callbacks, synchronize probes of the graphics, compute and ray
	// tracing caches (in order until a match) with other accesses and teardown.
	void DestroyPipeline(
		VkPipeline inPipeline,
		const VkAllocationCallbacks* pAllocator = nullptr);

	auto GetRayTracingShaderGroupHandles(
		VkPipeline inPipeline,
		uint32_t inFirstGroup,
		uint32_t inGroupCount,
		size_t inDataSize,
		void* outDataPtr) -> VkResult;

	// VK_SUCCESS: fence signaled, VK_NOT_READY: fence unsignaled
	auto GetFenceStatus(VkFence inFence) -> VkResult;

	auto WaitForFences(
		const std::vector<VkFence>& inFencesToWait, 
		bool inWaitAll = true, 
		uint64_t inTimeout = UINT64_MAX) -> VkResult;

	auto CreateCommandPool(
		const VkCommandPoolCreateInfo& inCreateInfo,
		const VkAllocationCallbacks* pAllocator = nullptr) -> VkCommandPool;

	auto ResetCommandPool(VkCommandPool inCommandPool, VkCommandPoolResetFlags inFlags = 0) -> VkResult;

	void DestroyCommandPool(
		VkCommandPool inCommandPoolToDestroy,
		const VkAllocationCallbacks* pAllocator = nullptr);

	auto CreateBuffer(
		const VkBufferCreateInfo& inCreateInfo,
		const VkAllocationCallbacks* pAllocator = nullptr) -> VkBuffer;

	auto GetBufferDeviceAddress(
		const VkBufferDeviceAddressInfo& inAddrInfo) -> VkDeviceAddress;

	void DestroyBuffer(
		VkBuffer inBufferToDestroy,
		const VkAllocationCallbacks* pAllocator = nullptr);

	auto CreateBufferView(
		const VkBufferViewCreateInfo& inCreateInfo,
		const VkAllocationCallbacks* pAllocator = nullptr) -> VkBufferView;

	void DestroyBufferView(
		VkBufferView inBufferView, 
		const VkAllocationCallbacks* pAllocator = nullptr);

	auto CreateImage(
		const VkImageCreateInfo& inCreateInfo,
		const VkAllocationCallbacks* pAllocator = nullptr) -> VkImage;

	void DestroyImage(
		VkImage image,
		const VkAllocationCallbacks* pAllocator = nullptr);

	auto CreateImageView(
		const VkImageViewCreateInfo& inCreateInfo,
		const VkAllocationCallbacks* pAllocator = nullptr) -> VkImageView;

	void DestroyImageView(
		VkImageView inView, 
		const VkAllocationCallbacks* pAllocator = nullptr);

	void GetAccelerationStructureBuildSizes(
		VkAccelerationStructureBuildTypeKHR inBuildType, 
		const VkAccelerationStructureBuildGeometryInfoKHR& inBuildInfo,
		const std::vector<uint32_t>& inMaxPrimitiveCounts,
		VkAccelerationStructureBuildSizesInfoKHR& outSizeInfo);

	auto CreateAccelerationStructure(
		const VkAccelerationStructureCreateInfoKHR& inCreateInfo,
		const VkAllocationCallbacks* pAllocator = nullptr) -> VkAccelerationStructureKHR;

	auto GetAccelerationStructureDeviceAddress(const VkAccelerationStructureDeviceAddressInfoKHR& inInfo) -> VkDeviceAddress;

	//---------------------------------------------
#pragma endregion

public:
	static auto GetInstance() -> MyDevice&;
	
	static void OnFramebufferResized(GLFWwindow* _pWindow, int width, int height);
	
	static void CursorPosCallBack(GLFWwindow* _pWindow, double _xPos, double _yPos);

	// do this or use static std::unique_ptr<MyDevice> instance{ new MyDevice() };
	friend std::unique_ptr<MyDevice> std::make_unique<MyDevice>();
};
