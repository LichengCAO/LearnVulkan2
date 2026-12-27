#include "common.h"
#include "my_vulkan/device.h"
#include "device_core_test_probe.h"
#include "my_vulkan/command/command_buffer.h"
#include "my_vulkan/render_context/device_context.h"
#include "my_vulkan/render_context/private/frame_slot.h"
#include "my_vulkan/pipeline/render_pass_desc.h"
#include "my_vulkan/pipeline/framebuffer_desc.h"
#include "my_vulkan/allocator/private/render_target_cache.h"
#include "my_vulkan/resource/private/image_storage.h"
#if MY_VULKAN_ENABLE_RENDER_GRAPH
#include "clas_buffer_test_fixture.h"
#include "utility/render_graph/render_graph_instance.h"
#include <chrono>
#include <iostream>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <variant>
#endif

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <set>
#include <string_view>
#include <utility>
#if defined(_MSC_VER) && defined(_DEBUG)
#include <crtdbg.h>

namespace
{
thread_local bool failNextAllocation = false;
auto __cdecl FailPublication(int type, void*, size_t, int block, long, const unsigned char*, int) -> int
{
    if (type == _HOOK_ALLOC && block != _CRT_BLOCK && std::exchange(failNextAllocation, false))
        return 0;
    return 1;
}
struct PublicationFailureScope
{
    _CRT_ALLOC_HOOK previous = _CrtSetAllocHook(FailPublication);
    ~PublicationFailureScope()
    {
        failNextAllocation = false;
        _CrtSetAllocHook(previous);
    }
};
}
#endif

struct ResourceSubmissionTestProbe
{
    struct HookState
    {
        int* destroyed = nullptr;
        bool expectAlive = true;
        VkResult nextSubmit = VK_SUCCESS;
        VkResult nextWait = VK_SUCCESS;
        VkResult nextReset = VK_SUCCESS;
        bool failPublication = false;
        uintptr_t nextFence = 100;
        uintptr_t nextSemaphore = 200;
        size_t destroyedFences = 0;
        size_t destroyedSemaphores = 0;
        size_t waitCount = 0;
        size_t submitCount = 0;
        size_t failAtSubmitCount = 0;
        size_t statusCount = 0;
        size_t resetCount = 0;
        std::vector<VkCommandBuffer> lastCommands;
        std::vector<VkSemaphore> lastWaits, lastSignals;
        std::set<VkFence> signaled;
        size_t idleCount = 0;
        VkSemaphore producerSignal = VK_NULL_HANDLE;
        VkSemaphore consumerWait = VK_NULL_HANDLE;
        VkPipelineStageFlags2 waitStage = 0;
    };

    inline static HookState* activeHooks = nullptr;
    inline static size_t renderPassPreparationCalls = 0;

#if MY_VULKAN_ENABLE_RENDER_GRAPH
    static constexpr uint32_t GRAPHICS_FAMILY = 3u;
    static constexpr uint32_t COMPUTE_FAMILY = 7u;

    struct GraphSubmissionTrace
    {
        struct RenderPassBegin
        {
            VkFramebuffer framebuffer;
            VkExtent2D extent;
            float clearRed;
        };

        enum class RenderPassBoundary { NextSubpass, End };

        using Command = std::variant<std::string_view, VkBufferMemoryBarrier, VkImageMemoryBarrier,
            RenderPassBegin, RenderPassBoundary>;

        struct Event
        {
            Command command;
            VkPipelineStageFlags srcStage = 0;
            VkPipelineStageFlags dstStage = 0;
            size_t submit = 0;
            VkCommandBuffer buffer = VK_NULL_HANDLE;
        };

        struct Submit
        {
            VkQueue queue;
            std::vector<VkSemaphoreSubmitInfo> waits, signals;
        };

        std::mutex mutex;
        std::unordered_map<VkCommandBuffer, std::vector<Event>> recordings;
        std::vector<Event> events;
        std::vector<Submit> submits;

        void Record(VkCommandBuffer inBuffer, Event inEvent)
        {
            std::lock_guard lock(mutex);
            recordings[inBuffer].push_back(std::move(inEvent));
        }

        void AppendSubmission(VkQueue inQueue, const VkSubmitInfo2& inSubmit)
        {
            std::lock_guard lock(mutex);
            for (uint32_t i = 0; i < inSubmit.commandBufferInfoCount; ++i)
            {
                const VkCommandBuffer buffer = inSubmit.pCommandBufferInfos[i].commandBuffer;
                const auto recording = recordings.extract(buffer);
                CHECK_TRUE(!recording.empty(), "Every submitted test command buffer must have captured commands!");
                for (Event event : recording.mapped())
                {
                    event.submit = submits.size();
                    event.buffer = buffer;
                    events.push_back(std::move(event));
                }
            }
            Submit submit{inQueue};
            for (uint32_t i = 0; i < inSubmit.waitSemaphoreInfoCount; ++i)
                submit.waits.push_back(inSubmit.pWaitSemaphoreInfos[i]);
            for (uint32_t i = 0; i < inSubmit.signalSemaphoreInfoCount; ++i)
                submit.signals.push_back(inSubmit.pSignalSemaphoreInfos[i]);
            submits.push_back(std::move(submit));
        }

        auto FindPass(std::string_view inPass) const -> size_t
        {
            for (size_t i = 0; i < events.size(); ++i)
            {
                if (const auto* name = std::get_if<std::string_view>(&events[i].command); name && *name == inPass)
                    return i;
            }
            throw std::runtime_error("Expected a recorded graph pass: " + std::string(inPass));
        }

        auto WaitStages(size_t inProducer, size_t inConsumer) const -> VkPipelineStageFlags2
        {
            VkPipelineStageFlags2 stages = 0;
            for (const auto& wait : submits.at(inConsumer).waits)
            {
                for (const auto& signal : submits.at(inProducer).signals)
                {
                    if (wait.semaphore == signal.semaphore)
                        stages |= wait.stageMask;
                }
            }
            return stages;
        }
    };

    inline static GraphSubmissionTrace* graphTrace = nullptr;

    static VKAPI_ATTR void VKAPI_CALL _CaptureGraphBarrier(VkCommandBuffer inBuffer,
        VkPipelineStageFlags inSrcStage, VkPipelineStageFlags inDstStage, VkDependencyFlags,
        uint32_t, const VkMemoryBarrier*, uint32_t inBufferCount, const VkBufferMemoryBarrier* inBuffers,
        uint32_t inImageCount, const VkImageMemoryBarrier* inImages)
    {
        for (uint32_t i = 0; i < inBufferCount; ++i)
            graphTrace->Record(inBuffer, {inBuffers[i], inSrcStage, inDstStage});
        for (uint32_t i = 0; i < inImageCount; ++i)
            graphTrace->Record(inBuffer, {inImages[i], inSrcStage, inDstStage});
    }

    struct GraphTraceScope
    {
        GraphSubmissionTrace trace;
        PFN_vkCmdPipelineBarrier barrier = std::exchange(vkCmdPipelineBarrier, _CaptureGraphBarrier);

        GraphTraceScope() { graphTrace = &trace; }
        ~GraphTraceScope()
        {
            graphTrace = nullptr;
            vkCmdPipelineBarrier = barrier;
        }
    };
#endif

    struct PreparationStop final : std::runtime_error
    {
        PreparationStop() : std::runtime_error("Stop before native render-pass allocation") {}
    };

    static auto VKAPI_PTR _StopRenderPassPreparation(VkDevice inDevice,
        const VkRenderPassCreateInfo* inInfo, const VkAllocationCallbacks*, VkRenderPass*) -> VkResult
    {
        CHECK_TRUE(inDevice == reinterpret_cast<VkDevice>(uintptr_t(1)) &&
            inInfo->attachmentCount == 1 && inInfo->subpassCount == 1,
            "Frame recording must prepare the queued rendering description on the active Device!");
        ++renderPassPreparationCalls;
        throw PreparationStop{};
    }

    struct RenderPreparationScope
    {
        PFN_vkCreateRenderPass createRenderPass = vkCreateRenderPass;
        std::unique_ptr<VulkanDetail::RenderTargetCache> cache;

        explicit RenderPreparationScope(PFN_vkCreateRenderPass inCreate = _StopRenderPassPreparation)
        {
            auto& instance = MyDevice::GetInstance();
            cache = std::move(instance.m_uptrRenderTargetCache);
            instance.m_uptrRenderTargetCache = std::make_unique<VulkanDetail::RenderTargetCache>();
            instance.m_uptrRenderTargetCache->Create(instance.GetVkDevice());
            renderPassPreparationCalls = 0;
            vkCreateRenderPass = inCreate;
        }
        RenderPreparationScope(const RenderPreparationScope&) = delete;
        auto operator=(const RenderPreparationScope&) -> RenderPreparationScope& = delete;
        ~RenderPreparationScope()
        {
            auto& instance = MyDevice::GetInstance();
            instance.m_uptrRenderTargetCache.reset();
            instance.m_uptrRenderTargetCache = std::move(cache);
            vkCreateRenderPass = createRenderPass;
        }
    };

#if MY_VULKAN_ENABLE_RENDER_GRAPH
    struct GraphRenderingScope
    {
        static auto VKAPI_PTR _CreateRenderPass(VkDevice, const VkRenderPassCreateInfo*,
            const VkAllocationCallbacks*, VkRenderPass* outPass) -> VkResult
        {
            static uintptr_t next = 600;
            *outPass = reinterpret_cast<VkRenderPass>(++next);
            return VK_SUCCESS;
        }

        static auto VKAPI_PTR _CreateFramebuffer(VkDevice, const VkFramebufferCreateInfo*,
            const VkAllocationCallbacks*, VkFramebuffer* outFramebuffer) -> VkResult
        {
            static uintptr_t next = 700;
            *outFramebuffer = reinterpret_cast<VkFramebuffer>(++next);
            return VK_SUCCESS;
        }

        static void VKAPI_PTR _BeginRenderPass(VkCommandBuffer inBuffer,
            const VkRenderPassBeginInfo* inInfo, VkSubpassContents)
        {
            CHECK_TRUE(inInfo->clearValueCount == 1, "Each traced managed pass must clear one color attachment!");
            graphTrace->Record(inBuffer, {GraphSubmissionTrace::RenderPassBegin{
                inInfo->framebuffer, inInfo->renderArea.extent, inInfo->pClearValues[0].color.float32[0]}});
        }

        static void VKAPI_PTR _DestroyFramebuffer(VkDevice, VkFramebuffer, const VkAllocationCallbacks*) {}
        static void VKAPI_PTR _DestroyRenderPass(VkDevice, VkRenderPass, const VkAllocationCallbacks*) {}
        static void VKAPI_PTR _NextSubpass(VkCommandBuffer inBuffer, VkSubpassContents)
        {
            graphTrace->Record(inBuffer, {GraphSubmissionTrace::RenderPassBoundary::NextSubpass});
        }

        static void VKAPI_PTR _EndRenderPass(VkCommandBuffer inBuffer)
        {
            graphTrace->Record(inBuffer, {GraphSubmissionTrace::RenderPassBoundary::End});
        }

        PFN_vkCreateFramebuffer createFramebuffer = std::exchange(vkCreateFramebuffer, _CreateFramebuffer);
        PFN_vkDestroyFramebuffer destroyFramebuffer = std::exchange(vkDestroyFramebuffer, _DestroyFramebuffer);
        PFN_vkDestroyRenderPass destroyRenderPass = std::exchange(vkDestroyRenderPass, _DestroyRenderPass);
        PFN_vkCmdBeginRenderPass begin = std::exchange(vkCmdBeginRenderPass, _BeginRenderPass);
        PFN_vkCmdNextSubpass next = std::exchange(vkCmdNextSubpass, _NextSubpass);
        PFN_vkCmdEndRenderPass end = std::exchange(vkCmdEndRenderPass, _EndRenderPass);
        std::optional<RenderPreparationScope> cache{std::in_place, _CreateRenderPass};

        ~GraphRenderingScope()
        {
            cache.reset();
            vkCmdEndRenderPass = end;
            vkCmdNextSubpass = next;
            vkCmdBeginRenderPass = begin;
            vkDestroyRenderPass = destroyRenderPass;
            vkDestroyFramebuffer = destroyFramebuffer;
            vkCreateFramebuffer = createFramebuffer;
        }
    };
#endif

    static void _CheckAlive()
    {
        if (activeHooks->expectAlive)
            CHECK_TRUE(*activeHooks->destroyed == 0, "Resource was released before native GPU completion!");
    }

    static VKAPI_ATTR auto VKAPI_CALL _CreateFence(VkDevice, const VkFenceCreateInfo*,
        const VkAllocationCallbacks*, VkFence* outFence) -> VkResult
    {
        *outFence = reinterpret_cast<VkFence>(++activeHooks->nextFence);
#if defined(_MSC_VER) && defined(_DEBUG)
        failNextAllocation = activeHooks->failPublication;
#endif
        return VK_SUCCESS;
    }

    static VKAPI_ATTR auto VKAPI_CALL _ResetFences(VkDevice, uint32_t inCount,
        const VkFence* inFences) -> VkResult
    {
        ++activeHooks->resetCount;
        if (const auto result = std::exchange(activeHooks->nextReset, VK_SUCCESS); result != VK_SUCCESS)
            return result;
        for (uint32_t index = 0; index < inCount; ++index)
            activeHooks->signaled.erase(inFences[index]);
        return VK_SUCCESS;
    }

    static VKAPI_ATTR void VKAPI_CALL _DestroyFence(VkDevice, VkFence, const VkAllocationCallbacks*)
    {
        ++activeHooks->destroyedFences;
    }

    static VKAPI_ATTR auto VKAPI_CALL _QueueSubmit([[maybe_unused]] VkQueue inQueue, uint32_t inCount,
        const VkSubmitInfo2* inSubmits, VkFence) -> VkResult
    {
        _CheckAlive();
        CHECK_TRUE(inCount == 1 && inSubmits != nullptr, "Expected one native queue submission!");
        activeHooks->lastCommands.clear();
        for (uint32_t index = 0; index < inSubmits->commandBufferInfoCount; ++index)
            activeHooks->lastCommands.push_back(inSubmits->pCommandBufferInfos[index].commandBuffer);
        activeHooks->lastWaits.clear();
        activeHooks->lastSignals.clear();
        for (uint32_t index = 0; index < inSubmits->waitSemaphoreInfoCount; ++index)
            activeHooks->lastWaits.push_back(inSubmits->pWaitSemaphoreInfos[index].semaphore);
        for (uint32_t index = 0; index < inSubmits->signalSemaphoreInfoCount; ++index)
            activeHooks->lastSignals.push_back(inSubmits->pSignalSemaphoreInfos[index].semaphore);
#if MY_VULKAN_ENABLE_RENDER_GRAPH
        if (graphTrace)
            graphTrace->AppendSubmission(inQueue, *inSubmits);
#endif
        ++activeHooks->submitCount;
        if (inSubmits->signalSemaphoreInfoCount == 1)
            activeHooks->producerSignal = inSubmits->pSignalSemaphoreInfos->semaphore;
        if (inSubmits->waitSemaphoreInfoCount == 1)
        {
            activeHooks->consumerWait = inSubmits->pWaitSemaphoreInfos->semaphore;
            activeHooks->waitStage = inSubmits->pWaitSemaphoreInfos->stageMask;
        }
        if (activeHooks->submitCount == activeHooks->failAtSubmitCount)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        return std::exchange(activeHooks->nextSubmit, VK_SUCCESS);
    }

    static VKAPI_ATTR auto VKAPI_CALL _WaitForFences(VkDevice, uint32_t inCount,
        const VkFence* inFences, VkBool32, uint64_t inTimeout) -> VkResult
    {
        _CheckAlive();
        ++activeHooks->waitCount;
        if (const VkResult result = std::exchange(activeHooks->nextWait, VK_SUCCESS); result != VK_SUCCESS)
            return result;
        for (uint32_t index = 0; index < inCount; ++index)
        {
            if (inTimeout == 0 && !activeHooks->signaled.contains(inFences[index]))
                return VK_TIMEOUT;
        }
        return VK_SUCCESS;
    }

    static VKAPI_ATTR auto VKAPI_CALL _GetFenceStatus(VkDevice, VkFence fence) -> VkResult
    {
        _CheckAlive();
        if (++activeHooks->statusCount == 1)
            return VK_NOT_READY;
        activeHooks->signaled.insert(fence);
        return VK_SUCCESS;
    }

    static VKAPI_ATTR auto VKAPI_CALL _DeviceWaitIdle(VkDevice) -> VkResult
    {
        ++activeHooks->idleCount;
        return VK_SUCCESS;
    }

    static VKAPI_ATTR auto VKAPI_CALL _CreateSemaphore(VkDevice, const VkSemaphoreCreateInfo*,
        const VkAllocationCallbacks*, VkSemaphore* outSemaphore) -> VkResult
    {
        *outSemaphore = reinterpret_cast<VkSemaphore>(++activeHooks->nextSemaphore);
#if defined(_MSC_VER) && defined(_DEBUG)
        failNextAllocation = activeHooks->failPublication;
#endif
        return VK_SUCCESS;
    }

    static VKAPI_ATTR void VKAPI_CALL _DestroySemaphore(VkDevice, VkSemaphore, const VkAllocationCallbacks*)
    {
        ++activeHooks->destroyedSemaphores;
    }

    static VKAPI_ATTR void VKAPI_CALL _DestroyImage(VkDevice inDevice, VkImage inImage, const VkAllocationCallbacks*)
    {
        CHECK_TRUE(inDevice == reinterpret_cast<VkDevice>(uintptr_t(1)) &&
            inImage == reinterpret_cast<VkImage>(uintptr_t(101)), "Unexpected retained image destruction!");
        ++*activeHooks->destroyed;
    }

    struct HookScope
    {
        HookState state;
        PFN_vkCreateFence createFence = vkCreateFence;
        PFN_vkResetFences resetFences = vkResetFences;
        PFN_vkDestroyFence destroyFence = vkDestroyFence;
        PFN_vkQueueSubmit2 queueSubmit = vkQueueSubmit2;
        PFN_vkWaitForFences waitForFences = vkWaitForFences;
        PFN_vkGetFenceStatus getFenceStatus = vkGetFenceStatus;
        PFN_vkDeviceWaitIdle deviceWaitIdle = vkDeviceWaitIdle;
        PFN_vkDestroyImage destroyImage = vkDestroyImage;
        PFN_vkCreateSemaphore createSemaphore = vkCreateSemaphore;
        PFN_vkDestroySemaphore destroySemaphore = vkDestroySemaphore;
        VkDevice device = VK_NULL_HANDLE;
        std::array<VkQueue, 3> queues{};

        explicit HookScope(int& inDestroyed)
        {
            auto& instance = MyDevice::GetInstance();
            device = instance.GetVkDevice();
            queues = {instance.m_core.graphicsQueue, instance.m_core.computeQueue, instance.m_core.transferQueue};
            DeviceCoreTestProbe::Device(instance) = reinterpret_cast<VkDevice>(uintptr_t(1));
            instance.m_core.graphicsQueue = reinterpret_cast<VkQueue>(uintptr_t(11));
            instance.m_core.computeQueue = reinterpret_cast<VkQueue>(uintptr_t(12));
            instance.m_core.transferQueue = reinterpret_cast<VkQueue>(uintptr_t(13));
            state.destroyed = &inDestroyed;
            activeHooks = &state;
            vkCreateFence = _CreateFence;
            vkResetFences = _ResetFences;
            vkDestroyFence = _DestroyFence;
            vkQueueSubmit2 = _QueueSubmit;
            vkWaitForFences = _WaitForFences;
            vkGetFenceStatus = _GetFenceStatus;
            vkDeviceWaitIdle = _DeviceWaitIdle;
            vkDestroyImage = _DestroyImage;
            vkCreateSemaphore = _CreateSemaphore;
            vkDestroySemaphore = _DestroySemaphore;
        }

        HookScope(const HookScope&) = delete;
        auto operator=(const HookScope&) -> HookScope& = delete;

        ~HookScope()
        {
            auto& instance = MyDevice::GetInstance();
            DeviceCoreTestProbe::Device(instance) = device;
            instance.m_core.graphicsQueue = queues[0];
            instance.m_core.computeQueue = queues[1];
            instance.m_core.transferQueue = queues[2];
            vkCreateFence = createFence;
            vkResetFences = resetFences;
            vkDestroyFence = destroyFence;
            vkQueueSubmit2 = queueSubmit;
            vkWaitForFences = waitForFences;
            vkGetFenceStatus = getFenceStatus;
            vkDeviceWaitIdle = deviceWaitIdle;
            vkDestroyImage = destroyImage;
            vkCreateSemaphore = createSemaphore;
            vkDestroySemaphore = destroySemaphore;
            activeHooks = nullptr;
        }
    };

    static auto _Resource(int& inDestroyed) -> VulkanDetail::ResourceReference
    {
        return MakeIntrusive<VulkanDetail::VulkanHandleResource<uint64_t>>(99,
            [&inDestroyed](uint64_t) { ++inDestroyed; });
    }

    static auto _Buffers(VulkanDetail::ResourceReference inResource) -> std::vector<CommandBuffer>
    {
        // A resource-only buffer exercises the real recording ownership handoff
        // without needing a worker scheduler or an actual Vulkan command pool.
        std::vector<CommandBuffer> buffers(1);
        buffers.front().m_resourceReferences.push_back(std::move(inResource));
        return buffers;
    }

    static auto _ExplicitKeepAliveBuffers(int& inDestroyed, bool inView) -> std::vector<CommandBuffer>
    {
        Image image;
        CHECK_TRUE(activeHooks && activeHooks->destroyed == &inDestroyed,
            "Explicit KeepAlive fixture requires active native lifetime hooks!");
        auto storage = std::make_unique<VulkanDetail::ImageStorage>();
        storage->device = MyDevice::GetInstance().GetVkDevice();
        storage->image = reinterpret_cast<VkImage>(uintptr_t(101));
        storage->ownsNative = true;
        image.m_resource = MakeIntrusive<VulkanDetail::ImageResource>(std::move(storage));
        std::vector<CommandBuffer> buffers(1);
        if (inView)
        {
            ImageView view;
            view.m_resource = MakeIntrusive<VulkanDetail::ImageViewResource>(
                reinterpret_cast<VkImageView>(uintptr_t(102)), nullptr,
                std::vector<VulkanDetail::ResourceReference>{image.m_resource});
            buffers.front().KeepAlive(view);
        }
        else buffers.front().KeepAlive(image);
        return buffers;
    }

    static auto _Context() -> std::unique_ptr<DeviceContext>
    {
        auto context = std::make_unique<DeviceContext>(1);
        // Frame waits below still use real submission-manager code. Suppress its
        // destructor's global device drain, as the test uses an uninitialized device.
        context->m_uptrCommandQueueManager->m_created = false;
        return context;
    }

    struct NativeRecordingScope
    {
        PFN_vkCreateCommandPool create = vkCreateCommandPool;
        PFN_vkDestroyCommandPool destroy = vkDestroyCommandPool;
        PFN_vkResetCommandPool reset = vkResetCommandPool;
        PFN_vkAllocateCommandBuffers allocate = vkAllocateCommandBuffers;
        PFN_vkBeginCommandBuffer begin = vkBeginCommandBuffer;
        PFN_vkEndCommandBuffer end = vkEndCommandBuffer;
        MyDevice::QueueFamilyIndices previous;

        explicit NativeRecordingScope(const MyDevice::QueueFamilyIndices& inFamilies)
            : previous(std::exchange(DeviceCoreTestProbe::Families(), inFamilies))
        {
            vkCreateCommandPool = [](VkDevice, const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*, VkCommandPool* pool)
                { *pool = reinterpret_cast<VkCommandPool>(uintptr_t(7)); return VK_SUCCESS; };
            vkDestroyCommandPool = [](VkDevice, VkCommandPool, const VkAllocationCallbacks*) {};
            vkResetCommandPool = [](VkDevice, VkCommandPool, VkCommandPoolResetFlags) -> VkResult { return VK_SUCCESS; };
            vkAllocateCommandBuffers = [](VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer* buffer) -> VkResult
            {
                static std::atomic<uintptr_t> next = 30;
                *buffer = reinterpret_cast<VkCommandBuffer>(++next);
                return VK_SUCCESS;
            };
            vkBeginCommandBuffer = [](VkCommandBuffer, const VkCommandBufferBeginInfo*) -> VkResult { return VK_SUCCESS; };
            vkEndCommandBuffer = [](VkCommandBuffer) -> VkResult { return VK_SUCCESS; };
            MyTaskScheduler::GetInstance().Create();
        }

        ~NativeRecordingScope()
        {
            MyTaskScheduler::GetInstance().Destroy();
            DeviceCoreTestProbe::Families() = previous;
            vkEndCommandBuffer = end;
            vkBeginCommandBuffer = begin;
            vkAllocateCommandBuffers = allocate;
            vkResetCommandPool = reset;
            vkDestroyCommandPool = destroy;
            vkCreateCommandPool = create;
        }
    };

#if MY_VULKAN_ENABLE_RENDER_GRAPH
    static void _CheckGraphPreflightRejected(RenderGraphInstance& inInstance,
        const RenderGraphInstance::ExecuteInfo& inExecute, const size_t& inPassCalls)
    {
        const size_t passCalls = inPassCalls;
        const size_t submits = activeHooks->submitCount;
        const size_t waits = activeHooks->waitCount;
        const size_t idles = activeHooks->idleCount;
        bool rejected = false;
        try { inInstance.Execute(inExecute); }
        catch (const std::runtime_error&) { rejected = true; }
        CHECK_TRUE(rejected && inPassCalls == passCalls && activeHooks->submitCount == submits &&
            activeHooks->waitCount == waits && activeHooks->idleCount == idles,
            "Graph preflight must reject without entering a pass, submitting commands or waiting!");
    }

    static void RenderGraphPreflightsContextAndFences()
    {
        for (const bool useGraphics : {true, false})
        {
            int destroyed = 0;
            HookScope hooks(destroyed);
            NativeRecordingScope recording({.graphicsFamily = GRAPHICS_FAMILY, .graphicsAndComputeFamily = COMPUTE_FAMILY});
            std::array<VkCommandBuffer, 2> callerCommands{};
            auto context = _Context();
            auto other = _Context();

            RenderGraph graph;
            RenderGraph::ComputePassInfo compute;
            compute.SetNeverCull();
            graph.AddPass("compute", compute);
            if (useGraphics)
            {
                RenderGraph::GraphicsPassInfo graphics;
                graphics.SetNeverCull();
                graph.AddPass("graphics", graphics);
                graph.AddExtraPassDependency("graphics", "compute");
            }
            graph.Build();
            RenderGraphInstance instance(graph.GetBuildResult());
            HostFence graphicsFence, computeFence;
            RenderGraphInstance::ExecuteInfo execute;
            execute.SetDeviceContext(*context);
            execute.SetComputeCompletionFence(computeFence);
            size_t passCalls = 0;
            RenderGraphInstance::PassInfo pass;
            pass.SetProcess([&](RenderGraphInstance::ExecutionContext&) { ++passCalls; });
            execute.SetUpPass("compute", pass);
            if (useGraphics)
            {
                execute.SetGraphicsCompletionFence(graphicsFence);
                execute.SetUpPass("graphics", pass);
            }

            _CheckGraphPreflightRejected(instance, execute, passCalls);
            context->StartFrame();
            const auto commit = [&](QueueFamilyType queue, size_t index)
            {
                std::vector<CommandBuffer> commands(1);
                commands.front().AppendCommand([&, index](VkCommandBuffer inBuffer) { callerCommands[index] = inBuffer; });
                context->CommitCommandsToQueue(queue, std::move(commands));
            };
            const auto submitOriginal = [&](QueueFamilyType queue, size_t index)
            {
                context->SubmitQueue(queue, {});
                CHECK_TRUE(callerCommands[index] != VK_NULL_HANDLE &&
                    hooks.state.lastCommands == std::vector{callerCommands[index]},
                    "Submitting the caller's queue must still submit its original recording!");
            };

            commit(QueueFamilyType::GRAPHICS, 0);
            if (useGraphics)
            {
                _CheckGraphPreflightRejected(instance, execute, passCalls);
                submitOriginal(QueueFamilyType::GRAPHICS, 0);
                commit(QueueFamilyType::COMPUTE, 1);
                _CheckGraphPreflightRejected(instance, execute, passCalls);
                submitOriginal(QueueFamilyType::COMPUTE, 1);

                other->StartFrame();
                other->SubmitQueue(QueueFamilyType::TRANSFER, SubmissionSyncInfo{}.SetFence(graphicsFence));
                _CheckGraphPreflightRejected(instance, execute, passCalls);
                other->Wait(graphicsFence);
                other->EndFrame();

                context->SubmitQueue(QueueFamilyType::TRANSFER, SubmissionSyncInfo{}.SetFence(computeFence));
                _CheckGraphPreflightRejected(instance, execute, passCalls);
                context->Wait(computeFence);
            }

            const size_t expectedSubmits = useGraphics ? 2 : 1;
            const size_t submits = hooks.state.submitCount;
            const size_t waits = hooks.state.waitCount;
            instance.Execute(execute);
            CHECK_TRUE(passCalls == expectedSubmits && hooks.state.submitCount == submits + expectedSubmits &&
                hooks.state.lastCommands.empty() && hooks.state.waitCount == waits && hooks.state.idleCount == 0,
                "Graph retry must submit only its own work on its used roles without waiting!");
            if (useGraphics) context->Wait(graphicsFence);
            else submitOriginal(QueueFamilyType::GRAPHICS, 0);
            context->Wait(computeFence);
            context->EndFrame();
        }
    }

    static void RenderGraphPreflightsExternalBuffersAndDependencies()
    {
        ClasBufferTestFixture::Run([]
        {
            int destroyed = 0;
            HookScope hooks(destroyed);
            NativeRecordingScope recording({.graphicsFamily = GRAPHICS_FAMILY, .graphicsAndComputeFamily = COMPUTE_FAMILY});
            GraphTraceScope trace;

            static constexpr VkDeviceSize requiredSize = 256;
            static constexpr VkBufferUsageFlags declaredUsage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            static constexpr VkBufferUsageFlags usedUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            RenderGraph graph;
            RenderGraph::BufferInfo external;
            external.SetAsExternal(RenderGraph::QueueType::COMPUTE);
            external.SetSize(requiredSize);
            external.AddUsage(declaredUsage);
            graph.AddBuffer("external", external);
            RenderGraph::GraphicsPassInfo producer;
            producer.SetNeverCull();
            graph.AddPass("producer", producer);
            RenderGraph::ComputePassInfo consumer;
            consumer.SetNeverCull();
            consumer.AddDescriptorStorageBuffer("external", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                RenderGraph::AccessMode::Read);
            graph.AddPass("consumer", consumer);
            graph.AddExtraPassDependency("producer", "consumer");
            graph.Build();

            Buffer uncreated, valid;
            valid.Create(BufferCreateInfo{}.SetBufferSize(requiredSize * 2).SetBufferUsage(declaredUsage | usedUsage));
            auto context = _Context();
            auto other = _Context();
            context->StartFrame();
            other->StartFrame();
            RenderGraphInstance instance(graph.GetBuildResult());
            HostFence graphicsFence, computeFence;
            RenderGraphInstance::ExecuteInfo execute;
            execute.SetDeviceContext(*context);
            execute.SetGraphicsCompletionFence(graphicsFence);
            execute.SetComputeCompletionFence(computeFence);
            size_t passCalls = 0;
            RenderGraphInstance::PassInfo pass;
            pass.SetProcess([&](RenderGraphInstance::ExecutionContext&) { ++passCalls; });
            execute.SetUpPass("producer", pass);
            execute.SetUpPass("consumer", pass);

            const auto bind = [&](Buffer& inBuffer, QueueDependency* inAcquire = nullptr, QueueDependency* inRelease = nullptr)
            {
                auto bound = execute;
                bound.SetUpExternalBuffer("external", {.pBuffer = &inBuffer,
                    .pAcquireDependency = inAcquire, .pReleaseDependency = inRelease});
                return bound;
            };
            _CheckGraphPreflightRejected(instance, bind(uncreated), passCalls);
            for (const auto [size, usage] : {std::pair{requiredSize, declaredUsage},
                std::pair{requiredSize, usedUsage}, std::pair{requiredSize / 2, declaredUsage | usedUsage}})
            {
                Buffer invalid;
                invalid.Create(BufferCreateInfo{}.SetBufferSize(size).SetBufferUsage(usage));
                _CheckGraphPreflightRejected(instance, bind(invalid), passCalls);
            }

            QueueDependency dependency;
            const auto acquire = bind(valid, &dependency);
            _CheckGraphPreflightRejected(instance, acquire, passCalls);
            other->SubmitQueue(QueueFamilyType::TRANSFER, SubmissionSyncInfo{}.AddSignalQueueDependency(dependency));
            const auto foreignSignal = hooks.state.lastSignals;
            _CheckGraphPreflightRejected(instance, acquire, passCalls);
            other->SubmitQueue(QueueFamilyType::TRANSFER, SubmissionSyncInfo{}.AddWaitQueueDependency(dependency));
            CHECK_TRUE(foreignSignal.size() == 1 && hooks.state.lastWaits == foreignSignal,
                "The foreign context must still be able to consume its own external signal!");

            context->SubmitQueue(QueueFamilyType::TRANSFER, SubmissionSyncInfo{}.AddSignalQueueDependency(dependency));
            const auto originalSignal = hooks.state.producerSignal;
            _CheckGraphPreflightRejected(instance, bind(valid, nullptr, &dependency), passCalls);
            const size_t submits = hooks.state.submitCount;
            instance.Execute(bind(valid, &dependency, &dependency));
            const bool waitedAndSignaled = std::ranges::find(hooks.state.lastWaits, originalSignal) != hooks.state.lastWaits.end() &&
                hooks.state.lastSignals.size() == 1 && hooks.state.lastSignals.front() != originalSignal;
            const auto graphSignal = hooks.state.lastSignals;
            context->SubmitQueue(QueueFamilyType::TRANSFER, SubmissionSyncInfo{}.AddWaitQueueDependency(dependency));
            CHECK_TRUE(passCalls == 2 && hooks.state.submitCount == submits + 3 && waitedAndSignaled &&
                hooks.state.lastWaits == graphSignal && hooks.state.waitCount == 0 && hooks.state.idleCount == 0,
                "Graph retry must consume and replace the same-context signal without waiting for the GPU!");
            context->Wait(graphicsFence);
            context->Wait(computeFence);
            context->EndFrame();
            other->EndFrame();
        });
    }

    static void RenderGraphUsesCallerContext(size_t inFailAtSubmit = 0)
    {
        RenderGraph graph;
        RenderGraph::BufferInfo unusedBuffer;
        unusedBuffer.SetAsExternal(RenderGraph::QueueType::COMPUTE);
        graph.AddBuffer("unused_buffer", unusedBuffer);
        RenderGraph::ImageInfo unusedImage;
        unusedImage.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
        graph.AddImage("unused_image", unusedImage);

        RenderGraph::GraphicsPassInfo producer;
        RenderGraph::ComputePassInfo consumer;
        producer.SetNeverCull();
        consumer.SetNeverCull();
        graph.AddPass("producer", producer);
        graph.AddPass("consumer", consumer);
        graph.AddExtraPassDependency("producer", "consumer");
        graph.Build();

        // No commands are recorded. The two submissions exercise synchronization
        // and caller-owned fences without a scheduler, command pool or GPU.
        int destroyed = 0;
        HookScope hooks(destroyed);
        auto context = _Context();
        context->StartFrame();
        RenderGraphInstance instance(graph.GetBuildResult());
        HostFence graphicsFence, computeFence;
        RenderGraphInstance::ExecuteInfo execute;
        execute.SetDeviceContext(*context);
        execute.SetGraphicsCompletionFence(graphicsFence);
        execute.SetComputeCompletionFence(computeFence);
        RenderGraphInstance::PassInfo pass;
        bool failBeforeSubmit = inFailAtSubmit == 0;
        pass.SetProcess([&](RenderGraphInstance::ExecutionContext&)
        {
            if (failBeforeSubmit) throw std::runtime_error("Graph pass preparation failed");
        });
        execute.SetUpPass("producer", pass);
        pass.SetProcess([](RenderGraphInstance::ExecutionContext&) {});
        execute.SetUpPass("consumer", pass);

        if (inFailAtSubmit != 0)
        {
            hooks.state.failAtSubmitCount = inFailAtSubmit;
            const auto previousHandler = std::set_terminate([]
            {
                const auto error = std::current_exception();
                if (error && activeHooks->submitCount == activeHooks->failAtSubmitCount &&
                    activeHooks->idleCount == 0 && activeHooks->waitCount == 0)
                {
                    try { std::rethrow_exception(error); }
                    catch (const std::runtime_error& failure)
                    {
                        if (std::string_view(failure.what()) == "Failed to submit command queue!")
                            std::_Exit(EXIT_SUCCESS);
                    }
                    catch (...) {}
                }
                std::_Exit(EXIT_FAILURE);
            });
            try
            {
                instance.Execute(execute);
            }
            catch (...) { std::_Exit(EXIT_FAILURE); }
            std::set_terminate(previousHandler);
            CHECK_TRUE(false, "A graph submission failure must terminate the process!");
        }

        bool rejected = false;
        try { instance.Execute(execute); }
        catch (const std::runtime_error& error)
        {
            rejected = std::string_view(error.what()) == "Graph pass preparation failed";
        }
        CHECK_TRUE(rejected && hooks.state.submitCount == 0,
            "Execution must reach pass preparation with unused imports unbound and propagate its error!");

        failBeforeSubmit = false;
        Buffer unusedBufferBinding;
        Image unusedImageBinding;
        QueueDependency dependency;
        const auto checkUnusedDependency = [&](const RenderGraphInstance::ExecuteInfo& inExecute)
        {
            bool rejectedBeforeSubmit = false;
            try { instance.Execute(inExecute); }
            catch (const std::runtime_error& error)
            {
                rejectedBeforeSubmit = std::string_view(error.what()) ==
                    "External resource dependency requires an active access on its declared queue!";
            }
            CHECK_TRUE(rejectedBeforeSubmit && hooks.state.submitCount == 0,
                "Dependencies for unused imports must fail before any submission!");
        };
        for (const bool acquire : {false, true})
        {
            auto* acquireDependency = acquire ? &dependency : nullptr;
            auto* releaseDependency = acquire ? nullptr : &dependency;
            auto bufferExecute = execute;
            bufferExecute.SetUpExternalBuffer("unused_buffer", { .pBuffer = &unusedBufferBinding,
                .pAcquireDependency = acquireDependency, .pReleaseDependency = releaseDependency });
            checkUnusedDependency(bufferExecute);
            auto imageExecute = execute;
            imageExecute.SetUpExternalImage("unused_image", { .pImage = &unusedImageBinding,
                .pAcquireDependency = acquireDependency, .pReleaseDependency = releaseDependency });
            checkUnusedDependency(imageExecute);
        }

        execute.SetUpExternalBuffer("unused_buffer", { .pBuffer = &unusedBufferBinding });
        execute.SetUpExternalImage("unused_image", { .pImage = &unusedImageBinding });
        instance.Execute(execute);
        CHECK_TRUE(hooks.state.submitCount == 2 && hooks.state.waitCount == 0 && hooks.state.idleCount == 0,
            "Graph execution must ignore unused import bindings and submit without waiting for the GPU!");
        CHECK_TRUE(hooks.state.producerSignal != VK_NULL_HANDLE && hooks.state.consumerWait == hooks.state.producerSignal &&
            hooks.state.waitStage == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            "An explicit edge without a resource barrier must wait for all commands!");
        context->Wait(graphicsFence);
        context->Wait(computeFence);
        CHECK_TRUE(hooks.state.waitCount == 2, "Each graph submission must use its caller's completion fence!");
        context->EndFrame();
    }

    static void RenderGraphRefreshesExecutionBindings()
    {
        ClasBufferTestFixture::Run([]
        {
            int destroyed = 0;
            HookScope hooks(destroyed);
            // The allocation fixture owns the destruction hook for these VMA images.
            vkDestroyImage = hooks.destroyImage;
            NativeRecordingScope recording({.graphicsFamily = GRAPHICS_FAMILY, .graphicsAndComputeFamily = COMPUTE_FAMILY});
            GraphTraceScope trace;
            GraphRenderingScope rendering;

            RenderGraph graph;
            RenderGraph::ImageInfo internal;
            internal.CustomizeSize2D(16, 16);
            internal.CustomizeFormat(VK_FORMAT_R8G8B8A8_UNORM);
            graph.AddImage("internal", internal);
            RenderGraph::ImageInfo external;
            external.SetAsExternal(RenderGraph::QueueType::GRAPHICS);
            graph.AddImage("import", external);
            constexpr float defaultRed = 0.25f;
            RenderGraph::AttachmentInfo color;
            color.SetLoadStoreOperations(VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
            color.SetClearColor({{defaultRed, 0.0f, 0.0f, 1.0f}});
            RenderGraph::RenderPassInfo drawInternal, drawExternal;
            drawInternal.AddColorAttachment(0, "internal", color);
            drawExternal.AddColorAttachment(0, "import", color);
            graph.AddPass("draw_internal", drawInternal);
            graph.AddPass("draw_external", drawExternal);
            RenderGraph::ComputePassInfo consume;
            consume.SetNeverCull();
            consume.AddSampledImage("internal", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
            graph.AddPass("consume", consume);
            const auto snapshot = graph.Build();
            const auto importHandle = snapshot->GetImageHandle("import");

            RenderGraphInstance instance(snapshot);
            std::array<Image, 2> imports;
            for (uint32_t index = 0; index < imports.size(); ++index)
            {
                ImageCreateInfo info;
                info.SetUsage(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
                info.CustomizeFormat(VK_FORMAT_R8G8B8A8_UNORM);
                info.CustomizeSize2D(8 + index * 4, 8);
                imports[index].Create(info);
            }

            auto first = _Context();
            auto second = _Context();
            first->StartFrame();
            second->StartFrame();
            std::array<HostFence, 2> graphicsFences, computeFences;
            std::array<QueueDependency, 2> acquires;
            size_t passCalls = 0;
            VkFramebuffer internalFramebuffer = VK_NULL_HANDLE;
            std::array<VkFramebuffer, 2> externalFramebuffers{};
            VkImage internalImage = VK_NULL_HANDLE;

            for (size_t frame = 0; frame < 3; ++frame)
            {
                const size_t index = frame % imports.size();
                DeviceContext& context = index == 0 ? *first : *second;
                Image& image = imports[index];
                const VkImageLayout entering = frame < imports.size() ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL;
                const VkImageLayout leaving = index == 0 ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                const std::string_view callback = index == 0 ? "first context" : "second context";
                RenderGraphInstance::ExecuteInfo execute;
                execute.SetDeviceContext(context);
                execute.SetGraphicsCompletionFence(graphicsFences[index]);
                execute.SetComputeCompletionFence(computeFences[index]);
                if (index != 0) execute.CustomizeIndependentPassGroupRecording(true);

                RenderGraphInstance::PassInfo pass;
                pass.SetProcess([&](RenderGraphInstance::ExecutionContext& inContext)
                {
                    const auto handle = inContext.ResolveImage("internal")->GetVkImage();
                    CHECK_TRUE(handle != VK_NULL_HANDLE && (internalImage == VK_NULL_HANDLE || internalImage == handle),
                        "All executions of this instance must resolve the same internal image!");
                    internalImage = handle;
                    ++passCalls;
                });
                if (index == 0) pass.CustomizeColorClearValue(0, {{0.75f, 0.0f, 0.0f, 1.0f}});
                execute.SetUpPass("draw_internal", pass);
                pass = {};
                pass.SetProcess([&](RenderGraphInstance::ExecutionContext& inContext)
                {
                    CHECK_TRUE(inContext.ResolveImage(importHandle) == &image && inContext.ResolveImage("import") == &image,
                        "The callback must resolve this execution's external image!");
                    ++passCalls;
                });
                execute.SetUpPass("draw_external", pass);
                pass.SetProcess([&, callback](RenderGraphInstance::ExecutionContext& inContext)
                {
                    ++passCalls;
                    inContext.RecordCommands([callback](CommandBuffer& inCommands)
                    {
                        inCommands.AppendCommand([callback](VkCommandBuffer inBuffer)
                            { graphTrace->Record(inBuffer, {callback}); });
                    });
                });
                execute.SetUpPass("consume", pass);

                _CheckGraphPreflightRejected(instance, execute, passCalls);
                RenderGraphInstance::ExternalImageInfo binding{
                    .pImage = &image, .enteringLayout = entering, .leavingLayout = leaving};
                auto invalid = execute;
                auto invalidBinding = binding;
                invalidBinding.leavingStage = VkPipelineStageFlags2{1} << 63;
                invalid.SetUpExternalImage("import", invalidBinding);
                _CheckGraphPreflightRejected(instance, invalid, passCalls);

                context.SubmitQueue(QueueFamilyType::TRANSFER, SubmissionSyncInfo{}.AddSignalQueueDependency(acquires[index]));
                const size_t signalSubmit = trace.trace.submits.size() - 1;
                binding.pAcquireDependency = &acquires[index];
                execute.SetUpExternalImage("import", binding);

                const size_t firstEvent = trace.trace.events.size();
                const size_t waits = hooks.state.waitCount;
                const size_t earlierPassCalls = passCalls;
                try { instance.Execute(execute); }
                catch (...)
                {
                    context.SubmitQueue(QueueFamilyType::TRANSFER, SubmissionSyncInfo{}.AddWaitQueueDependency(acquires[index]));
                    throw;
                }
                const bool submittedWithoutWaiting = hooks.state.waitCount == waits && hooks.state.idleCount == 0;
                const bool usedCompletionFences = graphicsFences[index].HasUnconsumedSubmission() &&
                    computeFences[index].HasUnconsumedSubmission();
                context.Wait(graphicsFences[index]);
                context.Wait(computeFences[index]);
                CHECK_TRUE(passCalls == earlierPassCalls + 3 && submittedWithoutWaiting && usedCompletionFences,
                    "Each successful execute must call its passes once and submit without waiting!");

                size_t graphicsSubmit = SIZE_MAX, computeSubmit = SIZE_MAX;
                size_t internalBegins = 0, externalBegins = 0;
                bool hasEnteringTransition = false, hasLeavingTransition = false, hasInternalAcquire = false;
                for (const auto& event : std::span(trace.trace.events).subspan(firstEvent))
                {
                    if (const auto* begin = std::get_if<GraphSubmissionTrace::RenderPassBegin>(&event.command))
                    {
                        if (begin->extent.width == 16)
                        {
                            ++internalBegins;
                            graphicsSubmit = event.submit;
                            CHECK_TRUE(begin->clearRed == (index == 0 ? 0.75f : defaultRed),
                                "Internal clear values must refresh and restore the default between executions!");
                            CHECK_TRUE(internalFramebuffer == VK_NULL_HANDLE || begin->framebuffer == internalFramebuffer,
                                "The Device cache must reuse the same framebuffer for this internal attachment!");
                            internalFramebuffer = begin->framebuffer;
                        }
                        else
                        {
                            ++externalBegins;
                            CHECK_TRUE(begin->extent.width == image.GetImageInformation().width && begin->extent.height == 8,
                                "The external render area must match this execution's attachment!");
                            externalFramebuffers[index] = begin->framebuffer;
                            CHECK_TRUE(trace.trace.WaitStages(signalSubmit, event.submit) == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                "The imported image must wait for the signal from the selected context!");
                        }
                    }
                    if (const auto* barrier = std::get_if<VkImageMemoryBarrier>(&event.command))
                    {
                        if (barrier->image == image.GetVkImage())
                        {
                            hasEnteringTransition |= barrier->oldLayout == entering && barrier->newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                            hasLeavingTransition |= barrier->oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL && barrier->newLayout == leaving;
                        }
                        if (barrier->image == internalImage)
                        {
                            hasInternalAcquire |= barrier->srcQueueFamilyIndex == GRAPHICS_FAMILY &&
                                barrier->dstQueueFamilyIndex == COMPUTE_FAMILY &&
                                barrier->newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
                                (barrier->dstAccessMask & VK_ACCESS_SHADER_READ_BIT) != 0;
                        }
                    }
                    if (const auto* name = std::get_if<std::string_view>(&event.command); name && *name == callback)
                        computeSubmit = event.submit;
                }
                CHECK_TRUE(internalBegins == 1 && externalBegins == 1 && hasEnteringTransition && hasLeavingTransition,
                    "Each execution must render both passes and record the current import's entry and exit layouts!");
                CHECK_TRUE(hasInternalAcquire && graphicsSubmit != SIZE_MAX && computeSubmit != SIZE_MAX &&
                    trace.trace.WaitStages(graphicsSubmit, computeSubmit) != 0,
                    "The current compute callback must depend on this execution's graphics producer!");
            }

            CHECK_TRUE(externalFramebuffers[0] != VK_NULL_HANDLE && externalFramebuffers[1] != VK_NULL_HANDLE &&
                externalFramebuffers[0] != externalFramebuffers[1],
                "Distinct external attachments must select distinct framebuffers!");
            first->EndFrame();
            second->EndFrame();
        });
    }

    static void RenderGraphResolvesTypedResources()
    {
        ClasBufferTestFixture::Run([]
        {
            int destroyed = 0;
            HookScope hooks(destroyed);
            vkDestroyImage = hooks.destroyImage;
            NativeRecordingScope recording({.graphicsFamily = GRAPHICS_FAMILY, .graphicsAndComputeFamily = COMPUTE_FAMILY});
            GraphTraceScope trace;

            const std::array<std::string, 2> bufferNames{"buffer_a", "buffer_b"};
            const std::array<std::string, 2> imageNames{"image_a", "image_b"};
            const std::array<std::string, 2> passNames{"write_a", "write_b"};
            const auto makeGraph = [&]
            {
                RenderGraph graph;
                RenderGraph::BufferInfo buffer;
                buffer.SetSize(256);
                buffer.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                RenderGraph::ImageInfo image;
                image.CustomizeSize2D(8, 8);
                image.CustomizeFormat(VK_FORMAT_R8G8B8A8_UNORM);
                image.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT);
                for (size_t index = 0; index < passNames.size(); ++index)
                {
                    graph.AddBuffer(bufferNames[index], buffer);
                    graph.AddImage(imageNames[index], image);
                    RenderGraph::ComputePassInfo write;
                    write.SetNeverCull();
                    write.AddDescriptorStorageBuffer(bufferNames[index], VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        RenderGraph::AccessMode::Write);
                    write.AddStorageImage(imageNames[index], VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, {},
                        RenderGraph::AccessMode::Write);
                    graph.AddPass(passNames[index], write);
                }
                graph.AddExtraPassDependency(passNames[0], passNames[1]);
                return graph;
            };
            const auto getHandles = [&](const RenderGraph::BuildSnapshot& inSnapshot)
            {
                return std::pair{
                    std::array{inSnapshot->GetBufferHandle(bufferNames[0]), inSnapshot->GetBufferHandle(bufferNames[1])},
                    std::array{inSnapshot->GetImageHandle(imageNames[0]), inSnapshot->GetImageHandle(imageNames[1])}};
            };

            std::optional graph{makeGraph()};
            const auto originalSnapshot = graph->Build();
            const auto originalHandles = getHandles(originalSnapshot);
            RenderGraphInstance original(originalSnapshot);
            graph->EnableResourceAliasing(false);
            const auto rebuiltSnapshot = graph->Build();
            const auto rebuiltHandles = getHandles(rebuiltSnapshot);
            graph.reset();
            CHECK_TRUE(originalHandles == getHandles(originalSnapshot) &&
                originalHandles.first[0] != originalHandles.first[1] && originalHandles.second[0] != originalHandles.second[1],
                "Repeated lookup must identify the same logical resource and aliases must have distinct handles!");

            auto foreignSnapshot = makeGraph().Build();
            const std::weak_ptr<const RenderGraph::BuildResult> foreignObserver = foreignSnapshot;
            const auto foreignHandles = getHandles(foreignSnapshot);

            RenderGraphInstance peer(originalSnapshot), rebuilt(rebuiltSnapshot);
            const auto expectRejected = [](const auto& inResolve)
            {
                try { inResolve(); }
                catch (const std::runtime_error&) { return; }
                CHECK_TRUE(false, "Resolving a handle from a different build snapshot must fail!");
            };
            std::array contexts{_Context(), _Context(), _Context()};
            std::array<HostFence, 3> fences;
            const auto submit = [&](size_t inFrame, RenderGraphInstance& inInstance, const auto& inHandles,
                const auto& inOtherBuildHandles)
            {
                std::array<std::pair<Buffer*, Image*>, 2> resolved{};
                auto& context = *contexts[inFrame];
                context.StartFrame();
                RenderGraphInstance::ExecuteInfo execute;
                execute.SetDeviceContext(context);
                execute.SetComputeCompletionFence(fences[inFrame]);
                for (size_t index = 0; index < passNames.size(); ++index)
                {
                    RenderGraphInstance::PassInfo pass;
                    pass.SetProcess([&, index](RenderGraphInstance::ExecutionContext& inContext)
                    {
                        auto* buffer = inContext.ResolveBuffer(inHandles.first[index]);
                        auto* image = inContext.ResolveImage(inHandles.second[index]);
                        CHECK_TRUE(buffer && image && buffer == inContext.ResolveBuffer(bufferNames[index]) &&
                            image == inContext.ResolveImage(imageNames[index]),
                            "Typed and string lookup must resolve the same live resources!");
                        resolved[index] = {buffer, image};
                        expectRejected([&] { (void)inContext.ResolveBuffer(inOtherBuildHandles.first[index]); });
                        expectRejected([&] { (void)inContext.ResolveImage(inOtherBuildHandles.second[index]); });
                        expectRejected([&] { (void)inContext.ResolveBuffer(foreignHandles.first[index]); });
                        expectRejected([&] { (void)inContext.ResolveImage(foreignHandles.second[index]); });
                        inContext.RecordCommands([](CommandBuffer& inCommands)
                        {
                            inCommands.AppendCommand([](VkCommandBuffer inCommand)
                                { graphTrace->Record(inCommand, {std::string_view{"resolve"}}); });
                        });
                    });
                    execute.SetUpPass(passNames[index], pass);
                }
                inInstance.Execute(execute);
                return resolved;
            };

            const auto firstResult = submit(0, original, originalHandles, rebuiltHandles);
            const auto peerResult = submit(1, peer, originalHandles, rebuiltHandles);
            foreignSnapshot.reset();
            CHECK_TRUE(foreignObserver.expired(), "Typed handles must leave the foreign build snapshot free to expire!");
            const auto rebuiltResult = submit(2, rebuilt, rebuiltHandles, originalHandles);
            for (size_t index = 0; index < contexts.size(); ++index)
            {
                contexts[index]->Wait(fences[index]);
                contexts[index]->EndFrame();
            }
            CHECK_TRUE(firstResult[0].first && firstResult[0].second && firstResult[0] == firstResult[1] &&
                peerResult[0].first && peerResult[0].second && peerResult[0] == peerResult[1],
                "Both instances using the original snapshot must resolve aliased resources after rebuilding the graph!");
            CHECK_TRUE(firstResult[0].first != peerResult[0].first && firstResult[0].second != peerResult[0].second,
                "Instances sharing a snapshot must resolve their own internal buffers and images!");
            CHECK_TRUE(rebuiltResult[0].first && rebuiltResult[0].second && rebuiltResult[1].first && rebuiltResult[1].second &&
                rebuiltResult[0].first != rebuiltResult[1].first && rebuiltResult[0].second != rebuiltResult[1].second,
                "The rebuilt instance must resolve each resource separately when aliasing is disabled!");
        });
    }

    static void RenderGraphRecordsCompletePassGroups()
    {
        ClasBufferTestFixture::Run([]
        {
            int destroyed = 0;
            HookScope hooks(destroyed);
            vkDestroyImage = hooks.destroyImage;
            NativeRecordingScope recording({.graphicsFamily = GRAPHICS_FAMILY, .graphicsAndComputeFamily = COMPUTE_FAMILY});
            GraphTraceScope trace;
            GraphRenderingScope rendering;

            RenderGraph graph;
            RenderGraph::ImageInfo image;
            image.CustomizeSize2D(8, 8);
            image.CustomizeFormat(VK_FORMAT_R8G8B8A8_UNORM);
            graph.AddImage("color", image);
            RenderGraph::AttachmentInfo attachment;
            attachment.SetLoadStoreOperations(VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
            RenderGraph::SubpassInfo first, second;
            first.AddColorAttachment(0, "color", attachment);
            attachment.SetLoadStoreOperations(VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
            second.AddColorAttachment(0, "color", attachment);
            graph.AddPass("first", first);
            graph.AddPass("second", second);
            RenderGraph::GraphicsPassInfo sample;
            sample.AddSampledImage("color", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
            sample.SetNeverCull();
            graph.AddPass("sample", sample);
            graph.Build();

            auto context = _Context();
            RenderGraphInstance instance(graph.GetBuildResult());
            HostFence fence;
            RenderGraphInstance::ExecuteInfo execute;
            execute.SetDeviceContext(*context);
            execute.SetGraphicsCompletionFence(fence);
            std::vector<std::string_view> preparedPasses;
            const auto contextThread = std::this_thread::get_id();
            for (const std::string_view name : {"first", "second", "sample"})
            {
                RenderGraphInstance::PassInfo pass;
                pass.SetProcess([&, name](RenderGraphInstance::ExecutionContext& inContext)
                {
                    CHECK_TRUE(std::this_thread::get_id() == contextThread, "Pass preparation must run on the context thread!");
                    preparedPasses.push_back(name);
                    inContext.RecordCommands([name](CommandBuffer& inCommands)
                    {
                        inCommands.AppendCommand([name](VkCommandBuffer inBuffer) { graphTrace->Record(inBuffer, {name}); });
                    });
                });
                execute.SetUpPass(std::string(name), pass);
            }

            constexpr std::array<std::string_view, 3> expectedPasses{"first", "second", "sample"};
            using Boundary = GraphSubmissionTrace::RenderPassBoundary;
            for (const auto option : {std::optional<bool>{}, std::optional<bool>{true}, std::optional<bool>{false}})
            {
                if (option) execute.CustomizeIndependentPassGroupRecording(*option);
                trace.trace.events.clear();
                trace.trace.submits.clear();
                preparedPasses.clear();
                context->StartFrame();
                const size_t waitsBeforeExecute = hooks.state.waitCount;
                instance.Execute(execute);
                CHECK_TRUE(std::ranges::equal(preparedPasses, expectedPasses), "Pass preparation must preserve graph order!");
                CHECK_TRUE(hooks.state.waitCount == waitsBeforeExecute && hooks.state.idleCount == 0,
                    "Graph execution must not wait for native completion!");
                CHECK_TRUE(trace.trace.submits.size() == 1 && hooks.state.lastCommands.size() == (option.value_or(false) ? 2 : 1),
                    "Independent groups must use separate primaries in the same native submission!");

                const auto firstIndex = trace.trace.FindPass("first");
                const auto secondIndex = trace.trace.FindPass("second");
                const auto sampleIndex = trace.trace.FindPass("sample");
                const auto& events = trace.trace.events;
                CHECK_TRUE(firstIndex > 0 && secondIndex == firstIndex + 2 && secondIndex + 1 < sampleIndex,
                    "The managed pass scope must precede its sampling consumer!");
                CHECK_TRUE(std::holds_alternative<GraphSubmissionTrace::RenderPassBegin>(events.at(firstIndex - 1).command) &&
                    std::get<Boundary>(events.at(firstIndex + 1).command) == Boundary::NextSubpass &&
                    std::get<Boundary>(events.at(secondIndex + 1).command) == Boundary::End,
                    "The managed pass must begin, advance and end around its two subpasses!");
                CHECK_TRUE(std::ranges::all_of(std::span(events).subspan(firstIndex - 1, 5), [&](const auto& event)
                    { return event.buffer == hooks.state.lastCommands.front(); }),
                    "All commands in a managed render pass must use the first submitted primary!");
                CHECK_TRUE(events.at(sampleIndex).buffer == hooks.state.lastCommands.back(),
                    "The sampling pass must record to the last submitted primary!");
                const auto beforeSample = std::span(events).subspan(secondIndex + 2, sampleIndex - secondIndex - 2);
                CHECK_TRUE(std::ranges::any_of(beforeSample, [&](const auto& event)
                {
                    const auto* barrier = std::get_if<VkImageMemoryBarrier>(&event.command);
                    return barrier != nullptr && barrier->oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
                        barrier->newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
                        (barrier->dstAccessMask & VK_ACCESS_SHADER_READ_BIT) != 0;
                }), "The sampled-image transition must execute after render-pass end and before its consumer!");
                context->Wait(fence);
                context->EndFrame();
            }
        });
    }

    static void RenderGraphRecordingBenchmark()
    {
        using Clock = std::chrono::steady_clock;
        constexpr size_t groupCount = 8;
        constexpr size_t commandsPerGroup = 16;
        constexpr size_t warmupSamples = 8;
        constexpr size_t timedSamples = 41;
        struct alignas(64) RecordingResult
        {
            size_t commands = 0;
            uint64_t checksum = 0;
        };

        int destroyed = 0;
        HookScope hooks(destroyed);
        NativeRecordingScope recording({.graphicsFamily = GRAPHICS_FAMILY, .graphicsAndComputeFamily = COMPUTE_FAMILY});
        auto context = _Context();
        HostFence fence;
        std::array<std::string, groupCount> names;
        RenderGraph graph;
        RenderGraph::GraphicsPassInfo group;
        group.SetNeverCull();
        for (size_t i = 0; i < names.size(); ++i)
        {
            names[i] = "record/" + std::to_string(i);
            graph.AddPass(names[i], group);
        }
        graph.Build();
        RenderGraphInstance instance(graph.GetBuildResult());

        const auto mix = [](uint64_t value, size_t rounds) -> uint64_t
        {
            for (size_t round = 0; round < rounds; ++round)
            {
                value ^= value >> 17;
                value *= 0x9e3779b97f4a7c15ULL;
                value ^= value >> 29;
            }
            return value;
        };

        std::cout << "RenderGraph Execute with mocked Vulkan pools, recording and submission\n"
                  << "groups=" << groupCount << ", commands/group=" << commandsPerGroup
                  << ", scheduler threads=" << MyTaskScheduler::THREAD_COUNT
                  << ", logical CPUs=" << std::thread::hardware_concurrency()
                  << ", warmup/mode=" << warmupSamples << ", samples/mode=" << timedSamples << '\n';

        for (const size_t rounds : {size_t{0}, size_t{8192}})
        {
            std::array<RecordingResult, groupCount> actual{};
            std::array<uint64_t, groupCount> expected{};
            RenderGraphInstance::ExecuteInfo baseline;
            baseline.SetDeviceContext(*context);
            baseline.SetGraphicsCompletionFence(fence);
            for (size_t i = 0; i < names.size(); ++i)
            {
                for (size_t command = 0; command < commandsPerGroup; ++command)
                {
                    expected[i] += mix(1 + i * commandsPerGroup + command, rounds);
                }
                RenderGraphInstance::PassInfo pass;
                pass.SetProcess([&, i](RenderGraphInstance::ExecutionContext& inContext)
                {
                    inContext.RecordCommands([&, i](CommandBuffer& inCommands)
                    {
                        for (size_t command = 0; command < commandsPerGroup; ++command)
                        {
                            const uint64_t seed = 1 + i * commandsPerGroup + command;
                            inCommands.AppendCommand([&, i, seed](VkCommandBuffer)
                            {
                                actual[i].checksum += mix(seed, rounds);
                                ++actual[i].commands;
                            });
                        }
                    });
                });
                baseline.SetUpPass(names[i], pass);
            }

            std::array<RenderGraphInstance::ExecuteInfo, 2> modes{baseline, baseline};
            modes[1].CustomizeIndependentPassGroupRecording(true);
            std::array<std::vector<double>, 2> timings;
            for (auto& samples : timings) samples.reserve(timedSamples);
            for (size_t sample = 0; sample < warmupSamples + timedSamples; ++sample)
            {
                for (size_t offset = 0; offset < modes.size(); ++offset)
                {
                    const size_t mode = (sample + offset) % modes.size();
                    actual = {};
                    context->StartFrame();
                    const size_t earlierSubmits = hooks.state.submitCount;
                    const size_t earlierWaits = hooks.state.waitCount;
                    const auto start = Clock::now();
                    instance.Execute(modes[mode]);
                    const auto finish = Clock::now();
                    CHECK_TRUE(hooks.state.submitCount == earlierSubmits + 1 &&
                        hooks.state.waitCount == earlierWaits && hooks.state.idleCount == 0 &&
                        hooks.state.lastCommands.size() == (mode == 0 ? 1 : groupCount),
                        "Benchmark must record the expected primaries in one submission without waiting for the GPU!");
                    for (size_t i = 0; i < actual.size(); ++i)
                    {
                        CHECK_TRUE(actual[i].commands == commandsPerGroup && actual[i].checksum == expected[i],
                            "Each benchmark command must run and contribute its expected output!");
                    }
                    context->Wait(fence);
                    context->EndFrame();
                    if (sample >= warmupSamples)
                        timings[mode].push_back(std::chrono::duration<double, std::micro>(finish - start).count());
                }
            }

            for (size_t mode = 0; mode < modes.size(); ++mode)
            {
                auto& samples = timings[mode];
                std::ranges::sort(samples);
                std::cout << "rounds/command=" << rounds
                          << ", mode=" << (mode == 0 ? "default" : "independent")
                          << ", primaries=" << (mode == 0 ? 1 : groupCount)
                          << ", Execute us median=" << samples[samples.size() / 2]
                          << ", min=" << samples.front() << ", max=" << samples.back() << '\n';
            }
        }
    }

    static void _ExecuteRecordedGraph(const RenderGraph& inGraph, std::span<const std::string_view> inPasses)
    {
        struct DeviceIdleScope
        {
            PFN_vkDeviceWaitIdle previous = std::exchange(vkDeviceWaitIdle, _DeviceWaitIdle);
            ~DeviceIdleScope() { vkDeviceWaitIdle = previous; }
        } idle;
        // DeviceContext teardown uses the submission fixture's counted idle hook.
        auto context = _Context();
        RenderGraphInstance instance(inGraph.GetBuildResult());
        HostFence graphicsFence, computeFence;
        RenderGraphInstance::ExecuteInfo execute;
        execute.SetDeviceContext(*context);
        execute.SetGraphicsCompletionFence(graphicsFence);
        execute.SetComputeCompletionFence(computeFence);
        for (const auto name : inPasses)
        {
            RenderGraphInstance::PassInfo pass;
            pass.SetProcess([name](RenderGraphInstance::ExecutionContext& inContext)
            {
                inContext.RecordCommands([name](CommandBuffer& inCommands)
                {
                    inCommands.AppendCommand([name](VkCommandBuffer inBuffer) { graphTrace->Record(inBuffer, {name}); });
                });
            });
            execute.SetUpPass(std::string(name), pass);
        }
        context->StartFrame();
        instance.Execute(execute);
        CHECK_TRUE(activeHooks->waitCount == 0 && activeHooks->idleCount == 0,
            "Resource synchronization must not wait for the GPU on the Host!");
        context->Wait(graphicsFence);
        context->Wait(computeFence);
        context->EndFrame();
    }

    template<typename Barrier>
    static auto _OwnershipBarriers(const GraphSubmissionTrace& inTrace) -> std::vector<size_t>
    {
        std::vector<size_t> result;
        for (size_t i = 0; i < inTrace.events.size(); ++i)
        {
            const auto* barrier = std::get_if<Barrier>(&inTrace.events[i].command);
            if (barrier && (barrier->srcQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED ||
                barrier->dstQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED))
                result.push_back(i);
        }
        return result;
    }

    template<typename Barrier>
    static void _CheckOwnershipHandoff(const std::vector<size_t>& inBarriers, size_t inReleaseIndex,
        size_t inLastSourceUse, size_t inFirstDestinationUse, uint32_t inSrcFamily, uint32_t inDstFamily,
        VkPipelineStageFlags inLastSourceStage, VkAccessFlags inDstAccess)
    {
        const auto& trace = *graphTrace;
        const auto releaseIndex = inBarriers.at(inReleaseIndex);
        const auto acquireIndex = inBarriers.at(inReleaseIndex + 1);
        const auto& releaseEvent = trace.events[releaseIndex];
        const auto& acquireEvent = trace.events[acquireIndex];
        const auto& release = std::get<Barrier>(releaseEvent.command);
        const auto& acquire = std::get<Barrier>(acquireEvent.command);
        CHECK_TRUE(inLastSourceUse < releaseIndex && releaseIndex < acquireIndex && acquireIndex < inFirstDestinationUse,
            "Release and acquire must bracket the last source use and first destination use!");
        CHECK_TRUE(release.srcQueueFamilyIndex == inSrcFamily && release.dstQueueFamilyIndex == inDstFamily &&
            acquire.srcQueueFamilyIndex == inSrcFamily && acquire.dstQueueFamilyIndex == inDstFamily,
            "Release and acquire must name the same source and destination families!");
        CHECK_TRUE(release.dstAccessMask == 0 && acquire.srcAccessMask == 0 &&
            (acquire.dstAccessMask & inDstAccess) == inDstAccess,
            "A legacy ownership barrier must clear its peer access and cover the destination use!");
        CHECK_TRUE((releaseEvent.srcStage & (inLastSourceStage | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT)) != 0,
            "The release scope must cover the final use on the source queue!");
        CHECK_TRUE(trace.submits[releaseEvent.submit].queue == trace.submits[trace.events[inLastSourceUse].submit].queue &&
            trace.submits[acquireEvent.submit].queue == trace.submits[trace.events[inFirstDestinationUse].submit].queue,
            "Release and acquire must execute on their respective participating queues!");
        CHECK_TRUE(trace.WaitStages(releaseEvent.submit, acquireEvent.submit) == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            "The acquire submission must wait for the matching release at ALL_COMMANDS!");
    }

    static void _RecordSplitFamilyGraph()
    {
        RenderGraph graph;
        RenderGraph::BufferInfo buffer;
        buffer.SetSize(256);
        buffer.AddUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        graph.AddBuffer("buffer", buffer);
        RenderGraph::ImageInfo image;
        image.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        image.CustomizeSize2D(16, 16);
        image.CustomizeFormat(VK_FORMAT_R8G8B8A8_UNORM);
        image.CustomizeMipLevels(2);
        image.CustomizeArrayLayers(2);
        graph.AddImage("image", image);
        const RenderGraph::ImageSubresourceRange cell(1, 1);

        RenderGraph::GraphicsPassInfo write;
        write.AddDescriptorStorageBuffer("buffer", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
        write.AddStorageImage("image", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, cell);
        write.SetNeverCull();
        graph.AddPass("write", write);

        RenderGraph::GraphicsPassInfo graphicsRead;
        graphicsRead.AddDescriptorUniformBuffer("buffer", VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT);
        graphicsRead.AddSampledImage("image", VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, cell);
        graphicsRead.SetNeverCull();
        graph.AddPass("graphics_read", graphicsRead);

        RenderGraph::ComputePassInfo computeRead;
        computeRead.AddDescriptorUniformBuffer("buffer", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        computeRead.AddSampledImage("image", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, cell);
        computeRead.SetNeverCull();
        graph.AddPass("compute_first", computeRead);
        graph.AddPass("compute_second", computeRead);
        RenderGraph::ComputePassInfo computeReadWrite;
        computeReadWrite.AddDescriptorStorageBuffer("buffer", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        computeReadWrite.AddSampledImage("image", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, cell);
        computeReadWrite.SetNeverCull();
        graph.AddPass("compute_read_write", computeReadWrite);
        graph.AddPass("overwrite", write);

        graph.Build();
        constexpr std::array<std::string_view, 6> passes{
            "write", "graphics_read", "compute_first", "compute_second", "compute_read_write", "overwrite"};
        _ExecuteRecordedGraph(graph, passes);

        const auto& trace = *graphTrace;
        const auto graphicsReadIndex = trace.FindPass("graphics_read");
        const auto computeFirstIndex = trace.FindPass("compute_first");
        const auto computeSecondIndex = trace.FindPass("compute_second");
        const auto computeReadWriteIndex = trace.FindPass("compute_read_write");
        const auto overwriteIndex = trace.FindPass("overwrite");
        CHECK_TRUE(trace.FindPass("write") < graphicsReadIndex && graphicsReadIndex < computeFirstIndex &&
            computeFirstIndex < computeSecondIndex && computeSecondIndex < computeReadWriteIndex && computeReadWriteIndex < overwriteIndex,
            "Resource readers must run between the writes and in their respective ownership intervals!");

        const auto bufferTransfers = _OwnershipBarriers<VkBufferMemoryBarrier>(trace);
        const auto imageTransfers = _OwnershipBarriers<VkImageMemoryBarrier>(trace);
        CHECK_TRUE(bufferTransfers.size() == 4 && imageTransfers.size() == 4,
            "Consecutive consumers of one family must share one acquire and one eventual release per resource!");
        _CheckOwnershipHandoff<VkBufferMemoryBarrier>(bufferTransfers, 0, graphicsReadIndex, computeFirstIndex,
            GRAPHICS_FAMILY, COMPUTE_FAMILY, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
            VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        _CheckOwnershipHandoff<VkBufferMemoryBarrier>(bufferTransfers, 2, computeReadWriteIndex, overwriteIndex,
            COMPUTE_FAMILY, GRAPHICS_FAMILY, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
        _CheckOwnershipHandoff<VkImageMemoryBarrier>(imageTransfers, 0, graphicsReadIndex, computeFirstIndex,
            GRAPHICS_FAMILY, COMPUTE_FAMILY, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        _CheckOwnershipHandoff<VkImageMemoryBarrier>(imageTransfers, 2, computeReadWriteIndex, overwriteIndex,
            COMPUTE_FAMILY, GRAPHICS_FAMILY, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);

        for (const auto index : bufferTransfers)
        {
            const auto& barrier = std::get<VkBufferMemoryBarrier>(trace.events[index].command);
            CHECK_TRUE(barrier.buffer != VK_NULL_HANDLE && barrier.offset == 0 && barrier.size == 256,
                "Buffer ownership barriers must transfer the full allocation range!");
        }
        for (size_t i = 0; i < imageTransfers.size(); ++i)
        {
            const auto& barrier = std::get<VkImageMemoryBarrier>(trace.events[imageTransfers[i]].command);
            CHECK_TRUE(barrier.image != VK_NULL_HANDLE && barrier.subresourceRange.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
                barrier.subresourceRange.baseMipLevel == 1 && barrier.subresourceRange.levelCount == 1 &&
                barrier.subresourceRange.baseArrayLayer == 1 && barrier.subresourceRange.layerCount == 1 &&
                barrier.oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
                barrier.newLayout == (i < 2 ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL),
                "Both halves of each image transfer must agree on the current and destination layout and range!");
        }
        const auto computeQueue = trace.submits[trace.events[computeFirstIndex].submit].queue;
        constexpr VkPipelineStageFlags graphicsOnlyStages = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        for (const auto& event : trace.events)
        {
            const auto stages = event.srcStage | event.dstStage;
            if (trace.submits[event.submit].queue == computeQueue)
                CHECK_TRUE((stages & graphicsOnlyStages) == 0,
                    "A compute-only queue must not record graphics stage bits from its transfer peer!");
            else
                CHECK_TRUE((stages & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) == 0,
                    "A graphics-only queue must not record compute stage bits from its transfer peer!");
        }
    }

    static void _RecordSameFamilyGraph()
    {
        RenderGraph graph;
        RenderGraph::ImageInfo image;
        image.AddUsage(VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        image.CustomizeSize2D(16, 16);
        image.CustomizeFormat(VK_FORMAT_R8G8B8A8_UNORM);
        graph.AddImage("image", image);

        RenderGraph::ComputePassInfo write;
        write.AddStorageImage("image", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        write.SetNeverCull();
        graph.AddPass("write", write);

        RenderGraph::GraphicsPassInfo vertexRead;
        vertexRead.AddSampledImage("image", VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT);
        vertexRead.SetNeverCull();
        graph.AddPass("vertex_read", vertexRead);

        RenderGraph::GraphicsPassInfo fragmentRead;
        fragmentRead.AddSampledImage("image", VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);
        fragmentRead.SetNeverCull();
        graph.AddPass("fragment_read", fragmentRead);
        graph.AddPass("overwrite", write);

        graph.Build();
        constexpr std::array<std::string_view, 4> passes{"write", "vertex_read", "fragment_read", "overwrite"};
        _ExecuteRecordedGraph(graph, passes);

        const auto& trace = *graphTrace;
        CHECK_TRUE(_OwnershipBarriers<VkImageMemoryBarrier>(trace).empty(),
            "Distinct queues in the same family must keep their image barrier family indices ignored!");
        const auto writeIndex = trace.FindPass("write");
        const auto vertexIndex = trace.FindPass("vertex_read");
        const auto fragmentIndex = trace.FindPass("fragment_read");
        const auto overwriteIndex = trace.FindPass("overwrite");
        CHECK_TRUE(writeIndex < vertexIndex && vertexIndex < fragmentIndex && fragmentIndex < overwriteIndex,
            "Same-family graphics readers must run between the compute writes!");
        const auto writeSubmit = trace.events[writeIndex].submit;
        const auto vertexSubmit = trace.events[vertexIndex].submit;
        const auto fragmentSubmit = trace.events[fragmentIndex].submit;
        const auto graphicsQueue = trace.submits[vertexSubmit].queue;
        CHECK_TRUE(graphicsQueue != trace.submits[writeSubmit].queue, "The fixture must use two native queues!");
        const auto vertexWait = trace.WaitStages(writeSubmit, vertexSubmit);
        const auto fragmentWait = vertexWait | trace.WaitStages(writeSubmit, fragmentSubmit);
        CHECK_TRUE(trace.submits[writeSubmit].signals.size() == 1 && trace.submits[vertexSubmit].waits.size() == 1 &&
            trace.submits[fragmentSubmit].signals.size() == 1 && trace.submits[trace.events[overwriteIndex].submit].waits.size() == 1,
            "One handoff per direction must use one signal and one wait despite consecutive readers!");
        CHECK_TRUE((vertexWait & VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT) != 0 &&
            (fragmentWait & VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT) != 0 &&
            (fragmentWait & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) == 0,
            "Same-family queue waits must cover both consecutive reader stages with precise scopes!");
        CHECK_TRUE(trace.WaitStages(fragmentSubmit, trace.events[overwriteIndex].submit) == VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            "The return wait must pair with the final graphics read and use the compute destination stage!");

        size_t sampleTransitions = 0;
        size_t overwriteTransitions = 0;
        for (size_t i = 0; i < trace.events.size(); ++i)
        {
            const auto& event = trace.events[i];
            const auto* barrier = std::get_if<VkImageMemoryBarrier>(&event.command);
            if (!barrier || barrier->oldLayout == barrier->newLayout)
                continue;
            if (barrier->newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
            {
                constexpr VkPipelineStageFlags readStages = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
                CHECK_TRUE(writeIndex < i && i < vertexIndex && trace.submits[event.submit].queue == graphicsQueue &&
                    barrier->oldLayout == VK_IMAGE_LAYOUT_GENERAL && (event.dstStage & readStages) == readStages &&
                    (barrier->dstAccessMask & VK_ACCESS_SHADER_READ_BIT) != 0,
                    "The graphics-side transition must precede and cover both sampled readers!");
                ++sampleTransitions;
            }
            if (barrier->oldLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
            {
                CHECK_TRUE(fragmentIndex < i && i < overwriteIndex &&
                    trace.submits[event.submit].queue == trace.submits[writeSubmit].queue && barrier->newLayout == VK_IMAGE_LAYOUT_GENERAL,
                    "The compute-side transition must follow the final sampled reader and precede the overwrite!");
                ++overwriteTransitions;
            }
        }
        CHECK_TRUE(sampleTransitions == 1 && overwriteTransitions == 1,
            "Each change of image layout across same-family queues must occur exactly once!");
    }

    static void RenderGraphResourceSynchronization()
    {
        for (const auto [computeFamily, test] : {std::pair{COMPUTE_FAMILY, &_RecordSplitFamilyGraph},
            std::pair{GRAPHICS_FAMILY, &_RecordSameFamilyGraph}})
        {
            int destroyed = 0;
            HookScope hooks(destroyed);
            NativeRecordingScope recording({.graphicsFamily = GRAPHICS_FAMILY, .graphicsAndComputeFamily = computeFamily});
            GraphTraceScope trace;
            ClasBufferTestFixture::Run(test);
        }
    }
#endif

    static void SynchronizationPublicationRollback()
    {
#if defined(_MSC_VER) && defined(_DEBUG)
        int destroyed = 0;
        HookScope hooks(destroyed);
        {
            FenceAllocator fences;
            SemaphoreAllocator semaphores;
            fences.Create();
            semaphores.Create();
            auto expectFailure = [](auto allocate)
            {
                PublicationFailureScope scope;
                try { allocate(); }
                catch (const std::bad_alloc&) { return; }
                CHECK_TRUE(false, "Injected Host allocation failure must reach the caller!");
            };
            hooks.state.failPublication = true;
            expectFailure([&] { fences.CreateOrGetVkFence(); });
            expectFailure([&] { semaphores.Allocate(); });
            hooks.state.failPublication = false;
            CHECK_TRUE(hooks.state.destroyedFences == 1 && hooks.state.destroyedSemaphores == 1,
                "Unpublished native synchronization objects must be destroyed immediately!");
            const auto fence = fences.CreateOrGetVkFence();
            const auto semaphore = semaphores.Allocate();
            fences.FreeVkFence(&fence, 1);
            semaphores.Free(semaphore);
            expectFailure([&]
            {
                failNextAllocation = true;
                semaphores.Allocate();
            });
            CHECK_TRUE(semaphores.Allocate() == semaphore && fences.CreateOrGetVkFence() == fence,
                "A failed publication must preserve previously recycled handles for retry!");
        }
        CHECK_TRUE(hooks.state.destroyedFences == 2 && hooks.state.destroyedSemaphores == 2,
            "Teardown must destroy successful retries without releasing rolled-back objects again!");
#endif
    }

    static void ConsumerCompletionRecyclesBothAllocators()
    {
        int destroyed = 0;
        HookScope hooks(destroyed);
        {
            int callbacks = 0;
            SubmissionManager manager;
            QueueDependency dependency;
            HostFence producer, consumer;
            for (int round = 1; round <= 2; ++round)
            {
                hooks.state.producerSignal = hooks.state.consumerWait = VK_NULL_HANDLE;
                producer.AddCallback([&] { ++callbacks; });
                consumer.AddCallback([&] { ++callbacks; });
                manager.Submit(QueueFamilyType::GRAPHICS,
                    SubmissionManager::SubmitInfo{}.AddSignalQueueDependency(dependency).SetFence(producer));
                manager.Submit(QueueFamilyType::COMPUTE,
                    SubmissionManager::SubmitInfo{}.AddWaitQueueDependency(dependency).SetFence(consumer));
                CHECK_TRUE(hooks.state.producerSignal != VK_NULL_HANDLE &&
                    hooks.state.consumerWait == hooks.state.producerSignal,
                    "The consumer must wait on the producer's binary semaphore!");
                if (round == 1)
                {
                    hooks.state.nextReset = VK_ERROR_OUT_OF_HOST_MEMORY;
                    bool failed = false;
                    try { manager.Wait(consumer); }
                    catch (const std::runtime_error&) { failed = true; }
                    CHECK_TRUE(failed && callbacks == 0,
                        "Failed fence reset must leave both callbacks pending for retry!");
                }
                manager.Wait(consumer);
                CHECK_TRUE(callbacks == round * 2 && manager.Poll(producer),
                    "Consumer completion must also retire its producer and run both callbacks!");
            }
            CHECK_TRUE(hooks.state.nextFence == 102 && hooks.state.nextSemaphore == 201 &&
                hooks.state.destroyedFences == 0 && hooks.state.destroyedSemaphores == 0,
                "A completed dependency chain must make both fences and the semaphore reusable!");
        }
        CHECK_TRUE(hooks.state.destroyedFences == 2 && hooks.state.destroyedSemaphores == 1,
            "Manager teardown must reclaim both synchronization pools!");
    }

    static void RecordingPayloadOutlivesCpuSources()
    {
        int destroyed = 0;
        auto slot = std::unique_ptr<FrameSlot>(new FrameSlot());
        auto ticket = slot->DispatchRecording(QueueFamilyType::TRANSFER, _Buffers(_Resource(destroyed)));
        CHECK_TRUE(destroyed == 0, "Recording must retain resource-only command buffers!");
        auto payload = slot->TakeRecordingResult(ticket);
        CHECK_TRUE(slot->m_recordTasks.empty() && payload.resourceReferences.size() == 1,
            "Taking a recording result must consume its CPU task and transfer its references!");
        slot.reset();
        CHECK_TRUE(destroyed == 0, "Recorded resource references must survive destruction of CPU recording sources!");
        payload.resourceReferences.clear();
        CHECK_TRUE(destroyed == 1, "An abandoned recording payload must release its resources exactly once!");
    }

    static void RenderingPreparationRunsWithoutProgramBindings()
    {
        int destroyed = 0;
        HookScope hooks(destroyed);
        RenderPreparationScope preparation;
        std::vector<CommandBuffer> buffers(1);
        {
            RenderPassDesc pass;
            AttachmentDescription attachment;
            attachment.CustomizeFormat(VK_FORMAT_R8G8B8A8_UNORM, VkClearValue{});
            pass.AddAttachment("color", attachment);
            SubpassDescription subpass;
            subpass.AddColorAttachment(0, "color");
            pass.AddSubpass("main", subpass);
            pass.Finalize();
            FramebufferDesc framebuffer;
            framebuffer.m_attachments.emplace("color", FramebufferDesc::Attachment{
                42, reinterpret_cast<VkImageView>(uintptr_t(304)), { 64, 64, 1 }, VK_FORMAT_R8G8B8A8_UNORM,
                VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_VIEW_TYPE_2D, 1, 1 });
            buffers.front().BeginRenderPass(pass, framebuffer, 0, 0, 64, 64);
            buffers.front().EndRenderPass();
        }
        CHECK_TRUE(renderPassPreparationCalls == 0,
            "Host finalization and rendering enqueue must defer native creation until frame preparation!");
        auto slot = std::unique_ptr<FrameSlot>(new FrameSlot());
        bool reachedPreparation = false;
        try
        {
            slot->DispatchRecording(QueueFamilyType::GRAPHICS, std::move(buffers));
        }
        catch (const PreparationStop&)
        {
            reachedPreparation = true;
        }
        CHECK_TRUE(reachedPreparation && renderPassPreparationCalls == 1,
            "FrameSlot must prepare rendering commands even when no Program is bound!");
        CHECK_TRUE(slot->m_recordTasks.empty() && !slot->m_dynamicDescriptorPool && hooks.state.submitCount == 0,
            "A preparation failure must not publish recording work, allocate descriptors, or submit GPU work!");
    }

    static void AbandonedRecordingReleasesResources()
    {
        int destroyed = 0;
        {
            auto slot = std::unique_ptr<FrameSlot>(new FrameSlot());
            slot->DispatchRecording(QueueFamilyType::TRANSFER, _Buffers(_Resource(destroyed)));
            CHECK_TRUE(destroyed == 0, "An unconsumed recording ticket must retain its resources!");
        }
        CHECK_TRUE(destroyed == 1, "Abandoning an unsubmitted recording must release its resources!");
    }

    static void DeferredResourcesWaitForEveryFrameQueue()
    {
        int destroyed = 0;
        HookScope hooks(destroyed);
        auto context = _Context();
        context->StartFrame();
        context->CommitCommandsToQueue(QueueFamilyType::GRAPHICS, _Buffers(_Resource(destroyed)));
        context->SubmitQueue(QueueFamilyType::GRAPHICS, {});
        CHECK_TRUE(destroyed == 0, "Deferred submission must transfer recording references to frame completion!");
        context->EndFrame();
        CHECK_TRUE(hooks.state.submitCount == 4, "Expected resource submission and three frame completion markers!");

        auto& slot = *context->m_frameContexts.front();
        auto& manager = *context->m_uptrCommandQueueManager;
        auto& graphics = slot.GetCompletionFence(QueueFamilyType::GRAPHICS);
        hooks.state.signaled.insert(manager._FindHostFenceVkFence(graphics));
        CHECK_TRUE(context->Poll(graphics), "The signaled graphics queue must complete!");
        CHECK_TRUE(!context->Poll(slot.GetCompletionFence(QueueFamilyType::COMPUTE)),
            "An unsignaled compute queue must remain incomplete!");
        CHECK_TRUE(!context->Poll(slot.GetCompletionFence(QueueFamilyType::TRANSFER)),
            "An unsignaled transfer queue must remain incomplete!");
        CHECK_TRUE(destroyed == 0, "One completed queue must not release resources retained by the whole frame!");

        context->StartFrame();
        CHECK_TRUE(hooks.state.waitCount == 5 && destroyed == 1,
            "Frame reuse must wait for both remaining queues before releasing resources exactly once!");
        hooks.state.expectAlive = false;
        context->EndFrame();
    }

    static void ImmediateResourcesWaitForFenceCallback()
    {
        int destroyed = 0;
        HookScope hooks(destroyed);
        auto context = _Context();
        context->ExecuteCommandsAndWait(QueueFamilyType::TRANSFER, _Buffers(_Resource(destroyed)));
        CHECK_TRUE(hooks.state.submitCount == 1 && hooks.state.waitCount == 1 && destroyed == 1,
            "Immediate resources must survive native submission/wait and release in fence completion!");
        hooks.state.expectAlive = false;
    }

    static void ForeignFenceCannotConsumeMatchingVersion()
    {
        int destroyed = 0;
        HookScope hooks(destroyed);
        auto first = _Context();
        auto second = _Context();
        HostFence firstFence, secondFence;
        first->StartFrame();
        second->StartFrame();
        first->SubmitQueue(QueueFamilyType::GRAPHICS, SubmissionSyncInfo{}.SetFence(firstFence));
        second->SubmitQueue(QueueFamilyType::GRAPHICS, SubmissionSyncInfo{}.SetFence(secondFence));
        second->Wait(secondFence);
        bool rejected = false;
        try { second->Poll(firstFence); }
        catch (const std::runtime_error&) { rejected = true; }
        CHECK_TRUE(rejected && !first->Poll(firstFence),
            "Another context's completed submission version must not consume an unrelated fence!");
        first->Wait(firstFence);
        first->EndFrame();
        second->EndFrame();
    }

    static void PartiallySubmittedFrameCanEndOnRetry()
    {
        int destroyed = 0;
        HookScope hooks(destroyed);
        auto context = _Context();
        context->StartFrame();
        hooks.state.failAtSubmitCount = 2;
        bool failed = false;
        try { context->EndFrame(); }
        catch (const std::runtime_error&) { failed = true; }
        CHECK_TRUE(failed && hooks.state.submitCount == 2, "The second queue marker must fail in this fixture!");
        context->SubmitQueue(QueueFamilyType::GRAPHICS, {});
        context->EndFrame();
        CHECK_TRUE(hooks.state.submitCount == 6 && hooks.state.waitCount == 1,
            "Retry must cover work submitted after an earlier queue's successful marker!");
    }

    static void CrossQueueCompletionRequiresProducerFenceSignal()
    {
        int destroyed = 0;
        HookScope hooks(destroyed);
        auto context = _Context();
        HostFence producer, consumer;
        bool producerCallback = false;
        producer.AddCallback([&] { producerCallback = true; });
        context->StartFrame();
        QueueDependency dependency;
        context->SubmitQueue(QueueFamilyType::GRAPHICS,
            SubmissionSyncInfo{}.AddSignalQueueDependency(dependency).SetFence(producer));
        context->SubmitQueue(QueueFamilyType::COMPUTE,
            SubmissionSyncInfo{}.AddWaitQueueDependency(dependency).SetFence(consumer));
        context->Wait(consumer);
        CHECK_TRUE(!producerCallback && !context->Poll(producer),
            "A downstream queue completion must preserve an unsignaled producer fence!");
        hooks.state.nextReset = VK_ERROR_OUT_OF_HOST_MEMORY;
        bool failed = false;
        try { context->Wait(producer); }
        catch (const std::runtime_error&) { failed = true; }
        CHECK_TRUE(failed && !producerCallback, "A failed fence recycle must preserve its completion record!");
        context->Wait(producer);
        CHECK_TRUE(producerCallback, "Retry must reclaim the producer fence and run its callback!");
        context->EndFrame();
    }

    static void DependencyWaitRetryAndResignal()
    {
        int destroyed = 0;
        HookScope hooks(destroyed);
        auto context = _Context();
        auto& manager = *context->m_uptrCommandQueueManager;
        QueueDependency dependency;
        HostFence completed;
        context->StartFrame();
        context->SubmitQueue(QueueFamilyType::GRAPHICS, SubmissionSyncInfo{}.AddSignalQueueDependency(dependency));
        const auto firstSignal = hooks.state.lastSignals;
        hooks.state.nextSubmit = VK_ERROR_OUT_OF_HOST_MEMORY;
        bool failed = false;
        try { context->SubmitQueue(QueueFamilyType::COMPUTE, SubmissionSyncInfo{}.AddWaitQueueDependency(dependency)); }
        catch (const std::runtime_error&) { failed = true; }
        const auto& compute = manager.m_queueStates[1];
        const bool preserved = failed && hooks.state.submitCount == 2 && hooks.state.lastWaits == firstSignal &&
            compute.tailFrontier.GetVersion(1) == 0 && compute.retiredSemaphores.empty();

        context->SubmitQueue(QueueFamilyType::COMPUTE,
            SubmissionSyncInfo{}.AddWaitQueueDependency(dependency).AddSignalQueueDependency(dependency));
        const auto secondSignal = hooks.state.lastSignals;
        const bool replaced = firstSignal.size() == 1 && secondSignal.size() == 1 && firstSignal != secondSignal &&
            hooks.state.lastWaits == firstSignal && compute.retiredSemaphores.size() == 1 &&
            compute.retiredSemaphores.front().semaphore == firstSignal.front() &&
            compute.retiredSemaphores.front().consumerVersion == 1;

        context->SubmitQueue(QueueFamilyType::TRANSFER, SubmissionSyncInfo{}.AddWaitQueueDependency(dependency).SetFence(completed));
        const auto& transfer = manager.m_queueStates[2];
        CHECK_TRUE(preserved && replaced && hooks.state.lastWaits == secondSignal && hooks.state.lastSignals.empty() &&
            transfer.retiredSemaphores.size() == 1 && transfer.retiredSemaphores.front().semaphore == secondSignal.front() &&
            transfer.retiredSemaphores.front().consumerVersion == 1 && manager.m_dependencySemaphores.empty(),
            "A failed native wait must leave the pending signal and frontier intact for an ordered wait-and-resignal chain!");
        context->Wait(completed);
        CHECK_TRUE(compute.retiredSemaphores.empty() && transfer.retiredSemaphores.empty(),
            "Completing the final wait must reclaim the consumed semaphores!");
        context->EndFrame();
    }

    static void SubmittedFenceOwnsOneShotCallbacks()
    {
        int destroyed = 0, callbacks = 0;
        HookScope hooks(destroyed);
        auto context = _Context();
        context->StartFrame();
        bool rejected = false;
        {
            HostFence temporary;
            temporary.AddCallback([&] { ++callbacks; });
            context->SubmitQueue(QueueFamilyType::GRAPHICS, SubmissionSyncInfo{}.SetFence(temporary));
            try { temporary.AddCallback([&] { ++callbacks; }); }
            catch (const std::runtime_error&) { rejected = true; }
        }
        CHECK_TRUE(rejected && callbacks == 0, "An in-flight fence must reject new callbacks and preserve the submitted one!");
        HostFence later;
        context->SubmitQueue(QueueFamilyType::GRAPHICS, SubmissionSyncInfo{}.SetFence(later));
        context->Wait(later);
        CHECK_TRUE(context->Poll(later) && callbacks == 1,
            "Completion must run the submitted callback exactly once after its public fence is destroyed!");
        context->EndFrame();
    }

    static void RecordingAndSubmitFailuresPreserveOtherCommands()
    {
        int destroyed = 0;
        HookScope hooks(destroyed);
        auto families = DeviceCoreTestProbe::Families();
        families.transferFamily = 0;
        NativeRecordingScope recording(families);
        auto context = _Context();
        context->StartFrame();
        VkCommandBuffer first = VK_NULL_HANDLE, last = VK_NULL_HANDLE;
        auto commit = [&](std::function<void(VkCommandBuffer)> record)
        {
            std::vector<CommandBuffer> buffers(1);
            buffers.front().AppendCommand(std::move(record));
            context->CommitCommandsToQueue(QueueFamilyType::TRANSFER, std::move(buffers));
        };
        commit([&](VkCommandBuffer buffer) { first = buffer; });
        commit([](VkCommandBuffer) { throw std::runtime_error("recording failed"); });
        commit([&](VkCommandBuffer buffer) { last = buffer; });
        bool recordingFailed = false;
        try { context->SubmitQueue(QueueFamilyType::TRANSFER, {}); }
        catch (const std::runtime_error& error) { recordingFailed = std::string_view(error.what()) == "recording failed"; }
        CHECK_TRUE(recordingFailed && hooks.state.submitCount == 0,
            "A recording error must reach the caller before GPU submission!");
        hooks.state.nextSubmit = VK_ERROR_OUT_OF_HOST_MEMORY;
        bool submitFailed = false;
        try { context->SubmitQueue(QueueFamilyType::TRANSFER, {}); }
        catch (const std::runtime_error&) { submitFailed = true; }
        const std::vector<VkCommandBuffer> expected{first, last};
        CHECK_TRUE(submitFailed && first && last && hooks.state.lastCommands == expected,
            "The failed recording must leave the other tickets ordered for retry!");
        context->SubmitQueue(QueueFamilyType::TRANSFER, {});
        CHECK_TRUE(hooks.state.lastCommands == expected, "Retry must submit every original native command buffer!");
        context->EndFrame();
    }

    static void ExplicitKeepAliveWaitsForSubmissionCompletion()
    {
        for (const bool view : { false, true })
        {
            int destroyed = 0;
            HookScope hooks(destroyed);
            auto context = _Context();
            context->ExecuteCommandsAndWait(QueueFamilyType::TRANSFER, _ExplicitKeepAliveBuffers(destroyed, view));
            CHECK_TRUE(hooks.state.submitCount == 1 && hooks.state.waitCount == 1 && destroyed == 1,
                "Explicit Image/ImageView KeepAlive must survive owner destruction, submission and waiting, then release at completion!");
            hooks.state.expectAlive = false;
        }
    }

    static void FailedImmediateSubmitReleasesResources()
    {
        int destroyed = 0;
        HookScope hooks(destroyed);
        auto context = _Context();
        hooks.state.nextSubmit = VK_ERROR_OUT_OF_HOST_MEMORY;
        bool failed = false;
        try
        {
            context->ExecuteCommandsAndWait(QueueFamilyType::TRANSFER, _Buffers(_Resource(destroyed)));
        }
        catch (const std::runtime_error&)
        {
            failed = true;
        }
        CHECK_TRUE(failed && hooks.state.submitCount == 1 && hooks.state.waitCount == 0 && destroyed == 1,
            "A failed immediate submission must release its unsubmitted resource callback without waiting!");
        CHECK_TRUE(context->m_uptrCommandQueueManager->m_queueStates[2].pendingHostFences.empty(),
            "A failed submission must not leave a pending fence callback!");
        hooks.state.expectAlive = false;
    }

    static void FailedImmediateWaitRetiresNativeWork()
    {
        int destroyed = 0;
        HookScope hooks(destroyed);
        auto context = _Context();
        hooks.state.nextWait = VK_ERROR_OUT_OF_HOST_MEMORY;
        bool failed = false;
        try
        {
            context->ExecuteCommandsAndWait(QueueFamilyType::TRANSFER, _Buffers(_Resource(destroyed)));
        }
        catch (const std::runtime_error&)
        {
            failed = true;
        }
        CHECK_TRUE(failed && hooks.state.submitCount == 1 && hooks.state.waitCount == 1 && hooks.state.statusCount == 2,
            "An immediate fence wait error must preserve the error and resolve native pending work before unwinding!");
        context->ExecuteCommandsAndWait(QueueFamilyType::TRANSFER, {});
        CHECK_TRUE(destroyed == 1, "A later wait must reclaim the retired submission's resources!");
        hooks.state.expectAlive = false;
    }

    static void LostImmediateSubmitRetiresNativeWork()
    {
        int destroyed = 0;
        HookScope hooks(destroyed);
        auto context = _Context();
        hooks.state.nextSubmit = VK_ERROR_DEVICE_LOST;
        hooks.state.nextWait = VK_ERROR_DEVICE_LOST;
        bool failed = false;
        try
        {
            context->ExecuteCommandsAndWait(QueueFamilyType::TRANSFER, _Buffers(_Resource(destroyed)));
        }
        catch (const std::runtime_error&)
        {
            failed = true;
        }
        CHECK_TRUE(failed && hooks.state.submitCount == 1 && hooks.state.waitCount == 1 &&
            hooks.state.resetCount == 0 && destroyed == 1,
            "Device loss during an immediate submit must retire native work before releasing resources or reusing fences!");
        hooks.state.expectAlive = false;
    }
};

#if MY_VULKAN_ENABLE_RENDER_GRAPH
void RunRenderGraphSubmitFailureCase(size_t inFailAtSubmit)
{
    ResourceSubmissionTestProbe::RenderGraphUsesCallerContext(inFailAtSubmit);
}

void RunRenderGraphRecordingBenchmark()
{
    ResourceSubmissionTestProbe::RenderGraphRecordingBenchmark();
}
#endif

void RunResourceSubmissionTests()
{
    ResourceSubmissionTestProbe::SynchronizationPublicationRollback();
    ResourceSubmissionTestProbe::ConsumerCompletionRecyclesBothAllocators();
#if MY_VULKAN_ENABLE_RENDER_GRAPH
    ResourceSubmissionTestProbe::RenderGraphPreflightsContextAndFences();
    ResourceSubmissionTestProbe::RenderGraphPreflightsExternalBuffersAndDependencies();
    ResourceSubmissionTestProbe::RenderGraphUsesCallerContext();
    ResourceSubmissionTestProbe::RenderGraphRefreshesExecutionBindings();
    ResourceSubmissionTestProbe::RenderGraphResolvesTypedResources();
    ResourceSubmissionTestProbe::RenderGraphRecordsCompletePassGroups();
    ResourceSubmissionTestProbe::RenderGraphResourceSynchronization();
#endif
    ResourceSubmissionTestProbe::RenderingPreparationRunsWithoutProgramBindings();
    ResourceSubmissionTestProbe::RecordingPayloadOutlivesCpuSources();
    ResourceSubmissionTestProbe::AbandonedRecordingReleasesResources();
    ResourceSubmissionTestProbe::DeferredResourcesWaitForEveryFrameQueue();
    ResourceSubmissionTestProbe::ImmediateResourcesWaitForFenceCallback();
    ResourceSubmissionTestProbe::ForeignFenceCannotConsumeMatchingVersion();
    ResourceSubmissionTestProbe::PartiallySubmittedFrameCanEndOnRetry();
    ResourceSubmissionTestProbe::CrossQueueCompletionRequiresProducerFenceSignal();
    ResourceSubmissionTestProbe::DependencyWaitRetryAndResignal();
    ResourceSubmissionTestProbe::SubmittedFenceOwnsOneShotCallbacks();
    ResourceSubmissionTestProbe::RecordingAndSubmitFailuresPreserveOtherCommands();
    ResourceSubmissionTestProbe::ExplicitKeepAliveWaitsForSubmissionCompletion();
    ResourceSubmissionTestProbe::FailedImmediateSubmitReleasesResources();
    ResourceSubmissionTestProbe::LostImmediateSubmitRetiresNativeWork();
    ResourceSubmissionTestProbe::FailedImmediateWaitRetiresNativeWork();
}
