#include "my_vulkan/command/command_buffer.h"
#include "my_vulkan/render_context/private/frame_slot.h"
#include "my_vulkan/resource/acceleration_structure.h"
#include "my_vulkan/resource/cluster_acceleration_structure.h"
#include "my_vulkan/resource/image.h"
#include "my_vulkan/pipeline/render_pass_desc.h"
#include "my_vulkan/pipeline/framebuffer_desc.h"
#include "my_vulkan/allocator/private/render_target_cache.h"
#include "my_vulkan/device.h"
#include "device_core_test_probe.h"
#include <cstring>
#include <source_location>
#include "my_vulkan/resource/private/buffer_storage.h"
#include "my_vulkan/resource/private/image_storage.h"
#include "my_vulkan/resource/private/acceleration_structure_storage.h"

struct CommandBufferTestProbe
{
    static void ClearBorrowedBuffer(Buffer& buffer) { buffer.m_storage.reset(); }
    static void SetBorrowedBuffer(Buffer& buffer, VkBuffer handle, void* mapped = nullptr)
    {
        buffer.m_storage = std::make_unique<VulkanDetail::BufferStorage>();
        buffer.m_storage->buffer = handle;
        buffer.m_storage->allocation.m_mappedMemory = mapped;
    }
    static void SetBorrowedImage(Image& image, VkImage handle)
    {
        auto storage = std::make_unique<VulkanDetail::ImageStorage>();
        storage->image = handle;
        image.m_resource = MakeIntrusive<VulkanDetail::ImageResource>(std::move(storage));
    }
    template<typename AccelStruct>
    static void SetBorrowedAccelStruct(AccelStruct& resource, VkAccelerationStructureKHR handle)
    {
        resource.m_storage = std::make_unique<VulkanDetail::AccelerationStructureStorage>();
        resource.m_storage->handle = handle;
    }
    template<typename AccelStruct>
    static void ClearBorrowedAccelStruct(AccelStruct& resource)
    {
        resource.m_storage->handle = VK_NULL_HANDLE;
        resource.m_storage.reset();
    }
    template<typename T>
    static auto Handle(uintptr_t inValue) -> T { return reinterpret_cast<T>(inValue); }

    struct Resources
    {
        Buffer src, dst;
        Image image, otherImage;
        RenderPassDesc pass;
        FramebufferDesc framebuffer;
        PipelineLayout layout;
        ShaderBindingTable table;
        GraphicsShaderProgram graphics;
        ComputeShaderProgram compute;
        RayTracingShaderProgram ray;
        BottomLevelAccelStruct bottomSrc, bottomDst;
        TopLevelAccelStruct topSrc, topDst;

        Resources()
        {
            SetBorrowedBuffer(src, Handle<VkBuffer>(101));
            SetBorrowedBuffer(dst, Handle<VkBuffer>(102));
            src.m_bufferInformation.size = dst.m_bufferInformation.size = 1024 * 1024;
            SetBorrowedImage(image, Handle<VkImage>(201));
            SetBorrowedImage(otherImage, Handle<VkImage>(202));
            image.m_imageInformation.mipLevels = otherImage.m_imageInformation.mipLevels = 8;
            image.m_imageInformation.arrayLayers = otherImage.m_imageInformation.arrayLayers = 6;
            VkClearValue clear{};
            clear.color.float32[0] = 0.25f;
            AttachmentDescription attachment;
            attachment.CustomizeFormat(VK_FORMAT_R8G8B8A8_UNORM, clear);
            pass.AddAttachment("color", attachment);
            SubpassDescription subpass;
            subpass.AddColorAttachment(0, "color");
            pass.AddSubpass("first", subpass);
            pass.AddSubpass("second", subpass);
            pass.Finalize();
            framebuffer.m_attachments.emplace("color", FramebufferDesc::Attachment{
                42, Handle<VkImageView>(304), { 4096, 4096, 1 }, VK_FORMAT_R8G8B8A8_UNORM,
                VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_VIEW_TYPE_2D, 1, 1 });
            framebuffer.m_extent = VkExtent2D{ 4096, 4096 };
            framebuffer.m_layers = 1;
            layout.m_vkPipelineLayout = Handle<VkPipelineLayout>(303);
            table.m_uptrBuffer = std::make_unique<Buffer>();
            SetBorrowedBuffer(*table.m_uptrBuffer, Handle<VkBuffer>(104));
            table.m_uptrBuffer->m_bufferInformation.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            table.m_tables[0] = { 2, 0, 0, 64 };
            table.m_tables[1] = { 2, 0, 256, 64 };
            table.m_tables[2] = { 1, 0, 512, 64 };
            SetBorrowedAccelStruct(bottomSrc, Handle<VkAccelerationStructureKHR>(401));
            SetBorrowedAccelStruct(bottomDst, Handle<VkAccelerationStructureKHR>(402));
            SetBorrowedAccelStruct(topSrc, Handle<VkAccelerationStructureKHR>(403));
            SetBorrowedAccelStruct(topDst, Handle<VkAccelerationStructureKHR>(404));
        }

        ~Resources()
        {
            ClearBorrowedBuffer(src); ClearBorrowedBuffer(dst);
            layout.m_vkPipelineLayout = VK_NULL_HANDLE;
            ClearBorrowedBuffer(*table.m_uptrBuffer);
            table.m_uptrBuffer.reset();
            ClearBorrowedAccelStruct(bottomSrc); ClearBorrowedAccelStruct(bottomDst);
            ClearBorrowedAccelStruct(topSrc); ClearBorrowedAccelStruct(topDst);
        }
    };

    struct NativeRenderTargetHooks
    {
        uint32_t renderPassCreates = 0;
        uint32_t framebufferCreates = 0;
        PFN_vkCreateRenderPass createRenderPass = vkCreateRenderPass;
        PFN_vkDestroyRenderPass destroyRenderPass = vkDestroyRenderPass;
        PFN_vkCreateFramebuffer createFramebuffer = vkCreateFramebuffer;
        PFN_vkDestroyFramebuffer destroyFramebuffer = vkDestroyFramebuffer;
        VkDevice device = VK_NULL_HANDLE;
        std::unique_ptr<VulkanDetail::RenderTargetCache> cache;

        NativeRenderTargetHooks()
        {
            auto& instance = MyDevice::GetInstance();
            device = instance.GetVkDevice();
            cache = std::move(instance.m_uptrRenderTargetCache);
            DeviceCoreTestProbe::Device(instance) = Handle<VkDevice>(1);
            instance.m_uptrRenderTargetCache = std::make_unique<VulkanDetail::RenderTargetCache>();
            instance.m_uptrRenderTargetCache->Create(instance.GetVkDevice());
            activeRenderTargetHooks = this;
            vkCreateRenderPass = _CreateRenderPass;
            vkDestroyRenderPass = _DestroyRenderPass;
            vkCreateFramebuffer = _CreateFramebuffer;
            vkDestroyFramebuffer = _DestroyFramebuffer;
        }
        NativeRenderTargetHooks(const NativeRenderTargetHooks&) = delete;
        auto operator=(const NativeRenderTargetHooks&) -> NativeRenderTargetHooks& = delete;
        ~NativeRenderTargetHooks()
        {
            auto& instance = MyDevice::GetInstance();
            instance.m_uptrRenderTargetCache.reset();
            instance.m_uptrRenderTargetCache = std::move(cache);
            DeviceCoreTestProbe::Device(instance) = device;
            vkCreateRenderPass = createRenderPass;
            vkDestroyRenderPass = destroyRenderPass;
            vkCreateFramebuffer = createFramebuffer;
            vkDestroyFramebuffer = destroyFramebuffer;
            activeRenderTargetHooks = nullptr;
        }
    };
    inline static NativeRenderTargetHooks* activeRenderTargetHooks = nullptr;

    static auto VKAPI_PTR _CreateRenderPass(VkDevice inDevice, const VkRenderPassCreateInfo* inInfo,
        const VkAllocationCallbacks*, VkRenderPass* outRenderPass) -> VkResult
    {
        CHECK_TRUE(inDevice == Handle<VkDevice>(1) && inInfo->attachmentCount == 1 && inInfo->subpassCount == 2,
            "Native preparation must preserve the finalized attachment and subpass descriptions!");
        ++activeRenderTargetHooks->renderPassCreates;
        *outRenderPass = Handle<VkRenderPass>(301);
        return VK_SUCCESS;
    }
    static void VKAPI_PTR _DestroyRenderPass(VkDevice, VkRenderPass, const VkAllocationCallbacks*) {}
    static auto VKAPI_PTR _CreateFramebuffer(VkDevice inDevice, const VkFramebufferCreateInfo* inInfo,
        const VkAllocationCallbacks*, VkFramebuffer* outFramebuffer) -> VkResult
    {
        CHECK_TRUE(inDevice == Handle<VkDevice>(1) && inInfo->renderPass == Handle<VkRenderPass>(301) &&
            inInfo->attachmentCount == 1 && inInfo->pAttachments[0] == Handle<VkImageView>(304) &&
            inInfo->width == 4096 && inInfo->height == 4096 && inInfo->layers == 1,
            "Native preparation must preserve the borrowed framebuffer attachment snapshot!");
        ++activeRenderTargetHooks->framebufferCreates;
        *outFramebuffer = Handle<VkFramebuffer>(302);
        return VK_SUCCESS;
    }
    static void VKAPI_PTR _DestroyFramebuffer(VkDevice, VkFramebuffer, const VkAllocationCallbacks*) {}

    static auto Count(const CommandBuffer& inBuffer) -> size_t { return inBuffer.m_commands.size(); }
    struct ClusterQueueState
    {
        VkPhysicalDevice previousDevice = MyDevice::GetInstance().GetVkPhysicalDevice();
        MyDevice::QueueFamilyIndices previousIndices = MyDevice::GetInstance().GetQueueFamilyIndices();
        bool previousFeature = MyDevice::GetInstance().m_core.clusterAccelerationStructureEnabled;
        uint32_t previousRevision = MyDevice::GetInstance().m_core.clusterAccelerationStructureRevision;
        ClusterQueueState()
        {
            auto& device = MyDevice::GetInstance();
            DeviceCoreTestProbe::PhysicalDevice(device) = Handle<VkPhysicalDevice>(1);
            device.m_core.clusterAccelerationStructureEnabled = true;
            device.m_core.clusterAccelerationStructureRevision = 3;
            DeviceCoreTestProbe::Families(device).graphicsFamily = 0;
            DeviceCoreTestProbe::Families(device).graphicsAndComputeFamily = 0;
            DeviceCoreTestProbe::Families(device).transferFamily = 0;
        }
        void SetFeatureEnabled(bool inEnabled)
        {
            MyDevice::GetInstance().m_core.clusterAccelerationStructureEnabled = inEnabled;
        }
        void SetClusterRevision(uint32_t inRevision)
        {
            MyDevice::GetInstance().m_core.clusterAccelerationStructureRevision = inRevision;
        }
        ~ClusterQueueState()
        {
            auto& device = MyDevice::GetInstance();
            DeviceCoreTestProbe::PhysicalDevice(device) = previousDevice;
            DeviceCoreTestProbe::Families(device) = previousIndices;
            device.m_core.clusterAccelerationStructureEnabled = previousFeature;
            device.m_core.clusterAccelerationStructureRevision = previousRevision;
        }
    };
    static void ValidateClusterQueue(const CommandBuffer& inBuffer, QueueFamilyType inQueue)
    {
        inBuffer._ValidateQueueCapabilities(inQueue);
    }
    struct ExternalBuffer
    {
        Buffer buffer;
        ExternalBuffer(uintptr_t inHandle, VkDeviceSize inSize, VkBufferUsageFlags inUsage,
            void* inMapped = nullptr, VkMemoryPropertyFlags inMemory = 0)
        {
            SetBorrowedBuffer(buffer, Handle<VkBuffer>(inHandle), inMapped);
            buffer.m_bufferInformation.size = inSize;
            buffer.m_bufferInformation.usage = inUsage;
            buffer.m_bufferInformation.memoryProperty = inMemory;
        }
        ~ExternalBuffer()
        {
            ClearBorrowedBuffer(buffer);
        }
    };
    static void PrepareBottom(BottomLevelAccelStruct& inResource,
        const BottomLevelAccelStructCreateInfo& inInfo, VkDeviceSize inBuildScratch = 512,
        VkDeviceSize inUpdateScratch = 128)
    {
        inResource.m_layout = BottomLevelAccelStruct::_Describe(inInfo);
        inResource.m_flags = inResource.m_layout.buildGeometryInfo.flags;
        inResource.m_memoryRequirements.accelerationStructureSize = 2048;
        inResource.m_memoryRequirements.buildScratchBufferSize = inBuildScratch;
        inResource.m_memoryRequirements.updateScratchBufferSize.reset();
        if (CONTAIN_BITS(inResource.m_flags, VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR))
            inResource.m_memoryRequirements.updateScratchBufferSize = inUpdateScratch;
        inResource.m_memoryRequirements.scratchAlignment = 256;
        inResource.m_storageAddress = reinterpret_cast<uintptr_t>(inResource.GetVkAccelerationStructure()) * 4096;
        inResource.m_accelStructReference = 32768;
    }
    static void PrepareTop(TopLevelAccelStruct& inResource, const TopLevelAccelStructCreateInfo& inInfo)
    {
        inResource.m_layout = TopLevelAccelStruct::_Describe(inInfo);
        inResource.m_flags = inResource.m_layout.buildGeometryInfo.flags;
        inResource.m_memoryRequirements.accelerationStructureSize = 2048;
        inResource.m_memoryRequirements.buildScratchBufferSize = 512;
        inResource.m_memoryRequirements.updateScratchBufferSize.reset();
        if (CONTAIN_BITS(inResource.m_flags, VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR))
            inResource.m_memoryRequirements.updateScratchBufferSize = 128;
        inResource.m_memoryRequirements.scratchAlignment = 256;
        inResource.m_storageAddress = reinterpret_cast<uintptr_t>(inResource.GetVkAccelerationStructure()) * 4096;
    }
    static void SetStorageAddress(BottomLevelAccelStruct& inResource, VkDeviceAddress inAddress)
    {
        inResource.m_storageAddress = inAddress;
    }
    static void RecordLast(const CommandBuffer& inBuffer)
    {
        inBuffer.m_commands.back()->Record(Handle<VkCommandBuffer>(1));
    }
    static void PrepareRendering(CommandBuffer& inBuffer)
    {
        inBuffer._PrepareRenderPassCommands();
    }
    static void UseGraphics(CommandBuffer& inBuffer, Resources& inResources)
    {
        inBuffer.m_graphicsProgram = &inResources.graphics;
    }
    static void UseCompute(CommandBuffer& inBuffer, Resources& inResources)
    {
        inBuffer.m_computeProgram = &inResources.compute;
    }
    static void UseRay(CommandBuffer& inBuffer, Resources& inResources)
    {
        inBuffer.m_rayTracingProgram = &inResources.ray;
    }
    static void ChangeSbt(Resources& inResources) { inResources.table.m_tables[0].offset = 1024; }
    static void Append(CommandBuffer& inBuffer, CommandBuffer&& inOther) { inBuffer._Append(std::move(inOther)); }
    static void AppendBorrowedCommands(CommandBuffer& inBuffer, const Command* const* inCommands, size_t inCount)
    {
        inBuffer._AppendCommands(inCommands, inCount);
    }
    static auto BatchSizes(const std::vector<CommandBuffer>& inBuffers) -> std::vector<size_t>
    {
        std::vector<size_t> sizes;
        for (const auto& batch : FrameSlot::_BuildRecordingBatches(inBuffers))
            sizes.push_back(batch.commands.size());
        return sizes;
    }
    template<typename T>
    static void Record(const T& inBuffer)
    {
        for (const Command* command : inBuffer.m_commands)
            command->Record(reinterpret_cast<VkCommandBuffer>(uintptr_t{ 1 }));
    }
};

namespace
{
    struct CapturedViewport
    {
        uint32_t index = 0;
        VkViewport viewport{};
        uint32_t calls = 0;
    };
    CapturedViewport viewportCapture;

    void VKAPI_PTR CaptureViewport(VkCommandBuffer, uint32_t inFirst, uint32_t inCount, const VkViewport* inViewports)
    {
        CHECK_TRUE(inCount == 1, "SetViewport must record one viewport!");
        viewportCapture.index = inFirst;
        viewportCapture.viewport = inViewports[0];
        ++viewportCapture.calls;
    }

    void TestFlattenedViewportIsDeferred()
    {
        const auto previous = vkCmdSetViewport;
        vkCmdSetViewport = CaptureViewport;
        try
        {
            CommandBuffer buffer;
            viewportCapture = {};
            buffer.SetViewport(1.f, 2.f, 30.f, -40.f, 0.25f, 0.75f, 3);
            CHECK_TRUE(viewportCapture.calls == 0, "Enqueuing a viewport must not call Vulkan!");
            CommandBuffer moved(std::move(buffer));
            CommandBufferTestProbe::Record(moved);
            CHECK_TRUE(viewportCapture.calls == 1 && viewportCapture.index == 3,
                "Viewport index must survive moving the command buffer!");
            const auto& viewport = viewportCapture.viewport;
            CHECK_TRUE(viewport.x == 1.f && viewport.y == 2.f && viewport.width == 30.f &&
                viewport.height == -40.f && viewport.minDepth == 0.25f && viewport.maxDepth == 0.75f,
                "Viewport fields must preserve the supplied scalar parameters!");
        }
        catch (...)
        {
            vkCmdSetViewport = previous;
            throw;
        }
        vkCmdSetViewport = previous;
    }
}


namespace
{
    template<typename T>
    struct ScopedFunction
    {
        T& target;
        T previous;
        ScopedFunction(T& inTarget, T inReplacement) : target(inTarget), previous(inTarget) { target = inReplacement; }
        ~ScopedFunction() { target = previous; }
        ScopedFunction(const ScopedFunction&) = delete;
        auto operator=(const ScopedFunction&) -> ScopedFunction& = delete;
    };

    struct Capture
    {
        std::vector<std::string> order;
        uint32_t index = 0;
        VkRect2D rect{};
        VkBuffer srcBuffer{}, dstBuffer{};
        VkBufferCopy bufferCopy{};
        std::vector<uint8_t> bytes;
        VkPipelineLayout layout{};
        VkShaderStageFlags stages = 0;
        uint32_t offset = 0;
        std::vector<VkClearColorValue> colors;
        std::vector<VkImageSubresourceRange> ranges;
        VkClearDepthStencilValue depth{};
        std::vector<VkRenderPassBeginInfo> begins;
        std::vector<std::vector<VkClearValue>> beginValues;
        std::vector<VkImageCopy> imageCopies;
        std::vector<VkBufferImageCopy> bufferImageCopies;
        std::vector<VkBufferImageCopy> uploads;
        std::vector<VkImageBlit> blits;
        std::vector<VkImageResolve> resolves;
        VkImage srcImage{}, dstImage{};
        VkImageLayout srcLayout{}, dstLayout{};
        VkFilter filter{};
        std::array<uint32_t, 5> arguments{};
        int32_t vertexOffset = 0;
        std::vector<VkBuffer> vertexBuffers;
        std::vector<VkDeviceSize> vertexOffsets;
        VkIndexType indexType{};
        uint32_t fillValue = 0;
        VkDeviceSize byteOffset = 0, byteSize = 0;
        std::array<VkStridedDeviceAddressRegionKHR, 4> sbt{};
        std::vector<VkAccelerationStructureBuildGeometryInfoKHR> builds;
        std::vector<std::vector<VkAccelerationStructureGeometryKHR>> geometries;
        std::vector<std::vector<VkAccelerationStructureBuildRangeInfoKHR>> buildRanges;
        std::vector<VkCopyAccelerationStructureInfoKHR> asCopies;
    };
    Capture capture;

    template<typename F>
    void ExpectRejected(CommandBuffer& inBuffer, F&& inCall,
        std::source_location where = std::source_location::current())
    {
        const auto before = CommandBufferTestProbe::Count(inBuffer);
        bool threw = false;
        try { inCall(); }
        catch (const std::runtime_error&) { threw = true; }
        CHECK_TRUE(threw, std::format("Invalid command must be rejected at line {}!", where.line()));
        CHECK_TRUE(CommandBufferTestProbe::Count(inBuffer) == before, "Rejected command must not modify the stream!");
    }

    void VKAPI_PTR CaptureScissor(VkCommandBuffer, uint32_t inFirst, uint32_t inCount, const VkRect2D* inRects)
    {
        CHECK_TRUE(inCount == 1, "One scissor expected!");
        capture.order.push_back("scissor");
        capture.index = inFirst;
        capture.rect = inRects[0];
    }
    void VKAPI_PTR CaptureCopyBuffer(VkCommandBuffer, VkBuffer inSrc, VkBuffer inDst,
        uint32_t inCount, const VkBufferCopy* inRegions)
    {
        CHECK_TRUE(inCount == 1, "One copy region expected!");
        capture.order.push_back("copy");
        capture.srcBuffer = inSrc;
        capture.dstBuffer = inDst;
        capture.bufferCopy = inRegions[0];
    }
    void VKAPI_PTR CaptureUpdate(VkCommandBuffer, VkBuffer inDst, VkDeviceSize inOffset,
        VkDeviceSize inSize, const void* inData)
    {
        capture.order.push_back("update");
        capture.dstBuffer = inDst;
        capture.byteOffset = inOffset;
        const auto* bytes = static_cast<const uint8_t*>(inData);
        capture.bytes.assign(bytes, bytes + static_cast<size_t>(inSize));
    }
    void VKAPI_PTR CapturePush(VkCommandBuffer, VkPipelineLayout inLayout, VkShaderStageFlags inStages,
        uint32_t inOffset, uint32_t inSize, const void* inData)
    {
        capture.order.push_back("push");
        capture.layout = inLayout;
        capture.stages = inStages;
        capture.offset = inOffset;
        const auto* bytes = static_cast<const uint8_t*>(inData);
        capture.bytes.assign(bytes, bytes + inSize);
    }
    void VKAPI_PTR CaptureColor(VkCommandBuffer, VkImage inImage, VkImageLayout inLayout,
        const VkClearColorValue* inColor, uint32_t inCount, const VkImageSubresourceRange* inRanges)
    {
        CHECK_TRUE(inCount == 1, "One image clear range expected!");
        capture.order.push_back("color");
        capture.dstImage = inImage;
        capture.dstLayout = inLayout;
        capture.colors.push_back(*inColor);
        capture.ranges.push_back(inRanges[0]);
    }
    void VKAPI_PTR CaptureDepth(VkCommandBuffer, VkImage, VkImageLayout,
        const VkClearDepthStencilValue* inDepth, uint32_t inCount, const VkImageSubresourceRange* inRanges)
    {
        CHECK_TRUE(inCount == 1, "One depth clear range expected!");
        capture.order.push_back("depth");
        capture.depth = *inDepth;
        capture.ranges.push_back(inRanges[0]);
    }
    void VKAPI_PTR CaptureBegin(VkCommandBuffer, const VkRenderPassBeginInfo* inInfo, VkSubpassContents inContents)
    {
        CHECK_TRUE(inContents == VK_SUBPASS_CONTENTS_INLINE, "Inline render pass expected!");
        capture.order.push_back("begin");
        capture.begins.push_back(*inInfo);
        capture.beginValues.emplace_back(inInfo->pClearValues, inInfo->pClearValues + inInfo->clearValueCount);
    }
    void VKAPI_PTR CaptureEnd(VkCommandBuffer) { capture.order.push_back("end"); }
    void VKAPI_PTR CaptureNext(VkCommandBuffer, VkSubpassContents) { capture.order.push_back("next"); }
    void VKAPI_PTR CaptureVertex(VkCommandBuffer, uint32_t inFirst, uint32_t inCount,
        const VkBuffer* inBuffers, const VkDeviceSize* inOffsets)
    {
        capture.order.push_back("vertex");
        capture.index = inFirst;
        capture.vertexBuffers.assign(inBuffers, inBuffers + inCount);
        capture.vertexOffsets.assign(inOffsets, inOffsets + inCount);
    }
    void VKAPI_PTR CaptureIndex(VkCommandBuffer, VkBuffer inBuffer, VkDeviceSize inOffset, VkIndexType inType)
    {
        capture.order.push_back("index");
        capture.srcBuffer = inBuffer;
        capture.byteOffset = inOffset;
        capture.indexType = inType;
    }
    void VKAPI_PTR CaptureDraw(VkCommandBuffer, uint32_t inCount, uint32_t inInstances, uint32_t inFirst, uint32_t inInstance)
    {
        capture.order.push_back("draw");
        capture.arguments = { inCount, inInstances, inFirst, inInstance, 0 };
    }
    void VKAPI_PTR CaptureDrawIndexed(VkCommandBuffer, uint32_t inCount, uint32_t inInstances, uint32_t inFirst,
        int32_t inVertexOffset, uint32_t inInstance)
    {
        capture.order.push_back("indexed");
        capture.arguments = { inCount, inInstances, inFirst, inInstance, 0 };
        capture.vertexOffset = inVertexOffset;
    }
    void VKAPI_PTR CaptureDrawIndirect(VkCommandBuffer, VkBuffer inBuffer, VkDeviceSize inOffset,
        uint32_t inCount, uint32_t inStride)
    {
        capture.order.push_back("indirect");
        capture.srcBuffer = inBuffer;
        capture.byteOffset = inOffset;
        capture.arguments = { inCount, inStride, 0, 0, 0 };
    }
    void VKAPI_PTR CaptureDrawIndexedIndirect(VkCommandBuffer b, VkBuffer inBuffer, VkDeviceSize inOffset,
        uint32_t inCount, uint32_t inStride)
    {
        CaptureDrawIndirect(b, inBuffer, inOffset, inCount, inStride);
        capture.order.back() = "indexedIndirect";
    }
    void VKAPI_PTR CaptureDispatch(VkCommandBuffer, uint32_t inX, uint32_t inY, uint32_t inZ)
    {
        capture.order.push_back("dispatch");
        capture.arguments = { inX, inY, inZ, 0, 0 };
    }
    void VKAPI_PTR CaptureDispatchIndirect(VkCommandBuffer, VkBuffer inBuffer, VkDeviceSize inOffset)
    {
        capture.order.push_back("dispatchIndirect");
        capture.srcBuffer = inBuffer;
        capture.byteOffset = inOffset;
    }
    void VKAPI_PTR CaptureFill(VkCommandBuffer, VkBuffer inBuffer, VkDeviceSize inOffset, VkDeviceSize inSize, uint32_t inValue)
    {
        capture.order.push_back("fill");
        capture.dstBuffer = inBuffer;
        capture.byteOffset = inOffset;
        capture.byteSize = inSize;
        capture.fillValue = inValue;
    }
    void VKAPI_PTR CaptureImageCopy(VkCommandBuffer, VkImage inSrc, VkImageLayout inSrcLayout,
        VkImage inDst, VkImageLayout inDstLayout, uint32_t inCount, const VkImageCopy* inRegions)
    {
        capture.order.push_back("imageCopy");
        capture.srcImage = inSrc; capture.dstImage = inDst;
        capture.srcLayout = inSrcLayout; capture.dstLayout = inDstLayout;
        capture.imageCopies.assign(inRegions, inRegions + inCount);
    }
    void VKAPI_PTR CaptureBufferToImage(VkCommandBuffer, VkBuffer inSrc, VkImage inDst,
        VkImageLayout inLayout, uint32_t inCount, const VkBufferImageCopy* inRegions)
    {
        capture.order.push_back("bufferToImage");
        capture.srcBuffer = inSrc; capture.dstImage = inDst; capture.dstLayout = inLayout;
        capture.uploads.assign(inRegions, inRegions + inCount);
    }
    void VKAPI_PTR CaptureImageToBuffer(VkCommandBuffer, VkImage inSrc, VkImageLayout inLayout,
        VkBuffer inDst, uint32_t inCount, const VkBufferImageCopy* inRegions)
    {
        capture.order.push_back("imageToBuffer");
        capture.srcImage = inSrc; capture.dstBuffer = inDst; capture.srcLayout = inLayout;
        capture.bufferImageCopies.assign(inRegions, inRegions + inCount);
    }
    void VKAPI_PTR CaptureBlit(VkCommandBuffer, VkImage inSrc, VkImageLayout inSrcLayout,
        VkImage inDst, VkImageLayout inDstLayout, uint32_t inCount, const VkImageBlit* inRegions, VkFilter inFilter)
    {
        capture.order.push_back("blit");
        capture.srcImage = inSrc; capture.dstImage = inDst;
        capture.srcLayout = inSrcLayout; capture.dstLayout = inDstLayout;
        capture.blits.assign(inRegions, inRegions + inCount);
        capture.filter = inFilter;
    }
    void VKAPI_PTR CaptureResolve(VkCommandBuffer, VkImage inSrc, VkImageLayout inSrcLayout,
        VkImage inDst, VkImageLayout inDstLayout, uint32_t inCount, const VkImageResolve* inRegions)
    {
        capture.order.push_back("resolve");
        capture.srcImage = inSrc; capture.dstImage = inDst;
        capture.srcLayout = inSrcLayout; capture.dstLayout = inDstLayout;
        capture.resolves.assign(inRegions, inRegions + inCount);
    }
    auto VKAPI_PTR CaptureAddress(VkDevice, const VkBufferDeviceAddressInfo*) -> VkDeviceAddress { return 4096; }
    void VKAPI_PTR CaptureTrace(VkCommandBuffer, const VkStridedDeviceAddressRegionKHR* inRaygen,
        const VkStridedDeviceAddressRegionKHR* inMiss, const VkStridedDeviceAddressRegionKHR* inHit,
        const VkStridedDeviceAddressRegionKHR* inCallable, uint32_t inWidth, uint32_t inHeight, uint32_t inDepth)
    {
        capture.order.push_back("trace");
        capture.sbt = { *inRaygen, *inMiss, *inHit, *inCallable };
        capture.arguments = { inWidth, inHeight, inDepth, 0, 0 };
    }
    void VKAPI_PTR CaptureBuild(VkCommandBuffer, uint32_t inCount,
        const VkAccelerationStructureBuildGeometryInfoKHR* inInfos,
        const VkAccelerationStructureBuildRangeInfoKHR* const* inRanges)
    {
        capture.order.push_back("build");
        capture.builds.insert(capture.builds.end(), inInfos, inInfos + inCount);
        for (uint32_t i = 0; i < inCount; ++i)
        {
            capture.geometries.emplace_back(inInfos[i].pGeometries, inInfos[i].pGeometries + inInfos[i].geometryCount);
            capture.buildRanges.emplace_back(inRanges[i], inRanges[i] + inInfos[i].geometryCount);
        }
    }
    void VKAPI_PTR CaptureAsCopy(VkCommandBuffer, const VkCopyAccelerationStructureInfoKHR* inInfo)
    {
        capture.order.push_back("asCopy");
        capture.asCopies.push_back(*inInfo);
    }
}


namespace
{
    void TestScalarRegionsAndOwnedBytes()
    {
        CommandBufferTestProbe::Resources resources;
        ScopedFunction scissor(vkCmdSetScissor, &CaptureScissor);
        ScopedFunction copy(vkCmdCopyBuffer, &CaptureCopyBuffer);
        ScopedFunction update(vkCmdUpdateBuffer, &CaptureUpdate);
        capture = {};
        CommandBuffer buffer;
        buffer.SetScissor(7, 9, 320, 240, 2);
        buffer.CopyBuffer(resources.src, resources.dst, 12, 36, 64);
        std::array<uint8_t, 8> data{ 1, 2, 3, 4, 5, 6, 7, 8 };
        buffer.UpdateBuffer(resources.dst, 20, data.size(), data.data());
        data.fill(0);
        CHECK_TRUE(capture.order.empty(), "Commands must be deferred!");
        CommandBuffer moved;
        CommandBufferTestProbe::Append(moved, std::move(buffer));
        CHECK_TRUE(CommandBufferTestProbe::Count(buffer) == 0, "Append must consume the source stream!");
        CommandBufferTestProbe::Record(moved);
        CHECK_TRUE(capture.order == std::vector<std::string>({ "scissor", "copy", "update" }), "Command order changed!");
        CHECK_TRUE(capture.index == 2 && capture.rect.offset.x == 7 && capture.rect.offset.y == 9 &&
            capture.rect.extent.width == 320 && capture.rect.extent.height == 240, "Scissor mapping is wrong!");
        CHECK_TRUE(capture.srcBuffer == CommandBufferTestProbe::Handle<VkBuffer>(101) &&
            capture.dstBuffer == CommandBufferTestProbe::Handle<VkBuffer>(102) &&
            capture.bufferCopy.srcOffset == 12 && capture.bufferCopy.dstOffset == 36 &&
            capture.bufferCopy.size == 64, "CopyBuffer scalar mapping is wrong!");
        CHECK_TRUE(capture.byteOffset == 20 && capture.bytes == std::vector<uint8_t>({ 1, 2, 3, 4, 5, 6, 7, 8 }),
            "UpdateBuffer must own its input bytes!");
    }

    void TestPushConstantSnapshotAndValidation()
    {
        CommandBufferTestProbe::Resources resources;
        ScopedFunction push(vkCmdPushConstants, &CapturePush);
        capture = {};
        CommandBuffer buffer;
        std::array<uint8_t, 4> data{ 9, 8, 7, 6 };
        buffer.PushConstants(resources.layout, VK_SHADER_STAGE_COMPUTE_BIT, 12, 4, data.data());
        data.fill(0);
        ExpectRejected(buffer, [&] { buffer.PushConstants(resources.layout, VK_SHADER_STAGE_COMPUTE_BIT, 1, 4, data.data()); });
        ExpectRejected(buffer, [&] { buffer.PushConstants(resources.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 3, data.data()); });
        ExpectRejected(buffer, [&] { buffer.PushConstants(resources.layout, 0, 0, 4, data.data()); });
        ExpectRejected(buffer, [&] { buffer.PushConstants(resources.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, nullptr); });
        CommandBufferTestProbe::Record(buffer);
        CHECK_TRUE(capture.layout == CommandBufferTestProbe::Handle<VkPipelineLayout>(303) &&
            capture.stages == VK_SHADER_STAGE_COMPUTE_BIT && capture.offset == 12 &&
            capture.bytes == std::vector<uint8_t>({ 9, 8, 7, 6 }), "PushConstants must snapshot bytes and layout!");
    }

    void TestImageClearTypesAndRanges()
    {
        CommandBufferTestProbe::Resources resources;
        ScopedFunction color(vkCmdClearColorImage, &CaptureColor);
        ScopedFunction depth(vkCmdClearDepthStencilImage, &CaptureDepth);
        capture = {};
        CommandBuffer buffer;
        buffer.ClearColorImage(resources.image, VK_IMAGE_LAYOUT_GENERAL, 0.25f, 0.5f, 0.75f, 1.f);
        buffer.ClearColorImage(resources.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            int32_t{-1}, int32_t{-2}, int32_t{3}, int32_t{4}, 1, 2, 3, 2);
        buffer.ClearColorImage(resources.image, VK_IMAGE_LAYOUT_GENERAL, 1u, 2u, 0xFFFFFFFFu, 4u);
        buffer.ClearDepthStencilImage(resources.otherImage, VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0.125f, 29, 2, 3, 1, 4);
        ExpectRejected(buffer, [&] { buffer.ClearColorImage(resources.image, VK_IMAGE_LAYOUT_GENERAL, 0.f, 0.f, 0.f, 1.f, 8); });
        ExpectRejected(buffer, [&] { buffer.ClearDepthStencilImage(resources.otherImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT); });
        CommandBufferTestProbe::Record(buffer);
        CHECK_TRUE(capture.colors.size() == 3 && capture.colors[0].float32[0] == 0.25f &&
            capture.colors[0].float32[1] == 0.5f && capture.colors[0].float32[2] == 0.75f &&
            capture.colors[0].float32[3] == 1.f && capture.colors[1].int32[0] == -1 &&
            capture.colors[1].int32[1] == -2 && capture.colors[1].int32[2] == 3 && capture.colors[1].int32[3] == 4 &&
            capture.colors[2].uint32[0] == 1 && capture.colors[2].uint32[1] == 2 &&
            capture.colors[2].uint32[2] == 0xFFFFFFFFu && capture.colors[2].uint32[3] == 4,
            "Color clear overload selected the wrong representation!");
        CHECK_TRUE(capture.ranges[0].aspectMask == VK_IMAGE_ASPECT_COLOR_BIT &&
            capture.ranges[0].baseMipLevel == 0 && capture.ranges[0].levelCount == VK_REMAINING_MIP_LEVELS &&
            capture.ranges[0].baseArrayLayer == 0 && capture.ranges[0].layerCount == VK_REMAINING_ARRAY_LAYERS,
            "Default image clear range is wrong!");
        CHECK_TRUE(capture.ranges[1].baseMipLevel == 1 && capture.ranges[1].levelCount == 2 &&
            capture.ranges[1].baseArrayLayer == 3 && capture.ranges[1].layerCount == 2, "Explicit color range is wrong!");
        CHECK_TRUE(capture.depth.depth == 0.125f && capture.depth.stencil == 29 &&
            capture.ranges[3].baseMipLevel == 2 && capture.ranges[3].levelCount == 3 &&
            capture.ranges[3].baseArrayLayer == 1 && capture.ranges[3].layerCount == 4 &&
            capture.ranges[3].aspectMask == (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT),
            "Depth/stencil clear mapping is wrong!");
        buffer.ClearDepthStencilImage(resources.otherImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_DEPTH_BIT);
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.depth.depth == 1.f && capture.depth.stencil == 0 &&
            capture.ranges.back().levelCount == VK_REMAINING_MIP_LEVELS &&
            capture.ranges.back().layerCount == VK_REMAINING_ARRAY_LAYERS,
            "Depth/stencil clear defaults are wrong!");
    }

    void TestRenderPassScalars()
    {
        CommandBufferTestProbe::NativeRenderTargetHooks native;
        ScopedFunction begin(vkCmdBeginRenderPass, &CaptureBegin);
        ScopedFunction next(vkCmdNextSubpass, &CaptureNext);
        ScopedFunction end(vkCmdEndRenderPass, &CaptureEnd);
        capture = {};
        CommandBuffer buffer;
        {
            CommandBufferTestProbe::Resources resources;
            buffer.BeginRenderPass(resources.pass, resources.framebuffer, 3, 4, 100, 200);
            ExpectRejected(buffer, [&] { buffer.BeginRenderPass(resources.pass, resources.framebuffer, 0, 0, 1, 1); });
            ExpectRejected(buffer, [&] { buffer.EndRenderPass(); });
            buffer.NextSubpass();
            ExpectRejected(buffer, [&] { buffer.NextSubpass(); });
            buffer.EndRenderPass();
            std::array<VkClearValue, 1> overrides{};
            overrides[0].depthStencil = { 0.125f, 23 };
            buffer.BeginRenderPass(resources.pass, resources.framebuffer, 8, 9, 20, 30, overrides);
            overrides[0].depthStencil = {};
            resources.framebuffer.Reset();
            buffer.NextSubpass();
            buffer.EndRenderPass();
        }
        CHECK_TRUE(native.renderPassCreates == 0 && native.framebufferCreates == 0 && capture.order.empty(),
            "Finalization and render-pass enqueue must make no native rendering calls!");
        CommandBuffer moved(std::move(buffer));
        CommandBuffer appended;
        CommandBufferTestProbe::Append(appended, std::move(moved));
        CHECK_TRUE(native.renderPassCreates == 0 && native.framebufferCreates == 0,
            "Moving and appending render-pass descriptions must not create native resources!");
        CommandBufferTestProbe::PrepareRendering(appended);
        CHECK_TRUE(native.renderPassCreates == 1 && native.framebufferCreates == 1 && capture.order.empty(),
            "Preparation must create and cache native rendering resources without recording commands!");
        CommandBufferTestProbe::PrepareRendering(appended);
        CHECK_TRUE(native.renderPassCreates == 1 && native.framebufferCreates == 1,
            "Repeated preparation must reuse the native rendering cache!");
        CommandBufferTestProbe::Record(appended);
        CHECK_TRUE(capture.begins.size() == 2 && capture.begins[0].renderPass == CommandBufferTestProbe::Handle<VkRenderPass>(301) &&
            capture.begins[0].framebuffer == CommandBufferTestProbe::Handle<VkFramebuffer>(302) &&
            capture.begins[0].renderArea.offset.x == 3 && capture.begins[0].renderArea.offset.y == 4 &&
            capture.begins[0].renderArea.extent.width == 100 && capture.begins[0].renderArea.extent.height == 200,
            "Prepared render-pass handles and rectangle mapping are wrong!");
        CHECK_TRUE(capture.beginValues[0][0].color.float32[0] == 0.25f &&
            capture.beginValues[1][0].depthStencil.depth == 0.125f &&
            capture.beginValues[1][0].depthStencil.stencil == 23, "RenderPass clear defaults/overrides must be copied!");
        CHECK_TRUE(capture.order == std::vector<std::string>({ "begin", "next", "end", "begin", "next", "end" }),
            "RenderPass command ordering changed!");
        CHECK_TRUE(native.renderPassCreates == 1 && native.framebufferCreates == 1,
            "Recording prepared rendering commands must perform no native creation!");
    }

    void TestDrawDispatchAndBindings()
    {
        CommandBufferTestProbe::Resources resources;
        ScopedFunction vertex(vkCmdBindVertexBuffers, &CaptureVertex);
        ScopedFunction index(vkCmdBindIndexBuffer, &CaptureIndex);
        ScopedFunction draw(vkCmdDraw, &CaptureDraw);
        ScopedFunction indexed(vkCmdDrawIndexed, &CaptureDrawIndexed);
        ScopedFunction indirect(vkCmdDrawIndirect, &CaptureDrawIndirect);
        ScopedFunction indexedIndirect(vkCmdDrawIndexedIndirect, &CaptureDrawIndexedIndirect);
        ScopedFunction dispatch(vkCmdDispatch, &CaptureDispatch);
        ScopedFunction dispatchIndirect(vkCmdDispatchIndirect, &CaptureDispatchIndirect);
        capture = {};
        CommandBuffer buffer;
        std::array<const Buffer*, 2> inputs{ &resources.src, &resources.dst };
        std::array<VkDeviceSize, 2> offsets{ 16, 32 };
        buffer.BindVertexBuffers(3, inputs, offsets);
        inputs.fill(nullptr);
        offsets.fill(0);
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.index == 3 && capture.vertexBuffers == std::vector<VkBuffer>({
            CommandBufferTestProbe::Handle<VkBuffer>(101), CommandBufferTestProbe::Handle<VkBuffer>(102) }) &&
            capture.vertexOffsets == std::vector<VkDeviceSize>({ 16, 32 }), "Vertex bindings must own input arrays!");
        buffer.BindIndexBuffer(resources.src, 24, VK_INDEX_TYPE_UINT16);
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.byteOffset == 24 && capture.indexType == VK_INDEX_TYPE_UINT16, "Index binding mapping is wrong!");
        ExpectRejected(buffer, [&] { buffer.Draw(3); });
        ExpectRejected(buffer, [&] { buffer.Dispatch(1); });
        buffer.BeginRenderPass(resources.pass, resources.framebuffer, 0, 0, 64, 64);
        ExpectRejected(buffer, [&] { buffer.DrawIndexed(3); });
        CommandBufferTestProbe::UseGraphics(buffer, resources);
        buffer.Draw(9, 2, 3, 4);
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.arguments == std::to_array<uint32_t>({ 9, 2, 3, 4, 0 }), "Draw fields are wrong!");
        buffer.Draw(3);
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.arguments == std::to_array<uint32_t>({ 3, 1, 0, 0, 0 }), "Draw defaults are wrong!");
        buffer.DrawIndexed(11, 3, 4, -5, 6);
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.arguments == std::to_array<uint32_t>({ 11, 3, 4, 6, 0 }) &&
            capture.vertexOffset == -5, "DrawIndexed signed vertex offset is wrong!");
        buffer.DrawIndirect(resources.src, 16, 2, 32);
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.arguments[0] == 2 && capture.arguments[1] == 32 && capture.byteOffset == 16,
            "DrawIndirect fields are wrong!");
        buffer.DrawIndexedIndirect(resources.src, 20);
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.order.back() == "indexedIndirect" && capture.arguments[0] == 1 &&
            capture.arguments[1] == 20 && capture.byteOffset == 20, "DrawIndexedIndirect defaults are wrong!");
        ExpectRejected(buffer, [&] { buffer.DrawIndirect(resources.src, 2); });
        ExpectRejected(buffer, [&] { buffer.Dispatch(1); });
        ExpectRejected(buffer, [&] { buffer.CopyBuffer(resources.src, resources.dst, 0, 0, 4); });
        buffer.NextSubpass();
        ExpectRejected(buffer, [&] { buffer.Draw(3); });
        buffer.EndRenderPass();
        CommandBufferTestProbe::UseCompute(buffer, resources);
        buffer.Dispatch(7);
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.arguments == std::to_array<uint32_t>({ 7, 1, 1, 0, 0 }), "Dispatch defaults are wrong!");
        buffer.Dispatch(2, 3, 4);
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.arguments == std::to_array<uint32_t>({ 2, 3, 4, 0, 0 }), "Explicit dispatch dimensions are wrong!");
        buffer.DispatchIndirect(resources.src, 40);
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.order.back() == "dispatchIndirect" && capture.byteOffset == 40,
            "DispatchIndirect fields are wrong!");
    }

    void TestImageTransferSnapshotsAndFill()
    {
        CommandBufferTestProbe::Resources resources;
        ScopedFunction copy(vkCmdCopyImage, &CaptureImageCopy);
        ScopedFunction toImage(vkCmdCopyBufferToImage, &CaptureBufferToImage);
        ScopedFunction toBuffer(vkCmdCopyImageToBuffer, &CaptureImageToBuffer);
        ScopedFunction blit(vkCmdBlitImage, &CaptureBlit);
        ScopedFunction resolve(vkCmdResolveImage, &CaptureResolve);
        ScopedFunction fill(vkCmdFillBuffer, &CaptureFill);
        capture = {};
        CommandBuffer buffer;
        std::array<VkImageCopy, 1> regions{};
        regions[0].srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 2, 1, 3 };
        regions[0].dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 1, 2, 3 };
        regions[0].srcOffset = { 4, 5, 6 };
        regions[0].dstOffset = { 7, 8, 9 };
        regions[0].extent = { 10, 11, 12 };
        buffer.CopyImage(resources.image, VK_IMAGE_LAYOUT_GENERAL, resources.otherImage,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, regions);
        regions[0] = {};
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.srcImage == CommandBufferTestProbe::Handle<VkImage>(201) &&
            capture.dstImage == CommandBufferTestProbe::Handle<VkImage>(202) &&
            capture.srcLayout == VK_IMAGE_LAYOUT_GENERAL && capture.dstLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
            capture.imageCopies[0].srcSubresource.mipLevel == 2 && capture.imageCopies[0].dstSubresource.baseArrayLayer == 2 &&
            capture.imageCopies[0].srcOffset.z == 6 && capture.imageCopies[0].dstOffset.x == 7 &&
            capture.imageCopies[0].extent.height == 11, "CopyImage must own region arrays!");
        std::array<VkBufferImageCopy, 1> bufferRegions{};
        bufferRegions[0].bufferOffset = 44;
        bufferRegions[0].imageExtent = { 3, 4, 5 };
        buffer.CopyBufferToImage(resources.src, resources.otherImage, VK_IMAGE_LAYOUT_GENERAL, bufferRegions);
        buffer.CopyImageToBuffer(resources.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, resources.dst, bufferRegions);
        bufferRegions[0] = {};
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.srcImage == CommandBufferTestProbe::Handle<VkImage>(201) &&
            capture.dstBuffer == CommandBufferTestProbe::Handle<VkBuffer>(102) &&
            capture.bufferImageCopies[0].bufferOffset == 44 && capture.bufferImageCopies[0].imageExtent.depth == 5,
            "CopyImageToBuffer must own region arrays!");
        std::array<VkImageBlit, 1> blits{};
        blits[0].srcOffsets[1] = { 9, 8, 7 };
        buffer.BlitImage(resources.image, VK_IMAGE_LAYOUT_GENERAL, resources.otherImage,
            VK_IMAGE_LAYOUT_GENERAL, blits, VK_FILTER_NEAREST);
        blits[0] = {};
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.blits[0].srcOffsets[1].z == 7 && capture.filter == VK_FILTER_NEAREST, "Blit region/filter changed!");
        std::array<VkImageResolve, 1> resolves{};
        resolves[0].extent = { 8, 6, 1 };
        buffer.ResolveImage(resources.image, VK_IMAGE_LAYOUT_GENERAL, resources.otherImage, VK_IMAGE_LAYOUT_GENERAL, resolves);
        resolves[0] = {};
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.resolves[0].extent.width == 8 && capture.resolves[0].extent.height == 6, "Resolve region changed!");
        buffer.FillBuffer(resources.dst, 8, VK_WHOLE_SIZE, 0x12345678);
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.byteOffset == 8 && capture.byteSize == VK_WHOLE_SIZE &&
            capture.fillValue == 0x12345678, "FillBuffer must preserve VK_WHOLE_SIZE and the data word!");
        capture = {};
        CommandBufferTestProbe::Record(buffer);
        CHECK_TRUE(capture.order == std::vector<std::string>({
            "imageCopy", "bufferToImage", "imageToBuffer", "blit", "resolve", "fill" }) &&
            capture.uploads.size() == 1 && capture.uploads[0].bufferOffset == 44 &&
            capture.uploads[0].imageExtent.width == 3 && capture.uploads[0].imageExtent.height == 4 &&
            capture.uploads[0].imageExtent.depth == 5, "CopyBufferToImage must snapshot its regions and preserve ordering!");
        ExpectRejected(buffer, [&] { buffer.CopyImage(resources.image, VK_IMAGE_LAYOUT_GENERAL,
            resources.otherImage, VK_IMAGE_LAYOUT_GENERAL, {}); });
        ExpectRejected(buffer, [&] { buffer.CopyBuffer(resources.src, resources.dst, 1024 * 1024, 0, 1); });
        ExpectRejected(buffer, [&] { buffer.FillBuffer(resources.dst, 1, 4, 0); });
        ExpectRejected(buffer, [&] { buffer.UpdateBuffer(resources.dst, 0, 65540, "data"); });
    }
}


namespace
{
    constexpr VkBufferUsageFlags asInputUsage =
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    constexpr VkBufferUsageFlags asScratchUsage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    uint32_t asAddressQueries = 0;
    uint32_t asSizeQueries = 0;
    uint32_t asPropertyQueries = 0;

    auto VKAPI_PTR CaptureAsAddress(VkDevice, const VkBufferDeviceAddressInfo*) -> VkDeviceAddress
    {
        ++asAddressQueries;
        return 4096;
    }
    void VKAPI_PTR CaptureAsProperties(VkPhysicalDevice, VkPhysicalDeviceProperties2* inProperties)
    {
        ++asPropertyQueries;
        auto* properties = static_cast<VkPhysicalDeviceAccelerationStructurePropertiesKHR*>(inProperties->pNext);
        CHECK_TRUE(properties && properties->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR,
            "AS creation must query acceleration structure properties!");
        properties->maxGeometryCount = 16;
        properties->maxPrimitiveCount = 1000000;
        properties->maxInstanceCount = 1024;
        properties->minAccelerationStructureScratchOffsetAlignment = 256;
    }
    struct SizeQueryStop : std::runtime_error { SizeQueryStop() : std::runtime_error("Stop before GPU allocation") {} };
    void VKAPI_PTR CaptureAsSizes(VkDevice, VkAccelerationStructureBuildTypeKHR inType,
        const VkAccelerationStructureBuildGeometryInfoKHR*, const uint32_t*,
        VkAccelerationStructureBuildSizesInfoKHR*)
    {
        ++asSizeQueries;
        CHECK_TRUE(inType == VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, "Only device builds were requested!");
        throw SizeQueryStop{};
    }

    auto TriangleCapacity(uint32_t triangles = 4, uint32_t vertices = 12) -> BottomLevelAccelStructCreateInfo
    {
        AccelStructTriangleGeometryLimits limits;
        limits.SetMaxTriangleCount(triangles);
        limits.SetMaxVertexCount(vertices);
        BottomLevelAccelStructCreateInfo info;
        info.SetTriangles(std::span(&limits, 1));
        info.CustomizeBuildFlags(VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR);
        return info;
    }

    auto TriangleTask(const BottomLevelAccelStruct& target, VkDeviceAddress scratch = 8192)
        -> BuildAccelStructCommandInput
    {
        AccelStructTriangleBuildInfo geometry;
        geometry.SetVertexBuffer(4096, 6);
        geometry.SetTriangleCount(2);
        BuildAccelStructCommandInput input;
        input.SetTrianglesTarget(target, std::span(&geometry, 1));
        input.SetScratchAddress(scratch);
        return input;
    }

    void TestObjectBlasCommandsUseExternalBuffersAndSnapshots()
    {
        CommandBufferTestProbe::Resources resources;
        ScopedFunction build(vkCmdBuildAccelerationStructuresKHR, &CaptureBuild);
        ScopedFunction address(vkGetBufferDeviceAddress, &CaptureAsAddress);
        ScopedFunction sizes(vkGetAccelerationStructureBuildSizesKHR, &CaptureAsSizes);
        ScopedFunction properties(vkGetPhysicalDeviceProperties2, &CaptureAsProperties);
        asAddressQueries = asSizeQueries = asPropertyQueries = 0;
        auto info = TriangleCapacity();
        CommandBufferTestProbe::PrepareBottom(resources.bottomSrc, info);
        CommandBufferTestProbe::PrepareBottom(resources.bottomDst, info);
        auto input = TriangleTask(resources.bottomDst);
        CHECK_TRUE(input.GetMemoryRequirements().buildScratchBufferSize == 512);
        CommandBuffer commands;
        commands.BuildAccelerationStructuresKHR(std::span(&input, 1));
        input.CustomizeSourceAccelStruct(resources.bottomSrc);
        input.SetScratchAddress(8704);
        commands.BuildAccelerationStructuresKHR(std::span(&input, 1));
        input.CustomizeSourceAccelStruct(resources.bottomDst);
        commands.BuildAccelerationStructuresKHR(std::span(&input, 1));
        input = {};
        info = {};
        capture = {};
        CommandBuffer moved(std::move(commands));
        CommandBuffer appended;
        CommandBufferTestProbe::Append(appended, std::move(moved));
        CommandBufferTestProbe::Record(appended);
        CHECK_TRUE(capture.order == std::vector<std::string>({"build", "build", "build"}) &&
            capture.builds.size() == 3 && asSizeQueries == 0 && asPropertyQueries == 0 && asAddressQueries == 0);
        CHECK_TRUE(capture.geometries[0][0].geometry.triangles.vertexData.deviceAddress == 4096 &&
            capture.geometries[0][0].geometry.triangles.maxVertex == 5 &&
            capture.buildRanges[0][0].primitiveCount == 2 &&
            capture.builds[0].scratchData.deviceAddress == 8192 &&
            capture.builds[1].scratchData.deviceAddress == 8704 &&
            capture.builds[1].mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR &&
            capture.builds[1].srcAccelerationStructure == resources.bottomSrc.GetVkAccelerationStructure() &&
            capture.builds[2].srcAccelerationStructure == resources.bottomDst.GetVkAccelerationStructure());
    }

    void TestAsValidationAndScratchSelection()
    {
        CommandBufferTestProbe::Resources resources;
        auto info = TriangleCapacity();
        CommandBufferTestProbe::PrepareBottom(resources.bottomSrc, info);
        CommandBufferTestProbe::PrepareBottom(resources.bottomDst, info);
        auto input = TriangleTask(resources.bottomDst);
        CommandBuffer commands;
        BuildAccelStructCommandInput empty;
        ExpectRejected(commands, [&] { empty.GetMemoryRequirements(); });
        ExpectRejected(commands, [&] { commands.BuildAccelerationStructuresKHR(std::span(&empty, 1)); });
        ExpectRejected(commands, [&] { commands.BuildAccelerationStructuresKHR(std::span<const BuildAccelStructCommandInput>{}); });
        input.SetScratchAddress(8193);
        ExpectRejected(commands, [&] { commands.BuildAccelerationStructuresKHR(std::span(&input, 1)); });
        input.SetScratchAddress(UINT64_MAX - 255);
        ExpectRejected(commands, [&] { commands.BuildAccelerationStructuresKHR(std::span(&input, 1)); });
        input.SetScratchAddress(8192);
        AccelStructTriangleBuildInfo geometry;
        geometry.SetVertexBuffer(4096, 6);
        geometry.SetTriangleCount(5);
        ExpectRejected(commands, [&] { input.SetTrianglesTarget(resources.bottomDst, std::span(&geometry, 1)); });
        geometry.SetTriangleCount(2);
        geometry.SetVertexBuffer(4097, 6);
        ExpectRejected(commands, [&] { input.SetTrianglesTarget(resources.bottomDst, std::span(&geometry, 1)); });
        geometry.SetVertexBuffer(UINT64_MAX - 3, 6);
        ExpectRejected(commands, [&] { input.SetTrianglesTarget(resources.bottomDst, std::span(&geometry, 1)); });
        geometry.SetVertexBuffer(4096, 6);
        geometry.CustomizeTransformBuffer(16384);
        ExpectRejected(commands, [&] { input.SetTrianglesTarget(resources.bottomDst, std::span(&geometry, 1)); });
        AccelStructAabbBuildInfo aabb;
        aabb.SetAabbBuffer(4096, 1);
        ExpectRejected(commands, [&] { input.SetAabbsTarget(resources.bottomDst, std::span(&aabb, 1)); });
        ExpectRejected(commands, [&] { input.CustomizeSourceAccelStruct(resources.topSrc); });
        // Failed selection left the original build and scratch intact.
        commands.BuildAccelerationStructuresKHR(std::span(&input, 1));
        info.CustomizeBuildFlags(0);
        CommandBufferTestProbe::PrepareBottom(resources.bottomSrc, info);
        ExpectRejected(commands, [&] { input.CustomizeSourceAccelStruct(resources.bottomSrc); });
        CommandBufferTestProbe::PrepareBottom(resources.bottomDst, info, 0, 0);
        input = TriangleTask(resources.bottomDst, 0);
        ScopedFunction build(vkCmdBuildAccelerationStructuresKHR, &CaptureBuild);
        commands.BuildAccelerationStructuresKHR(std::span(&input, 1));
        capture = {};
        CommandBufferTestProbe::RecordLast(commands);
        CHECK_TRUE(capture.builds[0].scratchData.deviceAddress == 0);
        info.CustomizeBuildFlags(VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR);
        CommandBufferTestProbe::PrepareBottom(resources.bottomSrc, info, 512, 0);
        CommandBufferTestProbe::PrepareBottom(resources.bottomDst, info, 512, 0);
        input = TriangleTask(resources.bottomDst);
        commands.BuildAccelerationStructuresKHR(std::span(&input, 1));
        input.CustomizeSourceAccelStruct(resources.bottomSrc);
        input.SetScratchAddress(0);
        CHECK_TRUE(input.GetMemoryRequirements().updateScratchBufferSize.has_value() &&
            *input.GetMemoryRequirements().updateScratchBufferSize == 0);
        commands.BuildAccelerationStructuresKHR(std::span(&input, 1));
        capture = {};
        CommandBufferTestProbe::RecordLast(commands);
        CHECK_TRUE(capture.builds[0].mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR &&
            capture.builds[0].scratchData.deviceAddress == 0,
            "A present zero-byte UPDATE requirement must permit recording without a scratch buffer!");
        commands.BeginRenderPass(resources.pass, resources.framebuffer, 0, 0, 8, 8);
        ExpectRejected(commands, [&] { commands.BuildAccelerationStructuresKHR(std::span(&input, 1)); });
        commands.NextSubpass();
        commands.EndRenderPass();
    }

    void TestNonIndexedTrianglesAndAabbMapping()
    {
        CommandBufferTestProbe::Resources resources;
        ScopedFunction build(vkCmdBuildAccelerationStructuresKHR, &CaptureBuild);
        std::array<AccelStructTriangleGeometryLimits, 2> limits;
        for (auto& limit : limits)
        {
            limit.SetMaxTriangleCount(4);
            limit.SetMaxVertexCount(12);
            limit.CustomizeIndexType(VK_INDEX_TYPE_UINT16);
            limit.CustomizeAllowTransform(true);
        }
        BottomLevelAccelStructCreateInfo info;
        info.SetTriangles(limits);
        CommandBufferTestProbe::PrepareBottom(resources.bottomDst, info);
        AccelStructTriangleBuildInfo triangle;
        triangle.SetVertexBuffer(4096, 7);
        triangle.SetTriangleCount(2);
        triangle.SetIndexBuffer(12288);
        triangle.CustomizeVertexStride(16);
        triangle.CustomizeTransformBuffer(16384);
        BuildAccelStructCommandInput input;
        input.SetScratchAddress(8192);
        input.SetTrianglesTarget(resources.bottomDst, std::span(&triangle, 1)); // Prefix.
        CommandBuffer commands;
        commands.BuildAccelerationStructuresKHR(std::span(&input, 1));
        triangle.CustomizeVertexStride(24);
        triangle.CustomizeTransformBuffer(0); // Reserved transform need not be used.
        input.SetTrianglesTarget(resources.bottomDst, std::span(&triangle, 1));
        commands.BuildAccelerationStructuresKHR(std::span(&input, 1));
        AccelStructAabbGeometryLimits aabbLimits;
        aabbLimits.SetMaxAabbCount(5);
        aabbLimits.CustomizeGeometryFlags(0);
        info.SetAabbs(std::span(&aabbLimits, 1));
        CommandBufferTestProbe::PrepareBottom(resources.bottomDst, info);
        AccelStructAabbBuildInfo aabb;
        aabb.SetAabbBuffer(4104, 3);
        aabb.CustomizeStride(32);
        input.SetAabbsTarget(resources.bottomDst, std::span(&aabb, 1));
        commands.BuildAccelerationStructuresKHR(std::span(&input, 1));
        input = {};
        capture = {};
        CommandBufferTestProbe::Record(commands);
        const auto& first = capture.geometries[0][0].geometry.triangles;
        CHECK_TRUE(capture.builds[0].geometryCount == 1 && first.indexType == VK_INDEX_TYPE_UINT16 &&
            first.indexData.deviceAddress == 12288 && first.vertexStride == 16 && first.maxVertex == 6 &&
            first.transformData.deviceAddress == 16384 &&
            capture.geometries[1][0].geometry.triangles.vertexStride == 24 &&
            capture.geometries[1][0].geometry.triangles.transformData.deviceAddress == 0 &&
            capture.geometries[2][0].flags == 0 &&
            capture.geometries[2][0].geometry.aabbs.data.deviceAddress == 4104 &&
            capture.geometries[2][0].geometry.aabbs.stride == 32 &&
            capture.buildRanges[2][0].primitiveCount == 3);
    }

    void TestStaticInstanceUploadIsExplicitAndAtomic()
    {
        Buffer emptyBuffer;
        TopLevelAccelStructBuildInfo::CommitToDeviceInline({}, emptyBuffer);
        std::array<TopLevelAccelStructBuildInfo, 2> instances{};
        instances[0].accelStructReference = 32768;
        instances[0].transform[3][0] = 7.f;
        instances[0].instanceCustomIndex = 0x123456;
        instances[0].shaderGroupIndexOffset = 0x654321;
        instances[0].mask = 0xAA;
        instances[0].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR;
        std::array<uint8_t, 256> memory;
        memory.fill(0xCD);
        CommandBufferTestProbe::ExternalBuffer upload(105, memory.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            memory.data(), VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        TopLevelAccelStructBuildInfo::CommitToDeviceInline(instances, upload.buffer, 16);
        VkAccelerationStructureInstanceKHR first{}, second{};
        std::memcpy(&first, memory.data() + 16, sizeof(first));
        std::memcpy(&second, memory.data() + 80, sizeof(second));
        CHECK_TRUE(memory[15] == 0xCD && memory[144] == 0xCD &&
            first.accelerationStructureReference == 32768 && first.instanceCustomIndex == 0x123456 &&
            first.instanceShaderBindingTableRecordOffset == 0x654321 && first.mask == 0xAA &&
            first.transform.matrix[0][3] == 7.f && second.accelerationStructureReference == 0 &&
            second.mask == 0xFF);
        const auto previous = memory;
        CommandBuffer commands;
        for (auto field : {&instances[1].instanceCustomIndex, &instances[1].shaderGroupIndexOffset,
            &instances[1].mask})
        {
            const auto saved = *field;
            *field = UINT32_MAX;
            ExpectRejected(commands, [&] { TopLevelAccelStructBuildInfo::CommitToDeviceInline(instances, upload.buffer); });
            *field = saved;
        }
        ExpectRejected(commands, [&] { TopLevelAccelStructBuildInfo::CommitToDeviceInline(instances, upload.buffer, 200); });
        CHECK_TRUE(memory == previous, "Rejected uploads must preserve the destination!");
    }

    void TestTlasCommandsDoNotUploadAndSnapshotInstanceCount()
    {
        CommandBufferTestProbe::Resources resources;
        TopLevelAccelStructCreateInfo info;
        info.SetMaxInstanceCount(4);
        info.CustomizeBuildFlags(VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR);
        CommandBufferTestProbe::PrepareTop(resources.topSrc, info);
        CommandBufferTestProbe::PrepareTop(resources.topDst, info);
        auto blasInfo = TriangleCapacity();
        CommandBufferTestProbe::PrepareBottom(resources.bottomSrc, blasInfo);
        CommandBufferTestProbe::PrepareBottom(resources.bottomDst, blasInfo);
        ScopedFunction build(vkCmdBuildAccelerationStructuresKHR, &CaptureBuild);
        std::array<BuildAccelStructCommandInput, 2> inputs;
        inputs[0] = TriangleTask(resources.bottomDst);
        inputs[1].SetInstancesTarget(resources.topDst, 12288, 2);
        inputs[1].SetScratchAddress(8704);
        inputs[1].CustomizeSourceAccelStruct(resources.topSrc);
        CommandBuffer commands;
        commands.BuildAccelerationStructuresKHR(inputs);
        inputs[0] = {};
        inputs[1] = {};
        info = {};
        capture = {};
        CommandBufferTestProbe::RecordLast(commands);
        CHECK_TRUE(capture.order == std::vector<std::string>{"build"} && capture.builds.size() == 2 &&
            capture.builds[0].type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR &&
            capture.builds[1].type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR &&
            capture.builds[1].mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR &&
            capture.geometries[1][0].geometry.instances.data.deviceAddress == 12288 &&
            capture.buildRanges[1][0].primitiveCount == 2);

        // Snapshot copies/moves and target reselection clear UPDATE but preserve scratch.
        inputs[0] = TriangleTask(resources.bottomDst);
        auto copy = inputs[0];
        auto moved = std::move(copy);
        inputs[0] = {};
        moved.CustomizeSourceAccelStruct(resources.bottomSrc);
        moved.SetInstancesTarget(resources.topDst, 0, 0);
        commands.BuildAccelerationStructuresKHR(std::span(&moved, 1));
        capture = {};
        CommandBufferTestProbe::RecordLast(commands);
        CHECK_TRUE(capture.builds[0].mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR &&
            capture.builds[0].srcAccelerationStructure == VK_NULL_HANDLE &&
            capture.builds[0].scratchData.deviceAddress == 8192 && capture.buildRanges[0][0].primitiveCount == 0);

        // Batch validation must be atomic, including errors in later tasks.
        inputs[0] = TriangleTask(resources.bottomDst);
        inputs[1] = inputs[0];
        ExpectRejected(commands, [&] { commands.BuildAccelerationStructuresKHR(inputs); }); // Duplicate output.
        inputs[1] = TriangleTask(resources.bottomSrc); // Same scratch.
        ExpectRejected(commands, [&] { commands.BuildAccelerationStructuresKHR(inputs); });
        inputs[1].SetScratchAddress(8448); // Partially overlapping scratch.
        ExpectRejected(commands, [&] { commands.BuildAccelerationStructuresKHR(inputs); });
        inputs[1].SetScratchAddress(8704);
        inputs[0].CustomizeSourceAccelStruct(resources.bottomSrc); // Another task's destination.
        ExpectRejected(commands, [&] { commands.BuildAccelerationStructuresKHR(inputs); });
        inputs[0] = TriangleTask(resources.bottomDst);
        inputs[1] = {}; // Missing second task.
        ExpectRejected(commands, [&] { commands.BuildAccelerationStructuresKHR(inputs); });
        inputs[1].SetInstancesTarget(resources.topDst, 12288, 2);
        inputs[1].SetScratchAddress(reinterpret_cast<uintptr_t>(resources.bottomDst.GetVkAccelerationStructure()) * 4096);
        ExpectRejected(commands, [&] { commands.BuildAccelerationStructuresKHR(inputs); }); // Output overlap.
        ExpectRejected(commands, [&] { inputs[1].SetInstancesTarget(resources.topDst, 12289, 2); });
        ExpectRejected(commands, [&] { inputs[1].SetInstancesTarget(resources.topDst, 12288, 5); });
        ExpectRejected(commands, [&] { inputs[1].CustomizeSourceAccelStruct(resources.bottomSrc); });
        inputs[1].SetScratchAddress(8704);
        commands.BuildAccelerationStructuresKHR(inputs); // Recovered previous valid target.
    }

    void TestOrdinaryAsOrderedLimitsAndStorageConflicts()
    {
        CommandBufferTestProbe::Resources resources, extra;
        CommandBufferTestProbe::ClearBorrowedAccelStruct(extra.bottomDst);
        CommandBufferTestProbe::SetBorrowedAccelStruct(extra.bottomDst,
            CommandBufferTestProbe::Handle<VkAccelerationStructureKHR>(405));
        auto info = TriangleCapacity();
        CommandBufferTestProbe::PrepareBottom(resources.bottomSrc, info);
        CommandBufferTestProbe::PrepareBottom(resources.bottomDst, info);
        CommandBufferTestProbe::PrepareBottom(extra.bottomDst, info);
        ScopedFunction build(vkCmdBuildAccelerationStructuresKHR, &CaptureBuild);
        CommandBuffer commands;
        std::array<BuildAccelStructCommandInput, 2> inputs{
            TriangleTask(resources.bottomDst), TriangleTask(extra.bottomDst, 8704)};
        for (auto& input : inputs) input.CustomizeSourceAccelStruct(resources.bottomSrc);
        commands.BuildAccelerationStructuresKHR(inputs); // Shared read-only source is legal.
        capture = {};
        CommandBufferTestProbe::RecordLast(commands);
        CHECK_TRUE(capture.order == std::vector<std::string>{"build"} && capture.builds.size() == 2 &&
            capture.builds[0].srcAccelerationStructure == capture.builds[1].srcAccelerationStructure);

        const auto destinationAddress = VkDeviceAddress(402) * 4096;
        CommandBufferTestProbe::SetStorageAddress(extra.bottomDst, destinationAddress + 256);
        inputs[1] = TriangleTask(extra.bottomDst, 8704);
        ExpectRejected(commands, [&] { commands.BuildAccelerationStructuresKHR(inputs); });
        CommandBufferTestProbe::SetStorageAddress(extra.bottomDst, VkDeviceAddress(405) * 4096);
        inputs[1] = TriangleTask(extra.bottomDst, 8704);
        CommandBufferTestProbe::SetStorageAddress(resources.bottomSrc, destinationAddress + 256);
        inputs[1].CustomizeSourceAccelStruct(resources.bottomSrc);
        ExpectRejected(commands, [&] { commands.BuildAccelerationStructuresKHR(inputs); }); // Cross-task alias.
        inputs[0].CustomizeSourceAccelStruct(resources.bottomSrc);
        ExpectRejected(commands, [&] { commands.BuildAccelerationStructuresKHR(std::span(&inputs[0], 1)); });
        CommandBufferTestProbe::SetStorageAddress(resources.bottomSrc, 8192);
        inputs[1].CustomizeSourceAccelStruct(resources.bottomSrc);
        ExpectRejected(commands, [&] { commands.BuildAccelerationStructuresKHR(std::span(&inputs[1], 1)); });

        std::array<AccelStructAabbGeometryLimits, 2> limits;
        limits[0].SetMaxAabbCount(1);
        limits[1].SetMaxAabbCount(3);
        limits[1].CustomizeGeometryFlags(0);
        info.SetAabbs(limits);
        CommandBufferTestProbe::PrepareBottom(resources.bottomDst, info);
        std::array<AccelStructAabbBuildInfo, 2> geometries;
        geometries[0].SetAabbBuffer(4096, 1);
        geometries[1].SetAabbBuffer(12288, 3);
        inputs[0].SetAabbsTarget(resources.bottomDst, geometries);
        commands.BuildAccelerationStructuresKHR(std::span(&inputs[0], 1));
        std::swap(geometries[0], geometries[1]);
        ExpectRejected(commands, [&] { inputs[0].SetAabbsTarget(resources.bottomDst, geometries); });
        commands.BuildAccelerationStructuresKHR(std::span(&inputs[0], 1));
        capture = {};
        CommandBufferTestProbe::RecordLast(commands);
        CHECK_TRUE(capture.buildRanges[0][0].primitiveCount == 1 && capture.buildRanges[0][1].primitiveCount == 3 &&
            capture.geometries[0][0].flags == VK_GEOMETRY_OPAQUE_BIT_KHR && capture.geometries[0][1].flags == 0 &&
            capture.geometries[0][0].geometry.aabbs.data.deviceAddress == 4096);

        auto copied = inputs[0];
        BuildAccelStructCommandInput assigned;
        assigned = std::move(copied);
        ExpectRejected(commands, [&] { copied.GetMemoryRequirements(); });
        inputs[0] = {};
        ExpectRejected(commands, [&] { inputs[0].CustomizeSourceAccelStruct(resources.bottomDst); });
        commands.BuildAccelerationStructuresKHR(std::span(&assigned, 1));
        assigned = {};
        assigned.SetAabbsTarget(resources.bottomDst, std::span(&geometries[1], 1));
        ExpectRejected(commands, [&] { commands.BuildAccelerationStructuresKHR(std::span(&assigned, 1)); });
    }

    void TestAccelerationStructureAndSbtSnapshots()
    {
        CommandBufferTestProbe::Resources resources;
        ScopedFunction address(vkGetBufferDeviceAddress, &CaptureAddress);
        ScopedFunction trace(vkCmdTraceRaysKHR, &CaptureTrace);
        ScopedFunction build(vkCmdBuildAccelerationStructuresKHR, &CaptureBuild);
        ScopedFunction copy(vkCmdCopyAccelerationStructureKHR, &CaptureAsCopy);
        capture = {};
        CommandBuffer buffer;
        ExpectRejected(buffer, [&] { buffer.TraceRaysKHR(resources.table, 10); });
        CommandBufferTestProbe::UseRay(buffer, resources);
        buffer.TraceRaysKHR(resources.table, 640, 480, 2, 1);
        CommandBufferTestProbe::ChangeSbt(resources);
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.sbt[0].deviceAddress == 4160 && capture.sbt[0].stride == 64 && capture.sbt[0].size == 64 &&
            capture.sbt[1].deviceAddress == 4352 && capture.sbt[1].size == 128 &&
            capture.sbt[2].deviceAddress == 4608 && capture.sbt[2].size == 64 &&
            capture.sbt[3].deviceAddress == 0 && capture.sbt[3].size == 0 &&
            capture.arguments[0] == 640 && capture.arguments[1] == 480 && capture.arguments[2] == 2,
            "TraceRays must snapshot the selected raygen record and all SBT regions!");
        std::array<VkAccelStructBuildInfo, 2> builds{};
        for (auto& info : builds)
        {
            info.buildGeometryInfo = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
            info.buildGeometryInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            info.buildGeometryInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            info.buildGeometryInfo.geometryCount = 1;
            info.buildGeometryInfo.dstAccelerationStructure = resources.bottomDst.GetVkAccelerationStructure();
            VkAccelerationStructureGeometryKHR geometry{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
            geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            geometry.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            geometry.geometry.triangles.vertexData.deviceAddress = 8192;
            geometry.geometry.triangles.vertexStride = 12;
            info.geometries.push_back(geometry);
            info.buildRangesInfos.push_back({ 7, 16, 3, 64 });
        }
        builds[1].buildGeometryInfo.dstAccelerationStructure = resources.bottomSrc.GetVkAccelerationStructure();
        builds[1].geometries[0].geometry.triangles.vertexData.deviceAddress = 16384;
        builds[1].buildRangesInfos[0].primitiveCount = 11;
        buffer.BuildAccelerationStructuresKHR(builds);
        builds[0].geometries[0].geometry.triangles.vertexData.deviceAddress = 0;
        builds[0].buildRangesInfos[0].primitiveCount = 0;
        builds[0].geometries.clear();
        builds[0].buildRangesInfos.clear();
        builds[1] = {};
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.builds.size() == 2 && capture.geometries.size() == 2 &&
            capture.geometries[0][0].geometry.triangles.vertexData.deviceAddress == 8192 &&
            capture.geometries[1][0].geometry.triangles.vertexData.deviceAddress == 16384 &&
            capture.buildRanges[0][0].primitiveCount == 7 && capture.buildRanges[0][0].primitiveOffset == 16 &&
            capture.buildRanges[0][0].firstVertex == 3 && capture.buildRanges[0][0].transformOffset == 64 &&
            capture.buildRanges[1][0].primitiveCount == 11, "AS commands must own nested geometry and range arrays!");
        ExpectRejected(buffer, [&] { buffer.BuildAccelerationStructuresKHR(builds); });
        buffer.CopyAccelerationStructureKHR(resources.bottomSrc, resources.bottomDst);
        CommandBufferTestProbe::RecordLast(buffer);
        buffer.CopyAccelerationStructureKHR(resources.topSrc, resources.topDst, VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR);
        CommandBufferTestProbe::RecordLast(buffer);
        CHECK_TRUE(capture.asCopies[0].src == CommandBufferTestProbe::Handle<VkAccelerationStructureKHR>(401) &&
            capture.asCopies[0].dst == CommandBufferTestProbe::Handle<VkAccelerationStructureKHR>(402) &&
            capture.asCopies[0].mode == VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR &&
            capture.asCopies[1].src == CommandBufferTestProbe::Handle<VkAccelerationStructureKHR>(403) &&
            capture.asCopies[1].dst == CommandBufferTestProbe::Handle<VkAccelerationStructureKHR>(404) &&
            capture.asCopies[1].mode == VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR,
            "BLAS/TLAS copy overload mapping is wrong!");
    }

    void TestPointerGeometrySnapshotAndPNextRejection()
    {
        ScopedFunction build(vkCmdBuildAccelerationStructuresKHR, &CaptureBuild);
        capture = {};
        VkAccelerationStructureGeometryKHR geometry{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
        geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
        geometry.geometry.aabbs = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR };
        geometry.geometry.aabbs.data.deviceAddress = 2048;
        geometry.geometry.aabbs.stride = 24;
        const VkAccelerationStructureGeometryKHR* pointer = &geometry;
        BuildAccelerationStructuresKHRCommand::Parameters parameters;
        VkAccelerationStructureBuildGeometryInfoKHR info{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
        info.geometryCount = 1;
        info.ppGeometries = &pointer;
        parameters.buildInfos.push_back(info);
        parameters.buildRanges.push_back({ { 5, 0, 0, 0 } });
        BuildAccelerationStructuresKHRCommand command;
        command.SetParameters(parameters);
        geometry.geometry.aabbs.data.deviceAddress = 0;
        parameters.buildRanges[0][0].primitiveCount = 0;
        command.Record(CommandBufferTestProbe::Handle<VkCommandBuffer>(1));
        CHECK_TRUE(capture.geometries[0][0].geometry.aabbs.data.deviceAddress == 2048 &&
            capture.buildRanges[0][0].primitiveCount == 5, "Pointer-form geometry must be normalized to owned data!");
        parameters.buildInfos[0].pNext = &geometry;
        bool rejected = false;
        try { command.SetParameters(parameters); }
        catch (const std::runtime_error&) { rejected = true; }
        CHECK_TRUE(rejected, "Unsupported AS pNext must be rejected!");
        capture = {};
        command.Record(CommandBufferTestProbe::Handle<VkCommandBuffer>(1));
        CHECK_TRUE(capture.geometries[0][0].geometry.aabbs.data.deviceAddress == 2048,
            "Rejected SetParameters must leave the previous snapshot intact!");
    }

    void TestRecordingBatchBoundaries()
    {
        CommandBufferTestProbe::Resources resources;
        for (const size_t count : { 255u, 256u, 257u })
        {
            std::vector<CommandBuffer> buffers(1);
            for (size_t i = 0; i < count; ++i)
                buffers[0].FillBuffer(resources.dst, 0, 4, 0);
            const auto sizes = CommandBufferTestProbe::BatchSizes(buffers);
            if (count == 255)
                CHECK_TRUE(sizes == std::vector<size_t>({ 255 }), "255 transfer commands should remain one batch!");
            else if (count == 256)
                CHECK_TRUE(sizes == std::vector<size_t>({ 256 }), "256 transfer commands should remain one batch!");
            else
                CHECK_TRUE(sizes == std::vector<size_t>({ 256, 1 }), "257 transfer commands should split at the threshold!");
        }
        std::vector<CommandBuffer> buffers(3);
        buffers[0].FillBuffer(resources.dst, 0, 4, 0);
        CommandBuffer state;
        state.SetViewport(0.f, 0.f, 64.f, 64.f);
        for (size_t i = 0; i < 257; ++i)
            state.FillBuffer(resources.dst, 0, 4, 0);
        CommandBufferTestProbe::Append(buffers[1], std::move(state));
        buffers[2].FillBuffer(resources.dst, 0, 4, 0);
        CHECK_TRUE(CommandBufferTestProbe::BatchSizes(buffers) == std::vector<size_t>({ 1, 258, 1 }),
            "An appended stateful buffer must not split or merge with adjacent buffers!");
        CommandBuffer open;
        open.BeginRenderPass(resources.pass, resources.framebuffer, 0, 0, 64, 64);
        ExpectRejected(buffers[2], [&] { CommandBufferTestProbe::Append(buffers[2], std::move(open)); });
        CHECK_TRUE(CommandBufferTestProbe::Count(open) == 1, "Rejected append must preserve its source!");
        open.NextSubpass();
        open.EndRenderPass();
    }

    void TestInvalidCommandsDoNotAppend()
    {
        CommandBufferTestProbe::Resources resources;
        CommandBuffer buffer;
        std::array<const Buffer*, 1> inputs{ &resources.src };
        std::array<VkDeviceSize, 1> offsets{ 0 };
        ExpectRejected(buffer, [&] { buffer.BindVertexBuffers(0, inputs, {}); });
        inputs[0] = nullptr;
        ExpectRejected(buffer, [&] { buffer.BindVertexBuffers(0, inputs, offsets); });
        ExpectRejected(buffer, [&] { buffer.BindIndexBuffer(resources.src, 1, VK_INDEX_TYPE_UINT32); });
        ExpectRejected(buffer, [&] { buffer.SetViewport(0.f, 0.f, 0.f, 64.f); });
        ExpectRejected(buffer, [&] { buffer.SetScissor(-1, 0, 64, 64); });
        ExpectRejected(buffer, [&] { buffer.BeginRenderPass(resources.pass, resources.framebuffer, 0, 0, 0, 64); });
        ExpectRejected(buffer, [&] { buffer.BindComputeProgram(resources.compute); });
        ExpectRejected(buffer, [&] { buffer.BindRayTracingProgram(resources.ray); });
        ExpectRejected(buffer, [&] { buffer.BindGraphicsShaderResource({}); });
        ExpectRejected(buffer, [&] { buffer.BindComputeShaderResource({}); });
        ExpectRejected(buffer, [&] { buffer.BindRayTracingShaderResource({}); });
        BeginRenderPassCommand directBegin;
        const Command* direct = &directBegin;
        ExpectRejected(buffer, [&] { CommandBufferTestProbe::AppendBorrowedCommands(buffer, &direct, 1); });
        CommandBufferTestProbe::AppendBorrowedCommands(buffer, nullptr, 0);
        CHECK_TRUE(CommandBufferTestProbe::Count(buffer) == 0, "Empty custom commands must be a no-op!");
    }

    void TestBorrowedTransferBatching()
    {
        CommandBufferTestProbe::Resources resources;
        FillBufferCommand transfer;
        transfer.SetParameters({ resources.dst.GetVkBuffer(), 0, 4, 7 });
        std::array<const Command*, 257> commands;
        commands.fill(&transfer);
        std::vector<CommandBuffer> buffers(1);
        CommandBufferTestProbe::AppendBorrowedCommands(buffers[0], commands.data(), commands.size());
        CHECK_TRUE(CommandBufferTestProbe::BatchSizes(buffers) == std::vector<size_t>({ 256, 1 }),
            "Known borrowed transfer commands should retain threshold batching!");

        struct CustomCommand final : Command
        {
            uint32_t& count;
            explicit CustomCommand(uint32_t& inCount) : count(inCount) {}
            void Record(VkCommandBuffer) const override { ++count; }
        };
        uint32_t calls = 0;
        CustomCommand custom(calls);
        commands.fill(&custom);
        std::vector<CommandBuffer> opaque(1);
        CommandBufferTestProbe::AppendBorrowedCommands(opaque[0], commands.data(), commands.size());
        CHECK_TRUE(CommandBufferTestProbe::BatchSizes(opaque) == std::vector<size_t>({ 257 }),
            "Opaque custom commands may bind state and must remain indivisible!");
        CHECK_TRUE(calls == 0, "Borrowed commands must remain deferred!");
        CommandBufferTestProbe::Record(opaque[0]);
        CHECK_TRUE(calls == 257, "Borrowed custom commands must preserve repetition and ordering!");
    }
}


namespace
{
    void TestOwnedAppendCallback()
    {
        std::weak_ptr<int> lifetime;
        std::vector<int> observations;
        {
            CommandBuffer source;
            {
                auto value = std::make_shared<int>(27);
                lifetime = value;
                std::function<void(VkCommandBuffer)> callback = [value, &observations](VkCommandBuffer inBuffer)
                {
                    CHECK_TRUE(inBuffer == CommandBufferTestProbe::Handle<VkCommandBuffer>(1),
                        "Callback must receive the native recording buffer!");
                    observations.push_back(*value);
                };
                source.AppendCommand(std::move(callback));
            }
            CHECK_TRUE(!lifetime.expired() && observations.empty(),
                "AppendCommand must own its closure and defer execution!");
            CommandBuffer moved(std::move(source));
            CommandBuffer joined;
            joined.AppendCommand([&observations](VkCommandBuffer) { observations.push_back(1); });
            CommandBufferTestProbe::Append(joined, std::move(moved));
            joined.AppendCommand([&observations](VkCommandBuffer) { observations.push_back(3); });
            ExpectRejected(joined, [&] { joined.AppendCommand({}); });
            CommandBufferTestProbe::Record(joined);
            CHECK_TRUE(observations == std::vector<int>({ 1, 27, 3 }),
                "Callback commands must preserve capture values and stream order across move/append!");
        }
        CHECK_TRUE(lifetime.expired(), "Destroying the command stream must release owned callback captures!");

        CommandBufferTestProbe::Resources resources;
        std::vector<CommandBuffer> buffers(3);
        buffers[0].FillBuffer(resources.dst, 0, 4, 0);
        std::vector<uint32_t> recorded;
        for (uint32_t i = 0; i < 257; ++i)
            buffers[1].AppendCommand([i, &recorded](VkCommandBuffer) { recorded.push_back(i); });
        buffers[2].FillBuffer(resources.dst, 0, 4, 0);
        CHECK_TRUE(CommandBufferTestProbe::BatchSizes(buffers) == std::vector<size_t>({ 1, 257, 1 }),
            "Opaque callback commands must remain in one native recording buffer!");
        CHECK_TRUE(recorded.empty(), "Callbacks must not run while batching!");
        CommandBufferTestProbe::Record(buffers[1]);
        CHECK_TRUE(recorded.size() == 257 && recorded.front() == 0 && recorded.back() == 256,
            "Callback recording must preserve insertion order!");
    }
}

namespace
{
    std::vector<VkClusterAccelerationStructureCommandsInfoNV> clusterCommands;
    std::vector<VkClusterAccelerationStructureTriangleClusterInputNV> clusterTriangleInputs;
    std::vector<VkClusterAccelerationStructureClustersBottomLevelInputNV> clusterBlasInputs;
    std::vector<VkClusterAccelerationStructureMoveObjectsInputNV> clusterMoveInputs;
    VkQueueFlags clusterQueueFlags = VK_QUEUE_COMPUTE_BIT;

    struct ClusterQueriesForbidden
    {
        ScopedFunction<PFN_vkGetPhysicalDeviceProperties2> properties{
            vkGetPhysicalDeviceProperties2, nullptr };
        ScopedFunction<PFN_vkGetPhysicalDeviceFormatProperties> formats{
            vkGetPhysicalDeviceFormatProperties, nullptr };
        ScopedFunction<PFN_vkGetClusterAccelerationStructureBuildSizesNV> sizes{
            vkGetClusterAccelerationStructureBuildSizesNV, nullptr };
        ScopedFunction<PFN_vkGetBufferDeviceAddress> address{ vkGetBufferDeviceAddress, nullptr };
        ScopedFunction<PFN_vkCreateBuffer> allocate{ vkCreateBuffer, nullptr };
        ScopedFunction<PFN_vkQueueSubmit2> submit{ vkQueueSubmit2, nullptr };
    };

    void VKAPI_PTR CaptureClusterBuild(VkCommandBuffer, const VkClusterAccelerationStructureCommandsInfoNV* inInfo)
    {
        clusterCommands.push_back(*inInfo);
        switch (inInfo->input.opType)
        {
        case VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_MOVE_OBJECTS_NV:
            clusterMoveInputs.push_back(*inInfo->input.opInput.pMoveObjects);
            break;
        case VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV:
            clusterBlasInputs.push_back(*inInfo->input.opInput.pClustersBottomLevel);
            break;
        default:
            clusterTriangleInputs.push_back(*inInfo->input.opInput.pTriangleClusters);
            break;
        }
    }
    void VKAPI_PTR CaptureClusterQueues(VkPhysicalDevice, uint32_t* inCount, VkQueueFamilyProperties* outFamilies)
    {
        *inCount = 1;
        if (outFamilies) { outFamilies[0] = {}; outFamilies[0].queueCount = 1; outFamilies[0].queueFlags = clusterQueueFlags; }
    }
    void TestClusterBuildCommands()
    {
        ScopedFunction build(vkCmdBuildClusterAccelerationStructureIndirectNV, &CaptureClusterBuild);
        ScopedFunction queues(vkGetPhysicalDeviceQueueFamilyProperties, &CaptureClusterQueues);
        CommandBufferTestProbe::ClusterQueueState queueState;
        ClusterQueriesForbidden noQueries;
        clusterCommands.clear(); clusterTriangleInputs.clear(); clusterBlasInputs.clear();
        ClusterLevelAccelStructBuildLimits clas;
        ClusterBottomLevelAccelStructBuildLimits blas;
        CommandBuffer commands;
        ExpectRejected(commands, [&] { commands.ComputeClusterAccelStructSizes(ComputeClusterAccelStructSizesCommandInput{}); });
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(ExplicitClusterAccelStructCommandInput{}); });
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(ImplicitClusterAccelStructCommandInput{}); });
        ImplicitClusterAccelStructCommandInput clasInfo;
        ImplicitClusterAccelStructCommandInput blasInfo;
        ExpectRejected(commands, [&] { clasInfo.SetClusterTarget(clas, 2, 12288, 16384); });
        ExpectRejected(commands, [&] { blasInfo.SetBottomLevelAccelStructTarget(blas, 2, 12288, 16384); });
        clas.SetMaxTriangleCount(17, 30);
        clas.SetMaxVertexCount(23, 43);
        blas.SetMaxClusterCount(7, 12);
        clasInfo.SetClusterTarget(clas, 2, 12288, 16384);
        blasInfo.SetBottomLevelAccelStructTarget(blas, 2, 12288, 16384);
        ImplicitClusterAccelStructCommandInput instances;
        instances.SetInstantiateClusterTarget(clas, 2, 12288, 16384);
        clasInfo.SetScratchAddress(8192);
        blasInfo.SetScratchAddress(8192);
        clasInfo.SetArgumentAddress(4096);
        blasInfo.SetArgumentAddress(4096);
        queueState.SetFeatureEnabled(false);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(clasInfo); });
        queueState.SetFeatureEnabled(true);
        {
            ScopedFunction unavailable(vkCmdBuildClusterAccelerationStructureIndirectNV,
                static_cast<PFN_vkCmdBuildClusterAccelerationStructureIndirectNV>(nullptr));
            ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(clasInfo); });
        }
        clas.SetMaxTriangleCount(31, 61);
        clas.SetMaxVertexCount(25, 47);
        blas.SetMaxClusterCount(9, 18);
        CommandBuffer capacityBuild;
        capacityBuild.ExecuteClusterAccelStructIndirect(clasInfo);
        CHECK_TRUE(CommandBufferTestProbe::Count(capacityBuild) == 1,
            "A CLAS build without a GPU count must build the target capacity without a separate CPU count!");
        auto invalid = clasInfo; invalid.CustomizeOperationCountAddress(2049);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(invalid); });
        invalid = clasInfo; invalid.CustomizeOperationCountAddress((std::numeric_limits<VkDeviceAddress>::max)() - 3);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(invalid); });
        invalid = clasInfo; invalid.SetArgumentAddress(0);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(invalid); });
        invalid = clasInfo; invalid.SetArgumentAddress(4097);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(invalid); });
        auto invalidBlas = blasInfo; invalidBlas.CustomizeOperationCountAddress(2057);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(invalidBlas); });
        invalidBlas.CustomizeOperationCountAddress((std::numeric_limits<VkDeviceAddress>::max)() - 3);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(invalidBlas); });
        invalidBlas = blasInfo; invalidBlas.SetArgumentAddress(0);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(invalidBlas); });
        invalidBlas.SetArgumentAddress(4097);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(invalidBlas); });
        commands.ExecuteClusterAccelStructIndirect(clasInfo);
        clasInfo.CustomizeOperationCountAddress(2048);
        commands.ExecuteClusterAccelStructIndirect(clasInfo);
        CommandBuffer blasCommands;
        blasCommands.ExecuteClusterAccelStructIndirect(blasInfo);
        blasInfo.CustomizeOperationCountAddress(2056);
        blasCommands.ExecuteClusterAccelStructIndirect(blasInfo);
        clusterQueueFlags = VK_QUEUE_TRANSFER_BIT;
        ExpectRejected(blasCommands, [&] { CommandBufferTestProbe::ValidateClusterQueue(blasCommands, QueueFamilyType::TRANSFER); });
        CommandBufferTestProbe::Append(commands, std::move(blasCommands));
        CHECK_TRUE(clusterCommands.empty(), "Cluster builds must remain deferred!");
        clasInfo = {};
        blasInfo = {};
        ExpectRejected(commands, [&] { CommandBufferTestProbe::ValidateClusterQueue(commands, QueueFamilyType::TRANSFER); });
        clusterQueueFlags = VK_QUEUE_GRAPHICS_BIT;
        ExpectRejected(commands, [&] { CommandBufferTestProbe::ValidateClusterQueue(commands, QueueFamilyType::GRAPHICS); });
        clusterQueueFlags = VK_QUEUE_COMPUTE_BIT;
        CommandBuffer moved(std::move(commands));
        CommandBuffer joined;
        CommandBufferTestProbe::Append(joined, std::move(moved));
        clusterQueueFlags = VK_QUEUE_TRANSFER_BIT;
        ExpectRejected(joined, [&] { CommandBufferTestProbe::ValidateClusterQueue(joined, QueueFamilyType::TRANSFER); });
        clusterQueueFlags = VK_QUEUE_COMPUTE_BIT;
        CommandBufferTestProbe::ValidateClusterQueue(joined, QueueFamilyType::COMPUTE);
        CommandBufferTestProbe::Record(joined);
        CHECK_TRUE(clusterCommands.size() == 4 && clusterTriangleInputs.size() == 2 && clusterBlasInputs.size() == 2,
            "Cluster commands must snapshot the limits selected for each target!");
        for (const auto& input : clusterBlasInputs)
        {
            CHECK_TRUE(input.maxTotalClusterCount == 12 && input.maxClusterCountPerAccelerationStructure == 7,
                "Cluster BLAS builds must preserve the selected cluster limits!");
        }
        for (const auto& triangle : clusterTriangleInputs)
        {
            CHECK_TRUE(triangle.maxClusterTriangleCount == 17 && triangle.maxClusterVertexCount == 23 &&
                triangle.maxTotalTriangleCount == 30 && triangle.maxTotalVertexCount == 43,
                "CLAS builds must preserve the selected triangle and vertex limits!");
        }
        constexpr uint32_t count = 2;
        constexpr std::array<VkDeviceAddress, 4> countAddresses{ 0, 2048, 0, 2056 };
        constexpr auto triangleStride = sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV);
        constexpr auto blasStride = sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV);
        constexpr std::array strides{ triangleStride, triangleStride, blasStride, blasStride };
        size_t index = 0;
        for (const auto& command : clusterCommands)
        {
            CHECK_TRUE(command.input.opMode == VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV &&
                command.input.maxAccelerationStructureCount == count && command.srcInfosCount == countAddresses[index] &&
                command.addressResolutionFlags == 0 && command.input.flags == 0 &&
                command.dstImplicitData == 12288 && command.dstAddressesArray.deviceAddress == 16384 &&
                command.dstAddressesArray.stride == 8 && command.dstAddressesArray.size == 8 * count &&
                command.scratchData == 8192 && command.srcInfosArray.deviceAddress == 4096 &&
                command.srcInfosArray.stride == strides[index] && command.srcInfosArray.size == count * strides[index],
                "Cluster implicit destinations and task ranges must use the snapshotted capacity!");
            ++index;
        }

        instances.SetScratchAddress(8192);
        instances.SetArgumentAddress(4096);
        instances.CustomizeOperationCountAddress(2048);
        CommandBuffer instanceCommands;
        instanceCommands.ExecuteClusterAccelStructIndirect(instances);
        instances = {};
        CommandBufferTestProbe::Record(instanceCommands);
        const auto& instance = clusterCommands.back();
        CHECK_TRUE(instance.input.opType == VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_INSTANTIATE_TRIANGLE_CLUSTER_NV &&
            instance.srcInfosArray.stride == sizeof(VkClusterAccelerationStructureInstantiateClusterInfoNV) &&
            instance.srcInfosArray.size == 2 * instance.srcInfosArray.stride && instance.srcInfosCount == 2048 &&
            instance.input.maxAccelerationStructureCount == 2 && clusterTriangleInputs.back().maxTotalVertexCount == 43);

        CommandBufferTestProbe::NativeRenderTargetHooks native;
        CommandBufferTestProbe::Resources resources;
        CommandBuffer inside;
        inside.BeginRenderPass(resources.pass, resources.framebuffer, 0, 0, 32, 32);
        clasInfo.SetClusterTarget(clas, 2, 12288, 16384);
        clasInfo.SetScratchAddress(8192);
        clasInfo.SetArgumentAddress(4096);
        ExpectRejected(inside, [&] { inside.ExecuteClusterAccelStructIndirect(clasInfo); });
        ExpectRejected(inside, [&] { inside.ExecuteClusterAccelStructIndirect(blasInfo); });
        CommandBuffer pending;
        pending.ExecuteClusterAccelStructIndirect(clasInfo);
        ExpectRejected(inside, [&] { CommandBufferTestProbe::Append(inside, std::move(pending)); });
        inside.NextSubpass();
        inside.EndRenderPass();
    }

    void TestRawClusterTargets()
    {
        CommandBufferTestProbe::ClusterQueueState queueState;
        ScopedFunction build(vkCmdBuildClusterAccelerationStructureIndirectNV, &CaptureClusterBuild);
        ClusterQueriesForbidden noQueries;
        clusterCommands.clear(); clusterTriangleInputs.clear(); clusterBlasInputs.clear();
        ClusterLevelAccelStructBuildLimits layout;
        layout.SetMaxTriangleCount(3, 6);
        layout.SetMaxVertexCount(5, 12);
        ImplicitClusterAccelStructCommandInput implicitBuild;
        ExplicitClusterAccelStructCommandInput explicitBuild;
        implicitBuild.SetScratchAddress(0x1000);
        implicitBuild.SetArgumentAddress(0x2000);
        explicitBuild.SetScratchAddress(0x1000);
        explicitBuild.SetArgumentAddress(0x2000);
        CommandBuffer commands;
        implicitBuild.SetInstantiateClusterTarget(layout, 3, 0x4000, 0x3000);
        implicitBuild.CustomizeOutputSizesArray(0x9000);
        commands.ExecuteClusterAccelStructIndirect(implicitBuild);
        explicitBuild.SetClusterTarget(layout, 2, 0x5000);
        ExpectRejected(commands, [&] { explicitBuild.SetClusterTarget(layout, 2, UINT64_MAX - 7); });
        ExpectRejected(commands, [&] { explicitBuild.SetClusterTarget(layout, 2, 0x5001); });
        ExpectRejected(commands, [&] { explicitBuild.SetClusterTarget(layout, 2, 0); });
        commands.ExecuteClusterAccelStructIndirect(explicitBuild);
        implicitBuild.SetClusterTarget(layout, 2, 0x7101, 0x6000);
        ExpectRejected(commands, [&] { implicitBuild.SetClusterTarget(layout, 2, 0, 0x6000); });
        ExpectRejected(commands, [&] { implicitBuild.SetClusterTarget(layout, 2, 0x7101, 0x6001); });
        ExpectRejected(commands, [&] { implicitBuild.SetClusterTarget(layout, 0, 0x7101, 0x6000); });
        commands.ExecuteClusterAccelStructIndirect(implicitBuild);
        explicitBuild.SetInstantiateClusterTarget(layout, 3, 0x8000);
        layout.SetMaxVertexCount(2, 2);
        explicitBuild.CustomizeOperationCountAddress(0xa000);
        explicitBuild.SetScratchAddress(0x8001);
        commands.ExecuteClusterAccelStructIndirect(explicitBuild);
        ClusterBottomLevelAccelStructBuildLimits blasLayout;
        blasLayout.SetMaxClusterCount(4, 7);
        implicitBuild.SetBottomLevelAccelStructTarget(blasLayout, 2, 0x4000, 0x3000);
        commands.ExecuteClusterAccelStructIndirect(implicitBuild);
        explicitBuild.SetBottomLevelAccelStructTarget(blasLayout, 3, 0x5000);
        explicitBuild.SetScratchAddress(0x1000);
        commands.ExecuteClusterAccelStructIndirect(explicitBuild);
        CommandBufferTestProbe::Record(commands);
        CHECK_TRUE(clusterCommands.size() == 6 && clusterTriangleInputs.size() == 4 && clusterBlasInputs.size() == 2);
        constexpr std::array<uint32_t, 6> capacities{3, 2, 2, 3, 2, 3};
        constexpr std::array<VkDeviceAddress, 6> tables{0x3000, 0x5000, 0x6000, 0x8000, 0x3000, 0x5000};
        constexpr std::array<VkDeviceAddress, 6> storages{0x4000, 0, 0x7101, 0, 0x4000, 0};
        for (size_t i = 0; i < clusterCommands.size(); ++i)
        {
            const auto& cmd = clusterCommands[i];
            const bool instantiate = i == 0 || i == 3;
            const auto stride = i >= 4 ? sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV) :
                instantiate ? sizeof(VkClusterAccelerationStructureInstantiateClusterInfoNV) : sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV);
            CHECK_TRUE(cmd.input.opMode == (storages[i] ? VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV :
                VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV));
            CHECK_TRUE(cmd.input.opType == (i >= 4 ? VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV :
                instantiate ? VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_INSTANTIATE_TRIANGLE_CLUSTER_NV :
                VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV));
            CHECK_TRUE(cmd.input.maxAccelerationStructureCount == capacities[i] && cmd.dstImplicitData == storages[i] &&
                cmd.dstAddressesArray.deviceAddress == tables[i] && cmd.dstAddressesArray.size == capacities[i] * 8 &&
                cmd.dstSizesArray.deviceAddress == (i == 0 ? 0x9000 : 0) && cmd.dstSizesArray.size == (i == 0 ? 12 : 0) &&
                cmd.srcInfosArray.size == capacities[i] * stride && cmd.srcInfosCount == (i == 3 || i == 5 ? 0xa000 : 0) &&
                cmd.scratchData == (i == 3 ? 0x8001 : 0x1000),
                "Raw selection must snapshot complete targets, clear optional outputs, and preserve literal scratch addresses!");
        }
        CHECK_TRUE(clusterTriangleInputs.back().maxTotalVertexCount == 12 && clusterBlasInputs.back().maxTotalClusterCount == 7);
        ComputeClusterAccelStructSizesCommandInput compute;
        compute.SetArgumentAddress(0x2000);
        compute.SetScratchAddress(0x1001);
        compute.CustomizeOperationCountAddress(0xa000);
        CommandBuffer sizing;
        const auto appendSizing = [&](const auto& select)
        {
            select(compute, 0x9000);
            for (auto invalid : std::array<VkDeviceAddress, 3>{0, 0x9001, UINT64_MAX - 3})
                ExpectRejected(sizing, [&] { select(compute, invalid); });
            for (auto invalid : std::array<VkDeviceAddress, 2>{0x2000, 0xa000})
                ExpectRejected(sizing, [&] {
                    auto copy = compute;
                    select(copy, invalid);
                    sizing.ComputeClusterAccelStructSizes(copy);
                });
            sizing.ComputeClusterAccelStructSizes(compute);
        };
        appendSizing([&](auto& input, VkDeviceAddress output) { input.SetClusterTarget(layout, 3, output); });
        appendSizing([&](auto& input, VkDeviceAddress output) { input.SetClusterTemplateTarget(layout, 3, output); });
        appendSizing([&](auto& input, VkDeviceAddress output) { input.SetInstantiateClusterTarget(layout, 3, output); });
        appendSizing([&](auto& input, VkDeviceAddress output) { input.SetBottomLevelAccelStructTarget(blasLayout, 3, output); });
        CommandBufferTestProbe::Record(sizing);
        constexpr std::array ops{VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_NV,
            VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_TEMPLATE_NV,
            VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_INSTANTIATE_TRIANGLE_CLUSTER_NV,
            VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV};
        constexpr std::array strides{sizeof(VkClusterAccelerationStructureBuildTriangleClusterInfoNV),
            sizeof(VkClusterAccelerationStructureBuildTriangleClusterTemplateInfoNV),
            sizeof(VkClusterAccelerationStructureInstantiateClusterInfoNV), sizeof(VkClusterAccelerationStructureBuildClustersBottomLevelInfoNV)};
        CHECK_TRUE(clusterCommands.size() == 6 + ops.size());
        for (size_t i = 0; i < ops.size(); ++i)
        {
            const auto& cmd = clusterCommands[6 + i];
            CHECK_TRUE(cmd.input.opMode == VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_COMPUTE_SIZES_NV && cmd.input.opType == ops[i] &&
                cmd.srcInfosArray.stride == strides[i] && cmd.srcInfosArray.size == 3 * strides[i] && cmd.srcInfosCount == 0xa000 &&
                cmd.dstSizesArray.deviceAddress == 0x9000 && cmd.dstSizesArray.stride == 4 && cmd.dstSizesArray.size == 12 &&
                cmd.dstAddressesArray.deviceAddress == 0 && cmd.dstAddressesArray.size == 0 && cmd.dstImplicitData == 0 &&
                cmd.scratchData == 0x1001);
        }
        for (auto invalid : std::array<VkDeviceAddress, 5>{0x2000, 0x3000, 0xa000, 0x9001, UINT64_MAX - 3})
            ExpectRejected(commands, [&] {
                auto copy = implicitBuild;
                copy.CustomizeOperationCountAddress(0xa000);
                copy.CustomizeOutputSizesArray(invalid);
                commands.ExecuteClusterAccelStructIndirect(copy);
            });

        CommandBuffer callerRanges;
        ImplicitClusterAccelStructCommandInput borrowed;
        borrowed.SetBottomLevelAccelStructTarget(blasLayout, 2, 0x4001, 0x4008);
        borrowed.SetArgumentAddress(0x2000);
        borrowed.SetScratchAddress(0x4001);
        callerRanges.ExecuteClusterAccelStructIndirect(borrowed);
        borrowed.SetBottomLevelAccelStructTarget(blasLayout, 2, 0x4001, 0x5000);
        borrowed.CustomizeOutputSizesArray(0x4000);
        callerRanges.ExecuteClusterAccelStructIndirect(borrowed);
        const auto before = clusterCommands.size();
        CommandBufferTestProbe::Record(callerRanges);
        CHECK_TRUE(clusterCommands.size() == before + 2 && clusterCommands[before].dstImplicitData == 0x4001 &&
            clusterCommands[before].dstAddressesArray.deviceAddress == 0x4008 &&
            clusterCommands[before].scratchData == 0x4001 && clusterCommands.back().scratchData == 0x4001 &&
            clusterCommands.back().dstSizesArray.deviceAddress == 0x4000,
            "The captured Host command must preserve caller-managed AS and scratch ranges without device alignment or allocation-overlap checks!");
    }

    void TestClusterCommandsWithoutScratch()
    {
        CommandBufferTestProbe::ClusterQueueState queueState;
        ScopedFunction dispatch(vkCmdBuildClusterAccelerationStructureIndirectNV, &CaptureClusterBuild);
        ClusterQueriesForbidden noQueries;
        ClusterBottomLevelAccelStructBuildLimits layout;
        layout.SetMaxClusterCount(2, 4);
        CommandBuffer commands;
        ComputeClusterAccelStructSizesCommandInput compute;
        compute.SetBottomLevelAccelStructTarget(layout, 2, 0x2000);
        compute.SetArgumentAddress(0x1000);
        compute.SetScratchAddress(0);
        commands.ComputeClusterAccelStructSizes(compute);
        ImplicitClusterAccelStructCommandInput implicitBuild;
        implicitBuild.SetBottomLevelAccelStructTarget(layout, 2, 0x3000, 0x4000);
        implicitBuild.SetArgumentAddress(0x1000);
        implicitBuild.SetScratchAddress(0);
        commands.ExecuteClusterAccelStructIndirect(implicitBuild);
        ExplicitClusterAccelStructCommandInput explicitBuild;
        explicitBuild.SetBottomLevelAccelStructTarget(layout, 2, 0x4000);
        explicitBuild.SetArgumentAddress(0x1000);
        explicitBuild.SetScratchAddress(0);
        commands.ExecuteClusterAccelStructIndirect(explicitBuild);
        clusterCommands.clear();
        CommandBufferTestProbe::Record(commands);
        CHECK_TRUE(clusterCommands.size() == 3);
        for (const auto& command : clusterCommands) CHECK_TRUE(command.scratchData == 0);
    }

    void TestMoveCommandsUseValueSnapshots()
    {
        ScopedFunction dispatch(vkCmdBuildClusterAccelerationStructureIndirectNV, &CaptureClusterBuild);
        ScopedFunction queues(vkGetPhysicalDeviceQueueFamilyProperties, &CaptureClusterQueues);
        CommandBufferTestProbe::ClusterQueueState queueState;
        queueState.SetClusterRevision(2);
        ClusterQueriesForbidden noQueries;
        clusterCommands.clear();
        clusterMoveInputs.clear();
        ClusterAccelStructMoveLimits limits;
        limits.SetObjectType(VK_CLUSTER_ACCELERATION_STRUCTURE_TYPE_TRIANGLE_CLUSTER_NV);
        limits.SetMaxMovedBytes(0x8000);
        ComputeClusterAccelStructSizesCommandInput compute;
        compute.SetArgumentAddress(0x1000);
        compute.CustomizeOperationCountAddress(0x2000);
        compute.SetMoveObjectsTarget(limits, 2, 0x3000);
        CommandBuffer commands;
        ExpectRejected(commands, [&] { compute.SetMoveObjectsTarget(limits, 2, 0x3001); });
        commands.ComputeClusterAccelStructSizes(compute);

        ExplicitClusterAccelStructCommandInput explicitMove;
        explicitMove.SetArgumentAddress(0x1000);
        explicitMove.SetScratchAddress(0x4000);
        explicitMove.CustomizeOperationCountAddress(0x2000);
        limits.SetObjectType(VK_CLUSTER_ACCELERATION_STRUCTURE_TYPE_TRIANGLE_CLUSTER_TEMPLATE_NV);
        limits.CustomizeNoMoveOverlap(true);
        explicitMove.SetMoveObjectsTarget(limits, 2, 0x5000);
        explicitMove.CustomizeInputSizesArray(0x1000);
        auto copy = explicitMove;
        auto moved = std::move(copy);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(copy); });
        auto incomplete = limits;
        incomplete.SetMaxMovedBytes(0);
        ExpectRejected(commands, [&] { moved.SetMoveObjectsTarget(incomplete, 2, 0x6000); });
        commands.ExecuteClusterAccelStructIndirect(moved);
        explicitMove.CustomizeInputSizesArray(0x2000);
        commands.ExecuteClusterAccelStructIndirect(explicitMove);
        explicitMove.CustomizeInputSizesArray(0x5000);
        commands.ExecuteClusterAccelStructIndirect(explicitMove);
        explicitMove.CustomizeInputSizesArray(0x5001);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(explicitMove); });
        explicitMove.CustomizeInputSizesArray(UINT64_MAX - 3);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(explicitMove); });
        explicitMove.SetMoveObjectsTarget(limits, 3, 0x6000);
        commands.ExecuteClusterAccelStructIndirect(explicitMove);

        ImplicitClusterAccelStructCommandInput implicitMove;
        limits.SetObjectType(VK_CLUSTER_ACCELERATION_STRUCTURE_TYPE_CLUSTERS_BOTTOM_LEVEL_NV);
        limits.SetMaxMovedBytes(0x10000);
        implicitMove.SetMoveObjectsTarget(limits, 2, 0x7000, 0x8000);
        implicitMove.SetArgumentAddress(0x1000);
        implicitMove.CustomizeOperationCountAddress(0x2000);
        implicitMove.CustomizeOutputSizesArray(0x1004);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(implicitMove); });
        implicitMove.CustomizeOutputSizesArray(0x2000);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(implicitMove); });
        implicitMove.CustomizeOutputSizesArray(0x8004);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(implicitMove); });
        implicitMove.CustomizeOutputSizesArray(0x9000);
        commands.ExecuteClusterAccelStructIndirect(implicitMove);
        limits.CustomizeNoMoveOverlap(false);
        limits.SetMaxMovedBytes(1);
        CHECK_TRUE(clusterCommands.empty());
        clusterQueueFlags = VK_QUEUE_TRANSFER_BIT;
        ExpectRejected(commands, [&] { CommandBufferTestProbe::ValidateClusterQueue(commands, QueueFamilyType::TRANSFER); });
        clusterQueueFlags = VK_QUEUE_COMPUTE_BIT;
        CommandBufferTestProbe::ValidateClusterQueue(commands, QueueFamilyType::COMPUTE);
        CommandBufferTestProbe::Record(commands);

        constexpr std::array expectedModes{
            VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_COMPUTE_SIZES_NV,
            VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV,
            VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV,
            VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV,
            VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV,
            VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV,
        };
        constexpr std::array<VkDeviceAddress, 6> expectedSizes{0x3000, 0x1000, 0x2000, 0x5000, 0, 0x9000};
        CHECK_TRUE(clusterCommands.size() == expectedModes.size() && clusterMoveInputs.size() == expectedModes.size());
        for (size_t i = 0; i < clusterCommands.size(); ++i)
        {
            const auto& cmd = clusterCommands[i];
            const auto& move = clusterMoveInputs[i];
            CHECK_TRUE(cmd.input.opType == VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_MOVE_OBJECTS_NV &&
                cmd.input.opMode == expectedModes[i] && cmd.input.flags == 0 &&
                cmd.input.maxAccelerationStructureCount == (i == 4 ? 3 : 2) &&
                cmd.srcInfosArray.deviceAddress == 0x1000 && cmd.srcInfosArray.stride == 8 &&
                cmd.srcInfosArray.size == (i == 4 ? 24 : 16) && cmd.srcInfosCount == 0x2000 &&
                cmd.dstSizesArray.deviceAddress == expectedSizes[i] && cmd.dstSizesArray.stride == 4 &&
                cmd.dstSizesArray.size == (i == 4 ? 0 : 8) && cmd.addressResolutionFlags == 0);
            CHECK_TRUE(move.sType == VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_MOVE_OBJECTS_INPUT_NV &&
                !move.pNext && move.noMoveOverlap == (i == 0 ? VK_FALSE : VK_TRUE) &&
                move.maxMovedBytes == (i == 5 ? 0x10000 : 0x8000));
        }
        CHECK_TRUE(clusterMoveInputs.front().type == VK_CLUSTER_ACCELERATION_STRUCTURE_TYPE_TRIANGLE_CLUSTER_NV &&
            clusterMoveInputs[1].type == VK_CLUSTER_ACCELERATION_STRUCTURE_TYPE_TRIANGLE_CLUSTER_TEMPLATE_NV &&
            clusterMoveInputs.back().type == VK_CLUSTER_ACCELERATION_STRUCTURE_TYPE_CLUSTERS_BOTTOM_LEVEL_NV);
        CHECK_TRUE(!clusterCommands.front().dstImplicitData && !clusterCommands.front().dstAddressesArray.deviceAddress &&
            !clusterCommands.front().scratchData && !clusterCommands.back().scratchData);
        CHECK_TRUE(clusterCommands[1].dstAddressesArray.deviceAddress == 0x5000 &&
            clusterCommands[1].dstAddressesArray.size == 16 && clusterCommands[1].scratchData == 0x4000);
        CHECK_TRUE(clusterCommands[4].dstAddressesArray.deviceAddress == 0x6000 &&
            clusterCommands[4].dstAddressesArray.size == 24 && clusterCommands[4].scratchData == 0x4000);
        CHECK_TRUE(clusterCommands.back().dstImplicitData == 0x7000 &&
            clusterCommands.back().dstAddressesArray.deviceAddress == 0x8000 &&
            clusterCommands.back().dstAddressesArray.stride == 8 && clusterCommands.back().dstAddressesArray.size == 16);
    }

    void TestTemplateIndexQueryCommandsUseTriangleLimits()
    {
        ScopedFunction dispatch(vkCmdBuildClusterAccelerationStructureIndirectNV, &CaptureClusterBuild);
        CommandBufferTestProbe::ClusterQueueState queueState;
        ClusterQueriesForbidden noQueries;
        clusterCommands.clear();
        clusterTriangleInputs.clear();
        ClusterLevelAccelStructBuildLimits limits;
        limits.SetMaxTriangleCount(3, 7);
        limits.SetMaxVertexCount(5, 11);
        limits.CustomizeVertexFormat(VK_FORMAT_R16G16B16A16_SFLOAT);
        ComputeClusterAccelStructSizesCommandInput compute;
        compute.SetArgumentAddress(0x1000);
        compute.CustomizeOperationCountAddress(0x2000);
        compute.SetQueryTemplateIndicesTarget(limits, 2, 0x2000);
        CommandBuffer commands;
        ExpectRejected(commands, [&] { commands.ComputeClusterAccelStructSizes(compute); });
        compute.SetQueryTemplateIndicesTarget(limits, 2, 0x3000);
        queueState.SetClusterRevision(2);
        ExpectRejected(commands, [&] { commands.ComputeClusterAccelStructSizes(compute); });
        queueState.SetClusterRevision(3);
        commands.ComputeClusterAccelStructSizes(compute);

        ExplicitClusterAccelStructCommandInput explicitQuery;
        explicitQuery.SetArgumentAddress(0x1000);
        explicitQuery.CustomizeOperationCountAddress(0x2000);
        explicitQuery.SetQueryTemplateIndicesTarget(limits, 2, 0x4000);
        explicitQuery.CustomizeInputSizesArray(0x3000);
        commands.ExecuteClusterAccelStructIndirect(explicitQuery);

        ImplicitClusterAccelStructCommandInput implicitQuery;
        implicitQuery.SetArgumentAddress(0x1000);
        implicitQuery.CustomizeOperationCountAddress(0x2000);
        implicitQuery.SetQueryTemplateIndicesTarget(limits, 2, 0x5001, 0x1000);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(implicitQuery); });
        implicitQuery.SetQueryTemplateIndicesTarget(limits, 2, 0x5001, 0x6000);
        implicitQuery.CustomizeOutputSizesArray(0x3000);
        auto copy = implicitQuery;
        auto moved = std::move(copy);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(copy); });
        ExpectRejected(commands, [&] { moved.SetQueryTemplateIndicesTarget(limits, 2, 0, 0x6000); });
        commands.ExecuteClusterAccelStructIndirect(moved);
        implicitQuery.SetQueryTemplateIndicesTarget(limits, 2, 0x7001, 0x8000);
        commands.ExecuteClusterAccelStructIndirect(implicitQuery);
        limits.SetMaxTriangleCount(16, 22);
        CHECK_TRUE(clusterCommands.empty());
        CommandBufferTestProbe::Record(commands);
        CHECK_TRUE(clusterCommands.size() == 4 && clusterTriangleInputs.size() == 4);
        constexpr auto query = static_cast<VkClusterAccelerationStructureOpTypeNV>(5);
        for (size_t i = 0; i < clusterCommands.size(); ++i)
        {
            const auto& cmd = clusterCommands[i];
            const auto& triangle = clusterTriangleInputs[i];
            CHECK_TRUE(cmd.input.opType == query && cmd.input.flags == 0 &&
                cmd.input.maxAccelerationStructureCount == 2 && !cmd.scratchData && !cmd.addressResolutionFlags &&
                cmd.srcInfosArray.deviceAddress == 0x1000 && cmd.srcInfosArray.stride == 8 &&
                cmd.srcInfosArray.size == 16 && cmd.srcInfosCount == 0x2000 &&
                cmd.dstSizesArray.deviceAddress == (i == 3 ? 0 : 0x3000) &&
                cmd.dstSizesArray.size == (i == 3 ? 0 : 8) && cmd.dstSizesArray.stride == 4);
            CHECK_TRUE(triangle.sType == VK_STRUCTURE_TYPE_CLUSTER_ACCELERATION_STRUCTURE_TRIANGLE_CLUSTER_INPUT_NV &&
                !triangle.pNext && triangle.vertexFormat == VK_FORMAT_R16G16B16A16_SFLOAT &&
                triangle.maxClusterTriangleCount == 3 && triangle.maxTotalTriangleCount == 7 &&
                triangle.maxClusterVertexCount == 5 && triangle.maxTotalVertexCount == 11);
        }
        CHECK_TRUE(clusterCommands[0].input.opMode == VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_COMPUTE_SIZES_NV &&
            !clusterCommands[0].dstAddressesArray.deviceAddress && !clusterCommands[0].dstImplicitData);
        CHECK_TRUE(clusterCommands[1].input.opMode == VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV &&
            clusterCommands[1].dstAddressesArray.deviceAddress == 0x4000 && !clusterCommands[1].dstImplicitData);
        CHECK_TRUE(clusterCommands[2].input.opMode == VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV &&
            clusterCommands[2].dstAddressesArray.deviceAddress == 0x6000 && clusterCommands[2].dstImplicitData == 0x5001);
        CHECK_TRUE(clusterCommands[3].input.opMode == VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV &&
            clusterCommands[3].dstAddressesArray.deviceAddress == 0x8000 && clusterCommands[3].dstImplicitData == 0x7001);
    }

    void CheckExplicitTargetMoves(const ExplicitClusterAccelStructCommandInput& bound, VkDeviceAddress table,
        VkClusterAccelerationStructureOpTypeNV operation)
    {
        const auto verify = [&](ExplicitClusterAccelStructCommandInput& source, ExplicitClusterAccelStructCommandInput& target)
        {
            CommandBuffer commands;
            source.SetScratchAddress(0x5000);
            ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(source); });
            target.SetScratchAddress(0x5000);
            commands.ExecuteClusterAccelStructIndirect(target);
            const auto before = clusterCommands.size();
            CommandBufferTestProbe::Record(commands);
            CHECK_TRUE(clusterCommands.size() == before + 1 && clusterCommands.back().input.opType == operation &&
                clusterCommands.back().input.opMode == VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV &&
                clusterCommands.back().dstAddressesArray.deviceAddress == table && clusterCommands.back().scratchData == 0x5000 &&
                clusterCommands.back().srcInfosArray.deviceAddress == 0x4000 &&
                clusterCommands.back().input.maxAccelerationStructureCount == 1,
                "Moving an explicit target must preserve its borrowed snapshot and invalidate the source!");
        };
        auto source = bound;
        auto target = std::move(source);
        verify(source, target);
        source = bound;
        target = std::move(source);
        verify(source, target);
        auto& alias = target;
        target = std::move(alias);
        verify(source, target);
    }

    void TestTemplateBuildCommands()
    {
        CommandBufferTestProbe::ClusterQueueState queueState;
        ScopedFunction dispatch(vkCmdBuildClusterAccelerationStructureIndirectNV, &CaptureClusterBuild);
        ClusterQueriesForbidden noQueries;
        clusterCommands.clear(); clusterTriangleInputs.clear(); clusterBlasInputs.clear();
        ClusterLevelAccelStructBuildLimits limits;
        limits.SetMaxTriangleCount(3, 6);
        limits.SetMaxVertexCount(5, 10);
        ImplicitClusterAccelStructCommandInput input;
        input.SetClusterTemplateTarget(limits, 2, 0x4000, 0x5000);
        input.SetArgumentAddress(0x2000);
        input.SetScratchAddress(0x3000);
        CommandBuffer commands;
        input.CustomizeOutputSizesArray(0xd000);
        input.SetClusterTemplateTarget(limits, 2, 0x4000, 0x5008);
        ExpectRejected(commands, [&] { input.SetClusterTemplateTarget(limits, 2, 0, 0x5010); });
        auto copy = input;
        auto moved = std::move(copy);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(copy); });

        limits.SetMaxTriangleCount(2, 4);
        limits.SetMaxVertexCount(3, 6);
        ImplicitClusterAccelStructCommandInput raw;
        raw.SetClusterTemplateTarget(limits, 2, 0x9000, 0x8000);
        raw.SetArgumentAddress(0x6000);
        raw.SetScratchAddress(0x7000);
        raw.CustomizeOperationCountAddress(0xa000);
        raw.CustomizeOutputSizesArray(0xb000);
        ExpectRejected(commands, [&] { raw.SetClusterTemplateTarget(limits, 0, 0x9000, 0x8000); });
        auto rawOverlap = raw;
        rawOverlap.SetClusterTemplateTarget(limits, 2, 0x9000, 0x6008);
        ExpectRejected(commands, [&] { commands.ExecuteClusterAccelStructIndirect(rawOverlap); });
        limits.SetMaxVertexCount(1, 1);
        commands.ExecuteClusterAccelStructIndirect(input);
        moved.CustomizeOperationCountAddress(0xc000);
        commands.ExecuteClusterAccelStructIndirect(moved);
        commands.ExecuteClusterAccelStructIndirect(raw);
        input = {}; moved = {}; raw = {};
        CHECK_TRUE(clusterCommands.empty() && CommandBufferTestProbe::Count(commands) == 3);
        CommandBufferTestProbe::Record(commands);
        CHECK_TRUE(clusterCommands.size() == 3 && clusterTriangleInputs.size() == 3);
        for (size_t i = 0; i < clusterCommands.size(); ++i)
        {
            const auto& cmd = clusterCommands[i];
            CHECK_TRUE(cmd.input.opType == VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_TRIANGLE_CLUSTER_TEMPLATE_NV &&
                cmd.input.opMode == VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_IMPLICIT_DESTINATIONS_NV &&
                cmd.input.maxAccelerationStructureCount == 2 && cmd.srcInfosArray.stride == 72 && cmd.srcInfosArray.size == 144 &&
                cmd.dstAddressesArray.deviceAddress == (i == 2 ? 0x8000 : 0x5008) && cmd.dstAddressesArray.size == 16 &&
                cmd.dstImplicitData == (i == 2 ? 0x9000 : 0x4000) &&
                cmd.srcInfosCount == (i == 0 ? 0 : i == 1 ? 0xc000 : 0xa000) &&
                cmd.dstSizesArray.deviceAddress == (i == 2 ? 0xb000 : 0) &&
                cmd.scratchData == (i == 2 ? 0x7000 : 0x3000) &&
                clusterTriangleInputs[i].maxClusterVertexCount == (i == 2 ? 3 : 5) &&
                clusterTriangleInputs[i].maxTotalVertexCount == (i == 2 ? 6 : 10),
                "Template commands must snapshot the selected limits, addresses and count!");
        }
        CHECK_TRUE(clusterCommands.back().dstImplicitData == 0x9000 &&
            clusterCommands.back().dstSizesArray.deviceAddress == 0xb000 && clusterCommands.back().dstSizesArray.size == 8);
    }

    void TestExplicitTargetSnapshot()
    {
        CommandBufferTestProbe::ClusterQueueState queueState;
        ScopedFunction build(vkCmdBuildClusterAccelerationStructureIndirectNV, &CaptureClusterBuild);
        ClusterQueriesForbidden noQueries;
        clusterCommands.clear(); clusterTriangleInputs.clear(); clusterBlasInputs.clear();
        ClusterLevelAccelStructBuildLimits triangles;
        triangles.SetMaxTriangleCount(2, 2);
        triangles.SetMaxVertexCount(3, 3);
        constexpr VkDeviceAddress tableAddress = 0x8000;
        ExplicitClusterAccelStructCommandInput buildInfo;
        buildInfo.SetInstantiateClusterTarget(triangles, 1, tableAddress + 24);
        buildInfo.SetArgumentAddress(0x4000);
        CommandBuffer commands;
        ExpectRejected(commands, [&] { buildInfo.SetClusterTarget(triangles, 1, tableAddress + 1); });
        buildInfo.SetScratchAddress(0x5000);
        commands.ExecuteClusterAccelStructIndirect(buildInfo);
        CommandBufferTestProbe::Record(commands);
        CHECK_TRUE(clusterCommands.size() == 1 && clusterCommands[0].input.opMode == VK_CLUSTER_ACCELERATION_STRUCTURE_OP_MODE_EXPLICIT_DESTINATIONS_NV &&
            clusterCommands[0].input.opType == VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_INSTANTIATE_TRIANGLE_CLUSTER_NV &&
            clusterCommands[0].dstAddressesArray.deviceAddress == tableAddress + 24 && clusterCommands[0].dstAddressesArray.size == 8 &&
            !clusterCommands[0].dstImplicitData && clusterTriangleInputs[0].maxClusterTriangleCount == 2,
            "Explicit instantiation must preserve the selected address within the table!");
        CheckExplicitTargetMoves(buildInfo, tableAddress + 24,
            VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_INSTANTIATE_TRIANGLE_CLUSTER_NV);

        auto rebound = buildInfo;
        rebound.CustomizeOperationCountAddress(0x6000);
        ClusterBottomLevelAccelStructBuildLimits layout;
        layout.SetMaxClusterCount(2, 4);
        rebound.SetBottomLevelAccelStructTarget(layout, 2, 0x7000);
        CommandBuffer replacements;
        rebound.SetScratchAddress(0x9000);
        ExpectRejected(replacements, [&] { rebound.SetBottomLevelAccelStructTarget(layout, 0, 0x7000); });
        replacements.ExecuteClusterAccelStructIndirect(rebound);
        rebound.SetInstantiateClusterTarget(triangles, 1, tableAddress + 24);
        replacements.ExecuteClusterAccelStructIndirect(rebound);
        const auto before = clusterCommands.size();
        CommandBufferTestProbe::Record(replacements);
        CHECK_TRUE(clusterCommands.size() == before + 2 &&
            clusterCommands[before].dstAddressesArray.deviceAddress == 0x7000 &&
            clusterCommands.back().dstAddressesArray.deviceAddress == tableAddress + 24 &&
            clusterCommands[before].scratchData == 0x9000 && clusterCommands.back().scratchData == 0x9000 &&
            clusterCommands.back().srcInfosCount == 0x6000 && clusterCommands.back().srcInfosArray.deviceAddress == 0x4000,
            "Target replacement must preserve arguments, count and literal scratch and leave the previous target intact on failure!");

        ExplicitClusterAccelStructCommandInput blasBuild;
        blasBuild.SetBottomLevelAccelStructTarget(layout, 1, tableAddress + 8);
        blasBuild.SetArgumentAddress(0x4000);
        CheckExplicitTargetMoves(blasBuild, tableAddress + 8,
            VK_CLUSTER_ACCELERATION_STRUCTURE_OP_TYPE_BUILD_CLUSTERS_BOTTOM_LEVEL_NV);
    }
}

void RunCommandBufferTests()
{
    TestRawClusterTargets();
    TestClusterCommandsWithoutScratch();
    TestExplicitTargetSnapshot();
    TestTemplateBuildCommands();
    TestMoveCommandsUseValueSnapshots();
    TestTemplateIndexQueryCommandsUseTriangleLimits();
    TestClusterBuildCommands();
    TestObjectBlasCommandsUseExternalBuffersAndSnapshots();
    TestAsValidationAndScratchSelection();
    TestNonIndexedTrianglesAndAabbMapping();
    TestStaticInstanceUploadIsExplicitAndAtomic();
    TestTlasCommandsDoNotUploadAndSnapshotInstanceCount();
    TestOrdinaryAsOrderedLimitsAndStorageConflicts();
    TestFlattenedViewportIsDeferred();
    TestOwnedAppendCallback();
    TestScalarRegionsAndOwnedBytes();
    TestPushConstantSnapshotAndValidation();
    TestImageClearTypesAndRanges();
    TestRenderPassScalars();
    TestDrawDispatchAndBindings();
    TestImageTransferSnapshotsAndFill();
    TestAccelerationStructureAndSbtSnapshots();
    TestPointerGeometrySnapshotAndPNextRejection();
    TestRecordingBatchBoundaries();
    TestInvalidCommandsDoNotAppend();
    TestBorrowedTransferBatching();
}
