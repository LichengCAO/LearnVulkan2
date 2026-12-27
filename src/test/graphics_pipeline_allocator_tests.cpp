#include "my_vulkan/allocator/private/pipeline_allocator.h"

struct GraphicsPipelineAllocatorTestAccess
{
    // A real 64-bit collision cannot be selected reliably across hash implementations.
    static void ForceCollisions(GraphicsPipelineAllocator& allocator)
    {
        allocator.m_hashMask = 0;
    }
};

namespace
{
template<class T>
auto Handle(uintptr_t id) -> T
{
    return reinterpret_cast<T>(id);
}

struct NativeCalls
{
    uint32_t creates = 0;
    VkResult result = VK_SUCCESS;
    std::vector<VkPipeline> destroyed;
};
NativeCalls native;

auto VKAPI_PTR CreatePipeline(VkDevice device, VkPipelineCache cache, uint32_t count,
    const VkGraphicsPipelineCreateInfo* info, const VkAllocationCallbacks*, VkPipeline* output) -> VkResult
{
    CHECK_TRUE(device == Handle<VkDevice>(1) && cache == Handle<VkPipelineCache>(2));
    CHECK_TRUE(count == 1 && info != nullptr && output != nullptr);
    ++native.creates;
    if (native.result == VK_SUCCESS)
        *output = Handle<VkPipeline>(native.creates);
    return native.result;
}

void VKAPI_PTR DestroyPipeline(VkDevice, VkPipeline pipeline, const VkAllocationCallbacks*)
{
    native.destroyed.push_back(pipeline);
}

struct ScopedPipelineStubs
{
    PFN_vkCreateGraphicsPipelines create = vkCreateGraphicsPipelines;
    PFN_vkDestroyPipeline destroy = vkDestroyPipeline;

    ScopedPipelineStubs()
    {
        native = {};
        vkCreateGraphicsPipelines = &CreatePipeline;
        vkDestroyPipeline = &DestroyPipeline;
    }
    ~ScopedPipelineStubs()
    {
        vkCreateGraphicsPipelines = create;
        vkDestroyPipeline = destroy;
    }
};

// Independent instances own the mutable arrays and entry name referenced by their create info.
struct PipelineInput
{
    char name[5] = "main";
    uint32_t values[2]{11, 22};
    VkSpecializationMapEntry entries[2]{{0, 0, 4}, {1, 4, 4}};
    VkSpecializationInfo specialization{2, entries, sizeof(values), values};
    VkPipelineShaderStageCreateInfo stages[2]{
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
            VK_SHADER_STAGE_VERTEX_BIT, Handle<VkShaderModule>(3), "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
            VK_SHADER_STAGE_FRAGMENT_BIT, Handle<VkShaderModule>(4), name, &specialization}};
    VkVertexInputBindingDescription bindings[2]{{0, 4}, {1, 8}};
    VkVertexInputAttributeDescription attributes[2]{{0, 0, VK_FORMAT_R32_SFLOAT}, {1, 1, VK_FORMAT_R32_SFLOAT}};
    VkPipelineVertexInputStateCreateInfo vertex{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        nullptr, 0, 2, bindings, 2, attributes};
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkViewport viewports[2]{{0, 0, 64, 64, 0, 1}, {0, 0, 32, 32, 0, 1}};
    VkRect2D scissors[2]{{{}, {64, 64}}, {{}, {32, 32}}};
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        nullptr, 0, 2, viewports, 2, scissors};
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    VkSampleMask masks[2]{0xffffffffu, 0xffu};
    VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        nullptr, 0, VK_SAMPLE_COUNT_64_BIT, VK_FALSE, 0, masks};
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState attachments[2]{};
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 2, attachments};
    VkDynamicState states[2]{VK_DYNAMIC_STATE_LINE_WIDTH, VK_DYNAMIC_STATE_DEPTH_BIAS};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, states};
    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, nullptr, 0, 2, stages,
        &vertex, &assembly, nullptr, &viewport, &raster, &samples, &depth, &blend, &dynamic,
        Handle<VkPipelineLayout>(5), Handle<VkRenderPass>(6), 0, VK_NULL_HANDLE, -1};

    PipelineInput()
    {
        raster.lineWidth = 1;
        depth.stencilTestEnable = VK_TRUE;
        depth.back.compareOp = VK_COMPARE_OP_EQUAL;
        depth.back.compareMask = 0xffu;
        attachments[1].colorWriteMask = VK_COLOR_COMPONENT_A_BIT;
        attachments[1].blendEnable = VK_TRUE;
        attachments[1].srcAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA;
    }
    PipelineInput(const PipelineInput&) = delete;
    auto operator=(const PipelineInput&) -> PipelineInput& = delete;

    auto Allocate(GraphicsPipelineAllocator& allocator) const -> VkPipeline
    {
        return allocator.AllocateGraphicsPipeline(info, Handle<VkPipelineCache>(2));
    }
};

void TestOwnedGraphicsInputs()
{
    ScopedPipelineStubs stubs;
    GraphicsPipelineAllocator allocator;
    allocator.Create(Handle<VkDevice>(1));
    PipelineInput copy;
    VkPipeline original;
    {
        PipelineInput source;
        original = source.Allocate(allocator);
        CHECK_TRUE(original != VK_NULL_HANDLE && copy.Allocate(allocator) == original && native.creates == 1,
            "Equal inputs backed by distinct storage should share a pipeline!");
        source.name[0] = 'M';
        source.values[1]++;
        source.attributes[1].offset = 4;
        CHECK_TRUE(source.Allocate(allocator) != original && native.creates == 2,
            "Mutating the same caller storage should produce a new pipeline!");
        CHECK_TRUE(copy.Allocate(allocator) == original && native.creates == 2,
            "Editing caller data must leave the published key unchanged!");
    }
    CHECK_TRUE(copy.Allocate(allocator) == original && native.creates == 2,
        "A pipeline key should outlive its source data!");
}

void TestGraphicsInputDifferences()
{
    ScopedPipelineStubs stubs;
    GraphicsPipelineAllocator allocator;
    GraphicsPipelineAllocatorTestAccess::ForceCollisions(allocator);
    allocator.Create(Handle<VkDevice>(1));
    PipelineInput baseline;
    const auto original = baseline.Allocate(allocator);
    const auto expectDistinct = [&](const char* field, auto change)
    {
        PipelineInput changed;
        change(changed);
        const auto before = native.creates;
        const auto pipeline = changed.Allocate(allocator);
        CHECK_TRUE(pipeline != VK_NULL_HANDLE && pipeline != original && native.creates == before + 1,
            std::string("Expected a new graphics pipeline for ") + field);
        CHECK_TRUE(changed.Allocate(allocator) == pipeline && baseline.Allocate(allocator) == original &&
            native.creates == before + 1, std::string("Cache lost an entry after changing ") + field);
    };
    expectDistinct("flags", [](auto& p) { p.info.flags = VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT; });
    expectDistinct("module", [](auto& p) { p.stages[1].module = Handle<VkShaderModule>(7); });
    expectDistinct("entry point", [](auto& p) { p.name[3] = 'N'; });
    expectDistinct("specialization map", [](auto& p) { p.entries[1].constantID++; });
    expectDistinct("specialization data", [](auto& p) { p.values[1] ^= 0x80000000u; });
    expectDistinct("vertex binding", [](auto& p) { p.bindings[1].stride = 12; });
    expectDistinct("vertex attribute", [](auto& p) { p.attributes[1].offset = 4; });
    expectDistinct("topology", [](auto& p) { p.assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP; });
    expectDistinct("viewport", [](auto& p) { p.viewports[1].width = 16; });
    expectDistinct("scissor", [](auto& p) { p.scissors[1].extent.width = 16; });
    expectDistinct("culling", [](auto& p) { p.raster.cullMode = VK_CULL_MODE_FRONT_BIT; });
    expectDistinct("second sample mask word", [](auto& p) { p.masks[1]++; });
    expectDistinct("back stencil reference", [](auto& p) { p.depth.back.reference++; });
    expectDistinct("blend attachment", [](auto& p) { p.attachments[1].alphaBlendOp = VK_BLEND_OP_SUBTRACT; });
    expectDistinct("blend constants", [](auto& p) { p.blend.blendConstants[3] = 0.5f; });
    expectDistinct("dynamic states", [](auto& p) { p.states[1] = VK_DYNAMIC_STATE_BLEND_CONSTANTS; });
    expectDistinct("layout", [](auto& p) { p.info.layout = Handle<VkPipelineLayout>(7); });
    expectDistinct("render pass", [](auto& p) { p.info.renderPass = Handle<VkRenderPass>(7); });
    expectDistinct("subpass", [](auto& p) { p.info.subpass++; });

    PipelineInput derivative;
    derivative.info.flags = VK_PIPELINE_CREATE_DERIVATIVE_BIT;
    derivative.info.basePipelineHandle = Handle<VkPipeline>(100);
    const auto derived = derivative.Allocate(allocator);
    derivative.info.basePipelineHandle = Handle<VkPipeline>(101);
    CHECK_TRUE(derivative.Allocate(allocator) != derived, "Different base pipelines must not alias!");
}

void TestDynamicViewportAndScissor()
{
    ScopedPipelineStubs stubs;
    GraphicsPipelineAllocator allocator;
    allocator.Create(Handle<VkDevice>(1));
    PipelineInput input;
    input.states[0] = VK_DYNAMIC_STATE_VIEWPORT;
    input.states[1] = VK_DYNAMIC_STATE_SCISSOR;
    input.viewport.pViewports = nullptr;
    input.viewport.pScissors = nullptr;
    const auto original = input.Allocate(allocator);
    input.viewport.pViewports = input.viewports;
    input.viewport.pScissors = input.scissors;
    CHECK_TRUE(input.Allocate(allocator) == original && native.creates == 1,
        "Dynamic viewport and scissor arrays are ignored even when present!");
    input.viewport.viewportCount = 1;
    input.viewport.scissorCount = 1;
    CHECK_TRUE(input.Allocate(allocator) != original && native.creates == 2,
        "Dynamic viewport and scissor counts remain part of the pipeline state!");
}

void TestCollidingPipelineLifetime()
{
    ScopedPipelineStubs stubs;
    GraphicsPipelineAllocator allocator;
    GraphicsPipelineAllocatorTestAccess::ForceCollisions(allocator);
    allocator.Create(Handle<VkDevice>(1));
    PipelineInput a;
    PipelineInput b;
    b.values[1]++;
    const auto first = a.Allocate(allocator);
    native.result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    const auto [failed, result] = allocator.AllocateGraphicsPipelineWithResult(b.info, Handle<VkPipelineCache>(2));
    CHECK_TRUE(failed == VK_NULL_HANDLE && result == native.result && native.creates == 2,
        "A colliding miss must report native failure independently of the cached pipeline!");
    native.result = VK_SUCCESS;
    const auto second = b.Allocate(allocator);
    CHECK_TRUE(first != second && a.Allocate(allocator) == first && b.Allocate(allocator) == second &&
        native.creates == 3, "Retry must publish a distinct, reusable pipeline in the same bucket!");
    auto borrowed = first;
    CHECK_TRUE(allocator.FreeGraphicsPipeline(borrowed) && borrowed == VK_NULL_HANDLE &&
        allocator.HasGraphicsPipeline(first) && allocator.HasGraphicsPipeline(second) &&
        native.destroyed.empty() && a.Allocate(allocator) == first && native.creates == 3,
        "Free must only clear the borrow, preserving both colliding cache entries!");
    allocator.Destroy();
    CHECK_TRUE(native.destroyed.size() == 2 &&
        ((native.destroyed[0] == first && native.destroyed[1] == second) ||
         (native.destroyed[0] == second && native.destroyed[1] == first)),
        "Cache teardown must destroy each successful pipeline exactly once!");
}

void TestUnsupportedGraphicsChains()
{
    ScopedPipelineStubs stubs;
    GraphicsPipelineAllocator allocator;
    allocator.Create(Handle<VkDevice>(1));
    PipelineInput input;
    const auto original = input.Allocate(allocator);
    VkBaseInStructure unsupported{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    auto expectRejected = [&](const void*& slot)
    {
        slot = &unsupported;
        try { input.Allocate(allocator); }
        catch (const std::runtime_error&)
        {
            slot = nullptr;
            return;
        }
        CHECK_TRUE(false, "Unsupported graphics pNext must be rejected even on an otherwise identical request!");
    };
    expectRejected(input.info.pNext);
    expectRejected(input.stages[1].pNext);
    expectRejected(input.vertex.pNext);
    expectRejected(input.assembly.pNext);
    expectRejected(input.viewport.pNext);
    expectRejected(input.raster.pNext);
    expectRejected(input.samples.pNext);
    expectRejected(input.depth.pNext);
    expectRejected(input.blend.pNext);
    expectRejected(input.dynamic.pNext);
    CHECK_TRUE(input.Allocate(allocator) == original && native.creates == 1,
        "Unsupported chains must neither reach Vulkan nor displace existing pipelines!");

    VkPipelineShaderStageCreateInfo stages[4]{input.stages[0], input.stages[1], input.stages[0], input.stages[0]};
    stages[2].stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
    stages[3].stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    input.info.pStages = stages;
    input.info.stageCount = 4;
    input.assembly.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
    VkPipelineTessellationStateCreateInfo tessellation{VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO};
    input.info.pTessellationState = &tessellation;
    tessellation.patchControlPoints = 3;
    const auto triangles = input.Allocate(allocator);
    expectRejected(tessellation.pNext);
    tessellation.patchControlPoints = 4;
    CHECK_TRUE(input.Allocate(allocator) != triangles && native.creates == 3,
        "Tessellation state must distinguish patch sizes and reject unsupported chains!");
}
}

void RunGraphicsPipelineAllocatorTests()
{
    TestOwnedGraphicsInputs();
    TestGraphicsInputDifferences();
    TestDynamicViewportAndScissor();
    TestCollidingPipelineLifetime();
    TestUnsupportedGraphicsChains();
}
