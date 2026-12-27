#include "my_vulkan/allocator/private/pipeline_allocator.h"

#include <algorithm>
#include <type_traits>

struct ComputePipelineAllocatorTestAccess
{
    static void ForceCollisions(ComputePipelineAllocator& allocator)
    {
        allocator.m_hashMask = 0;
    }
};

struct RayTracingPipelineAllocatorTestAccess
{
    static void ForceCollisions(RayTracingPipelineAllocator& allocator)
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

auto CreatePipeline(VkDevice device, VkPipelineCache cache, uint32_t count, VkPipeline* output) -> VkResult
{
    ++native.creates;
    CHECK_TRUE(device == Handle<VkDevice>(1) && cache == Handle<VkPipelineCache>(2));
    CHECK_TRUE(count == 1 && output != nullptr);
    if (native.result == VK_SUCCESS)
        *output = Handle<VkPipeline>(native.creates);
    return native.result;
}

auto VKAPI_PTR CreateCompute(VkDevice device, VkPipelineCache cache, uint32_t count,
    const VkComputePipelineCreateInfo* info, const VkAllocationCallbacks*, VkPipeline* output) -> VkResult
{
    CHECK_TRUE(info != nullptr);
    return CreatePipeline(device, cache, count, output);
}

auto VKAPI_PTR CreateRayTracing(VkDevice device, VkDeferredOperationKHR operation, VkPipelineCache cache,
    uint32_t count, const VkRayTracingPipelineCreateInfoKHR* info, const VkAllocationCallbacks*, VkPipeline* output) -> VkResult
{
    CHECK_TRUE(info != nullptr && operation == VK_NULL_HANDLE);
    return CreatePipeline(device, cache, count, output);
}

void VKAPI_PTR DestroyPipeline(VkDevice, VkPipeline pipeline, const VkAllocationCallbacks*)
{
    native.destroyed.push_back(pipeline);
}

struct ScopedPipelineStubs
{
    PFN_vkCreateComputePipelines compute = vkCreateComputePipelines;
    PFN_vkCreateRayTracingPipelinesKHR rayTracing = vkCreateRayTracingPipelinesKHR;
    PFN_vkDestroyPipeline destroy = vkDestroyPipeline;

    ScopedPipelineStubs()
    {
        native = {};
        vkCreateComputePipelines = &CreateCompute;
        vkCreateRayTracingPipelinesKHR = &CreateRayTracing;
        vkDestroyPipeline = &DestroyPipeline;
    }
    ~ScopedPipelineStubs()
    {
        vkCreateComputePipelines = compute;
        vkCreateRayTracingPipelinesKHR = rayTracing;
        vkDestroyPipeline = destroy;
    }
};

// Each fixture owns all the data its create info references.
struct StageData
{
    char name[5] = "main";
    uint32_t values[3]{11, 22, 33};
    VkSpecializationMapEntry entries[2]{{0, 0, 4}, {1, 4, 4}};
    VkSpecializationInfo specialization{2, entries, sizeof(values), values};

    StageData() = default;
    StageData(const StageData&) = delete;
    auto operator=(const StageData&) -> StageData& = delete;
};

struct ComputeInput : StageData
{
    using Allocator = ComputePipelineAllocator;
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
            VK_SHADER_STAGE_COMPUTE_BIT, Handle<VkShaderModule>(3), name, &specialization},
        Handle<VkPipelineLayout>(4), VK_NULL_HANDLE, -1};

    auto Stage() -> VkPipelineShaderStageCreateInfo& { return info.stage; }
    auto Allocate(Allocator& allocator, VkPipelineCache cache = Handle<VkPipelineCache>(2)) const -> VkPipeline
    {
        return allocator.AllocateComputePipeline(info, cache);
    }
    auto TryAllocate(Allocator& allocator) const -> std::pair<VkPipeline, VkResult>
    {
        return allocator.AllocateComputePipelineWithResult(info, Handle<VkPipelineCache>(2));
    }
};

struct RayTracingInput : StageData
{
    using Allocator = RayTracingPipelineAllocator;
    VkPipelineShaderStageCreateInfo stages[2]{
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
            VK_SHADER_STAGE_RAYGEN_BIT_KHR, Handle<VkShaderModule>(3), "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
            VK_SHADER_STAGE_MISS_BIT_KHR, Handle<VkShaderModule>(5), name, &specialization}};
    VkRayTracingShaderGroupCreateInfoKHR groups[2]{
        {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr,
            VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 0, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR},
        {VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR, nullptr,
            VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR, 1, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR, VK_SHADER_UNUSED_KHR}};
    VkPipeline handles[2]{Handle<VkPipeline>(100), Handle<VkPipeline>(101)};
    VkPipelineLibraryCreateInfoKHR library{VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR, nullptr, 2, handles};
    VkRayTracingPipelineInterfaceCreateInfoKHR sizes{
        VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_INTERFACE_CREATE_INFO_KHR, nullptr, 32, 8};
    VkDynamicState state = VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR;
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 1, &state};
    VkRayTracingPipelineClusterAccelerationStructureCreateInfoNV cluster{
        VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CLUSTER_ACCELERATION_STRUCTURE_CREATE_INFO_NV, nullptr, VK_FALSE};
    VkRayTracingPipelineCreateInfoKHR info{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR, &cluster, 0,
        2, stages, 2, groups, 1, &library, &sizes, &dynamic, Handle<VkPipelineLayout>(4), VK_NULL_HANDLE, -1};

    auto Stage() -> VkPipelineShaderStageCreateInfo& { return stages[1]; }
    auto Allocate(Allocator& allocator, VkPipelineCache cache = Handle<VkPipelineCache>(2)) const -> VkPipeline
    {
        return allocator.AllocateRayTracingPipeline(info, cache, VK_NULL_HANDLE);
    }
    auto TryAllocate(Allocator& allocator) const -> std::pair<VkPipeline, VkResult>
    {
        return allocator.AllocateRayTracingPipelineWithResult(info, Handle<VkPipelineCache>(2), VK_NULL_HANDLE);
    }
};

template<class Input>
void TestOwnedInputs()
{
    ScopedPipelineStubs stubs;
    typename Input::Allocator allocator;
    allocator.Create(Handle<VkDevice>(1));
    Input copy;
    VkPipeline original;
    {
        Input source;
        original = source.Allocate(allocator);
        CHECK_TRUE(original != VK_NULL_HANDLE && copy.Allocate(allocator, VK_NULL_HANDLE) == original && native.creates == 1,
            "Equal inputs in independent storage must share a pipeline across native caches!");
        source.name[0] = 'M';
        source.entries[1].constantID++;
        source.values[1]++;
        if constexpr (std::is_same_v<Input, RayTracingInput>)
        {
            source.stages[0].module = Handle<VkShaderModule>(8);
            source.groups[1].generalShader = 0;
            source.handles[1] = Handle<VkPipeline>(102);
            source.sizes.maxPipelineRayPayloadSize++;
            source.state = VK_DYNAMIC_STATE_VIEWPORT;
            source.cluster.allowClusterAccelerationStructure = VK_TRUE;
        }
        CHECK_TRUE(source.Allocate(allocator) != original && copy.Allocate(allocator) == original && native.creates == 2,
            "Edits to caller storage must leave the published key unchanged!");
    }
    CHECK_TRUE(copy.Allocate(allocator) == original && native.creates == 2,
        "Cached keys must outlive the caller's input!");
}

template<class Input>
void TestCollisions(void (*forceCollisions)(typename Input::Allocator&), auto freePipeline, auto hasPipeline)
{
    ScopedPipelineStubs stubs;
    typename Input::Allocator allocator;
    forceCollisions(allocator);
    allocator.Create(Handle<VkDevice>(1));
    Input baseline;
    Input changed;
    changed.values[1]++;
    const auto first = baseline.Allocate(allocator);
    native.result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    const auto [failed, result] = changed.TryAllocate(allocator);
    CHECK_TRUE(failed == VK_NULL_HANDLE && result == native.result && native.creates == 2,
        "A colliding miss must report native failure!");
    native.result = VK_SUCCESS;
    const auto second = changed.Allocate(allocator);
    CHECK_TRUE(second != VK_NULL_HANDLE && second != first && changed.Allocate(allocator) == second &&
        baseline.Allocate(allocator) == first && native.creates == 3,
        "Retry must publish a distinct reusable pipeline in the same bucket!");
    auto borrowed = first;
    CHECK_TRUE((allocator.*freePipeline)(borrowed) && borrowed == VK_NULL_HANDLE && native.destroyed.empty() &&
        (allocator.*hasPipeline)(first) && (allocator.*hasPipeline)(second) &&
        baseline.Allocate(allocator) == first && native.creates == 3,
        "Free must only clear the borrow and retain both entries!");
    allocator.Destroy();
    CHECK_TRUE(native.destroyed.size() == 2 && std::count(native.destroyed.begin(), native.destroyed.end(), first) == 1 &&
        std::count(native.destroyed.begin(), native.destroyed.end(), second) == 1,
        "Cache teardown must destroy each successful pipeline exactly once!");
}

template<class Input>
void TestKeyFields(void (*forceCollisions)(typename Input::Allocator&))
{
    ScopedPipelineStubs stubs;
    typename Input::Allocator allocator;
    forceCollisions(allocator);
    allocator.Create(Handle<VkDevice>(1));
    Input baseline;
    const auto original = baseline.Allocate(allocator);
    // Isolate individual fields, including combinations that only the Vulkan stub accepts.
    const auto distinct = [&](const char* field, auto change)
    {
        Input changed;
        change(changed);
        const auto before = native.creates;
        const auto pipeline = changed.Allocate(allocator);
        CHECK_TRUE(pipeline != VK_NULL_HANDLE && pipeline != original && native.creates == before + 1,
            std::string("Expected a distinct pipeline for ") + field);
        CHECK_TRUE(changed.Allocate(allocator) == pipeline && baseline.Allocate(allocator) == original &&
            native.creates == before + 1, std::string("Cache lost an entry after changing ") + field);
    };
    distinct("flags", [](auto& p) { p.info.flags = VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT; });
    distinct("layout", [](auto& p) { p.info.layout = Handle<VkPipelineLayout>(6); });
    distinct("base handle", [](auto& p) { p.info.basePipelineHandle = Handle<VkPipeline>(103); });
    distinct("base index", [](auto& p) { p.info.basePipelineIndex = 0; });
    distinct("stage flags", [](auto& p) { p.Stage().flags = VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT; });
    distinct("stage type", [](auto& p) { p.Stage().stage = VK_SHADER_STAGE_CALLABLE_BIT_KHR; });
    distinct("module", [](auto& p) { p.Stage().module = Handle<VkShaderModule>(7); });
    distinct("entry name", [](auto& p) { p.name[3] = 'N'; });
    distinct("specialization", [](auto& p) { p.Stage().pSpecializationInfo = nullptr; });
    distinct("entry count", [](auto& p) { p.specialization.mapEntryCount = 1; });
    distinct("constant ID", [](auto& p) { p.entries[1].constantID++; });
    distinct("offset", [](auto& p) { p.entries[1].offset = 0; });
    distinct("size", [](auto& p) { p.entries[1].size = 2; });
    distinct("data", [](auto& p) { p.values[1] ^= 0x80000000u; });
    distinct("data size", [](auto& p) { p.specialization.dataSize -= sizeof(uint32_t); });
    distinct("unmapped data", [](auto& p) { p.values[2]++; });

    VkBaseInStructure unsupported{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    const auto reject = [&](auto change)
    {
        Input invalid;
        change(invalid);
        const auto before = native.creates;
        try { invalid.Allocate(allocator); }
        catch (const std::runtime_error&)
        {
            CHECK_TRUE(baseline.Allocate(allocator) == original && native.creates == before,
                "Unsupported inputs must leave the cache and native call count unchanged!");
            return;
        }
        CHECK_TRUE(false, "Unsupported input must be rejected even on an otherwise identical request!");
    };
    reject([&](auto& p) { p.info.pNext = &unsupported; });
    reject([&](auto& p) { p.Stage().pNext = &unsupported; });
    reject([](auto& p) { p.Stage().pName = nullptr; });
    reject([](auto& p) { p.specialization.pData = nullptr; });
    reject([](auto& p) { p.specialization.pMapEntries = nullptr; });

    if constexpr (std::is_same_v<Input, RayTracingInput>)
    {
        distinct("stage count", [](auto& p) { p.info.stageCount = 1; });
        distinct("stage order", [](auto& p) { std::swap(p.stages[0], p.stages[1]); });
        distinct("group count", [](auto& p) { p.info.groupCount = 1; });
        distinct("group order", [](auto& p) { std::swap(p.groups[0], p.groups[1]); });
        distinct("group type", [](auto& p) { p.groups[1].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR; });
        distinct("general", [](auto& p) { p.groups[1].generalShader = 0; });
        distinct("closest hit", [](auto& p) { p.groups[1].closestHitShader = 0; });
        distinct("any hit", [](auto& p) { p.groups[1].anyHitShader = 0; });
        distinct("intersection", [](auto& p) { p.groups[1].intersectionShader = 0; });
        distinct("recursion depth", [](auto& p) { p.info.maxPipelineRayRecursionDepth++; });
        distinct("library info", [](auto& p) { p.info.pLibraryInfo = nullptr; });
        distinct("empty library list", [](auto& p) { p.library.libraryCount = 0; });
        distinct("library count", [](auto& p) { p.library.libraryCount = 1; });
        distinct("library handle", [](auto& p) { p.handles[1] = Handle<VkPipeline>(102); });
        distinct("library order", [](auto& p) { std::swap(p.handles[0], p.handles[1]); });
        distinct("library interface", [](auto& p) { p.info.pLibraryInterface = nullptr; });
        distinct("payload size", [](auto& p) { p.sizes.maxPipelineRayPayloadSize++; });
        distinct("hit attribute size", [](auto& p) { p.sizes.maxPipelineRayHitAttributeSize++; });
        distinct("dynamic info", [](auto& p) { p.info.pDynamicState = nullptr; });
        distinct("dynamic count", [](auto& p) { p.dynamic.dynamicStateCount = 0; });
        distinct("dynamic state", [](auto& p) { p.state = VK_DYNAMIC_STATE_VIEWPORT; });
        distinct("dynamic flag", [](auto& p) { p.dynamic.flags = 1; });
        distinct("CLAS absent", [](auto& p) { p.info.pNext = nullptr; });
        distinct("CLAS enabled", [](auto& p) { p.cluster.allowClusterAccelerationStructure = VK_TRUE; });
        reject([&](auto& p) { p.groups[1].pNext = &unsupported; });
        reject([&](auto& p) { p.groups[1].pShaderGroupCaptureReplayHandle = &unsupported; });
        reject([&](auto& p) { p.library.pNext = &unsupported; });
        reject([&](auto& p) { p.sizes.pNext = &unsupported; });
        reject([&](auto& p) { p.dynamic.pNext = &unsupported; });
        reject([&](auto& p) { p.cluster.pNext = &unsupported; });
        reject([&](auto& p) { p.cluster.pNext = &baseline.cluster; });
    }
}
}

void RunComputeRayTracingPipelineAllocatorTests()
{
    TestOwnedInputs<ComputeInput>();
    TestOwnedInputs<RayTracingInput>();
    TestCollisions<ComputeInput>(ComputePipelineAllocatorTestAccess::ForceCollisions,
        &ComputePipelineAllocator::FreeComputePipeline, &ComputePipelineAllocator::HasComputePipeline);
    TestCollisions<RayTracingInput>(RayTracingPipelineAllocatorTestAccess::ForceCollisions,
        &RayTracingPipelineAllocator::FreeRayTracingPipeline, &RayTracingPipelineAllocator::HasRayTracingPipeline);
    TestKeyFields<ComputeInput>(ComputePipelineAllocatorTestAccess::ForceCollisions);
    TestKeyFields<RayTracingInput>(RayTracingPipelineAllocatorTestAccess::ForceCollisions);
}
