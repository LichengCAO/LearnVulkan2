# Reflection-driven programs and independent resources

## Command API

~~~cpp
void BindGraphicsProgram(GraphicsShaderProgram& inProgram,
    const GraphicsPipelineStateInfo& inStateInfo = {});
void BindComputeProgram(ComputeShaderProgram& inProgram);
void BindRayTracingProgram(RayTracingShaderProgram& inProgram);
void BindGraphicsShaderResource(const ShaderResources& inResources);
void BindComputeShaderResource(const ShaderResources& inResources);
void BindRayTracingShaderResource(const ShaderResources& inResources);
void AppendCommand(std::function<void(VkCommandBuffer)> inRecord);
~~~

Pipeline commands select programs independently for each bind point and never accept
resources. Each typed resource entry uses its own bind point's selected program and
reports an error if none was bound. It snapshots the complete settings and resolves
names immediately. Binding another kind of pipeline preserves the other selections.
Rendering, pipeline and descriptor preparation runs serially before worker
recording. Each buffer with bindings, dynamic state, push constants or execution commands remains
one Vulkan command buffer, including when it exceeds 256 commands. The previous untyped
BindShaderResources entry is removed.

CommandBuffer member operations return void and enqueue owned commands. Buffer,
Image, PipelineLayout and ShaderBindingTable arguments use existing resource
objects; rendering uses RenderPassDesc and FramebufferDesc CPU descriptions.
Rectangles, viewports, buffer copy regions and image clear ranges are scalar
parameters; complex image transfer regions retain
their Vulkan structures. CPU arrays and bytes are copied when enqueued; Vulkan
resource lifetimes still follow their class contracts. Rendering attachment
handles remain caller-owned through preparation, recording and GPU completion;
explicit KeepAlive(Image/ImageView) can retain them. Other typed image commands
and descriptor resources keep their existing retention behavior. AppendCommand
owns its callback and invokes it later during recording, in stream order.
Capture parameters by value; captured references
must remain valid until recording finishes. Empty callbacks are rejected before
enqueuing. The callback must preserve the tracked render-pass lifecycle and
Program/ShaderResource bindings; use member functions to change those states.
Any buffer containing a callback remains one native Vulkan command buffer.
RenderGraph compiled commands use a private borrowed-command entry; their owners
must keep them alive until asynchronous recording completes.

## Default graphics setup

~~~cpp
GraphicsShaderProgramCreateInfo createInfo;
createInfo.AddVertexShader("scene.spv")
          .AddFragmentShader("scene.spv");
createInfo.SetDefaultColorAttachment(0, VK_FORMAT_R8G8B8A8_UNORM);
createInfo.SetDefaultDepthAttachment(VK_FORMAT_D32_SFLOAT); // Optional.
createInfo.Finalize();
GraphicsShaderProgram program;
device.CreateGraphicsShaderProgram(program, createInfo);
const RenderPassDesc& passDesc = program.GetDefaultRenderPassDesc();

FramebufferDesc framebuffer;
ImageViewInfo attachmentView;
attachmentView.CustomizeMipLevels(0, 1);
auto colorAttachment = colorImage.View(attachmentView);
auto depthAttachment = depthImage.View(attachmentView);
framebuffer.SetImageView("outColor", colorAttachment); // Shader output name.
framebuffer.SetImageView("__depth", depthAttachment);

ShaderResources resources;
resources.SetBuffer("camera", cameraBuffer);
resources.SetCombinedImageSampler("albedo", albedoImage.View(), sampler);
CommandBuffer commands;
commands.KeepAlive(colorAttachment);
commands.KeepAlive(depthAttachment);
commands.BeginRenderPass(passDesc, framebuffer, 0, 0, width, height);
commands.BindGraphicsProgram(program);
commands.BindGraphicsShaderResource(resources);
commands.SetViewport(0.0f, 0.0f, float(width), float(height));
commands.SetScissor(0, 0, width, height);
// BindVertexBuffers and BindIndexBuffer take Buffer objects when needed.
commands.Draw(3);
commands.EndRenderPass();
~~~

Color configuration must cover every reflected fragment output location exactly;
sparse locations preserve unused subpass color slots. The caller supplies formats,
which must match the shader numeric category. SetDefaultColorAttachment's optional
finalLayout defaults to VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL. Swapchain output
can specify VK_IMAGE_LAYOUT_PRESENT_SRC_KHR.

Default attachments use one sample, CLEAR/STORE, transparent black, and depth 1.
BeginRenderPass uses those clear defaults; its clearValues overload copies explicit overrides.
Attachment names are fragment output names, or color<location> for unnamed outputs.
Depth uses __depth; avoid that name for fragment outputs. The program retains its
default immutable RenderPassDesc. FramebufferDesc snapshots view IDs, raw handles
and metadata without retaining images or views. The caller supplies attachment
lifetime through preparation, recording and GPU execution; the example uses
explicit KeepAlive calls for command retention.

Vertex pipelines use triangle lists; mesh shaders supply their output topology.
Both paths use back-face culling, counter-clockwise fronts, disabled blending and
dynamic viewport/scissor. Depth test/write and LESS_OR_EQUAL are enabled
when the selected subpass has depth. Simple vertex inputs are packed into binding 0,
sorted by location, with vertex rate. Explicit AddVertexAttribute calls replace
all inferred vertex descriptions. Matrices, arrays, interface blocks, packed component
layouts and 64-bit inputs require explicit vertex descriptions. For complex inputs,
Create retains the default RenderPassDesc and defers pipeline creation until explicit
vertex state is supplied.

AddVertexAttribute takes `inBinding`, `inLocation`, `inOffset`, `inStride`, `inFormat`
and an optional `inInputRate` defaulting to VK_VERTEX_INPUT_RATE_VERTEX. Offset and
stride are byte counts. Attributes sharing a binding must have the same stride and
input rate; duplicate locations and conflicting binding settings throw without
changing the existing layout. Binding descriptions are merged by binding number,
and attributes are sorted by location, so insertion order does not affect PSO reuse.
Adding attributes only updates Host state. Reset clears the explicit layout and
restores reflection defaults.

~~~cpp
GraphicsPipelineStateInfo state;
state.AddVertexAttribute(0, 0, 0, 20, VK_FORMAT_R32G32B32_SFLOAT);
state.AddVertexAttribute(0, 1, 12, 20, VK_FORMAT_R32G32_SFLOAT);
state.AddVertexAttribute(1, 2, 0, 16, VK_FORMAT_R32G32B32A32_SFLOAT,
    VK_VERTEX_INPUT_RATE_INSTANCE);
~~~

Without default attachment configuration, finalize a RenderPassDesc and select it
with GraphicsPipelineStateInfo::SetRenderPassSubpass(desc, index). Graphics binding
checks compatibility with the active rendering description and subpass.
Begin/EndRenderPass and NextSubpass clear only graphics selection; compute and
ray tracing selections survive. Compute/ray tracing
pipeline and resource bindings require no active rendering scope. Graphics resource
binding requires an inline render pass and a program selected in the current subpass.

Both BeginRenderPass overloads require a pass description, framebuffer description
and rectangle; the second also accepts a span of clear-value overrides. Host
enqueue copies their CPU snapshots without Vulkan calls. Serial preparation
resolves native rendering handles even for a buffer with no Program binding;
Record uses the prepared handles without cache lookup or creation. Direct native
access uses `device.GetOrCreateRenderPass(desc)` and
`device.GetOrCreateFramebuffer(desc, framebuffer)`. The Device owns these handles
until teardown and internally serializes only its rendering caches. See
[rendering ownership](resource_lifetimes.md#rendering-descriptions-and-native-cache)
for attachment identities, cache lifetime and synchronization.

## Shader selection and compute

Every shader argument uses a SPIR-V path (`std::string_view`). Builders immediately
copy paths; explicitly empty paths are errors. Files are read during `Create()`.
Each module may contain at most one entry per stage. Loading rejects duplicate stages,
including stages unused by the requested program, before creating a Vulkan module.
The function name or hit parameter position supplies the expected stage. Its unique
entry is used automatically, with its actual SPIR-V name, which need not be `"main"`.
Different stages in one file may have identical entry names.

~~~cpp
GraphicsShaderProgramCreateInfo graphics;
graphics.AddVertexShader("scene.spv")
        .AddFragmentShader("scene.spv").Finalize(); // One candidate in each stage.
GraphicsShaderProgram graphicsProgram;
device.CreateGraphicsShaderProgram(graphicsProgram, graphics);

ComputeShaderProgramCreateInfo compute;
compute.SetShader("compute.spv").CustomizePipelineCache(pipelineCache).Finalize();
ComputeShaderProgram program;
device.CreateComputeShaderProgram(program, compute);
~~~

Graphics exposes `AddVertexShader`, `AddFragmentShader`, `AddGeometryShader`,
`AddTaskShader`, and `AddMeshShader`, all with the same path-only signature
and a reference return for chaining. Adding the same stage twice fails immediately.
`Finalize()` requires vertex with optional geometry, or mesh with optional task; task
requires mesh and the two paths cannot be mixed. Fragment is optional on either path.
Mesh pipelines omit vertex input and input assembly state. Tessellation and patch
state are outside this interface. `Reset()` clears all shaders and default attachments.
Compute's CreateInfo uses `SetShader(path)`; its `Reset()` clears the shader and
pipeline cache. The Program itself has no public Create/Destroy/Reset. Creation
through MyDevice requires finalized input and an empty target, publishes only on
success, and permits retry after failure. Program destruction releases its module
wrappers and Host metadata; native module/pipeline/layout handles remain Device-cached. Keep
the Device alive and complete native uses before scope exit or owning-pointer
reset. Creation and destruction require caller synchronization of their shared
state; see [Program ownership](resource_lifetimes.md#shader-program-ownership).

Host finalization groups module requests by exact file string and deduplicates
pipeline stages by `(file string, stage)` in first-use order, without normalizing
paths. Device creation separately deduplicates native modules by complete final
SPIR-V content, using a hash bucket plus full word comparison. Different paths
with identical code therefore share native handles across Programs. Only
selected entries contribute descriptors, push constants, vertex inputs and fragment
outputs, including automatic vertex and attachment defaults. A declared but unused
resource is excluded. Resources used only by unrequested stages do not affect the
layout. Different requested stages using the same binding merge their stage masks.

`ShaderModuleCreateInfo::Finalize()` loads, validates and reflects every stage in
a module without native creation. Device's private creation helper obtains a cached
native handle and retains that finalized snapshot in an internal ShaderModule.
`GetShaderStageInfo(stage)` returns a Vulkan stage whose entry name stays valid
while the wrapper retains its snapshot. `GetEntryReflection(stage)` returns a
const reference to the same entry; the stage name points into its owned string.
ShaderModule exposes no Create/Destroy. Native cache entries survive wrapper
cleanup and are released at Device teardown; see [module ownership](resource_lifetimes.md#shader-module-ownership).
The public module configuration wrapper and generic graphics shader addition API
have been removed. Missing files, invalid SPIR-V, missing/duplicate stages and
illegal stage combinations raise exceptions. Failed program creation releases
temporary wrappers and Host state; already published native cache entries remain
available for retries.

## Ray tracing programs

~~~cpp
RayTracingShaderProgramCreateInfo builder;
builder.AddRayGenerationShaderGroup("main", "scene.spv")
       .AddMissShaderGroup("background", "scene.spv").Finalize();
RayTracingShaderProgram program;
device.CreateRayTracingShaderProgram(program, builder);

ShaderBindingTableCreateInfo tableInfo;
tableInfo.SetShaderGroupSet(program.GetShaderGroupSet())
         .SetTableCapacity(ShaderTableType::RayGeneration, 1, 0)
         .SetTableCapacity(ShaderTableType::Miss, 1, 0);
ShaderBindingTable table;
table.Create(tableInfo);
table.SetShaderTableBinding(ShaderTableType::RayGeneration, 0, "main")
     .SetShaderTableBinding(ShaderTableType::Miss, 0, "background");
table.Commit();
const auto raygenRegion = table.GetShaderTableRegion(ShaderTableType::RayGeneration);
const auto missRegion = table.GetShaderTableRegion(ShaderTableType::Miss);

ShaderResources resources;
resources.SetAccelerationStructure("scene", tlas);
resources.SetImage("outputImage", *outputImage.View(), VK_IMAGE_LAYOUT_GENERAL);
commands.BindRayTracingProgram(program);
commands.BindRayTracingShaderResource(resources);
commands.TraceRaysKHR(table, width, height);
~~~

Push constant ranges are stored in `PipelineLayout` and checked against the device
limit when creating a reflected layout. `PushConstantManager` and the combined
`RayTracingShaderProgram::Do()` / `PipelineInput` API have been removed. Use
`commands.PushConstants(program.GetLayout(), stages, offset, size, data)`
to enqueue a copy of push constant data.

Builder copies paths and group names. Group names are nonempty
and unique across all table types. All arguments are validated before registration;
failed additions retain no partial shaders or reserved names. Stage resolution happens
at `Create()`, using the same selection rules as graphics and compute. Shaders and
Vulkan groups preserve first-use order. Different group names keep separate Vulkan
groups and handles even when they share identical shader combinations. At least one
ray generation group is required when creating a pipeline. Multiple shaders of the
same stage, such as miss shaders, can be supplied through separate files.

~~~cpp
builder.AddTriangleHitShaderGroup("opaque", "closest.spv")
       .AddTriangleHitShaderGroup("alpha", "closest.spv", "any.spv")
       .AddTriangleHitShaderGroup("mask", std::nullopt, "any.spv")
       .AddTriangleHitShaderGroup("empty")
       .AddProceduralHitShaderGroup("volume", "closest.spv", "intersection.spv", "any.spv")
       .AddProceduralHitShaderGroup("volume_only", std::nullopt, "intersection.spv")
       .AddCallableShaderGroup("lighting", "callable.spv")
       .CustomizeMaxRecursionDepth(2)
       .CustomizePipelineCache(pipelineCache);
~~~

General group signatures are `(name, spirv)`.
Triangle parameters are `(name, closestSpirv, anySpirv)`; both shader arguments are
optional and default to `std::nullopt`. Procedural parameters are
`(name, closestSpirv, intersectionSpirv, anySpirv)`: closest must be supplied explicitly
as a path or `std::nullopt`, intersection is required, and any-hit defaults to `std::nullopt`.
Optional paths use `std::optional<std::string_view>`; explicitly empty paths are errors.
Vulkan triangle hit groups can
omit closest-hit, any-hit, or both; procedural groups always require intersection.

The program owns module wrappers and selected-entry Host reflection while native
modules belong to the Device cache. Builder retains recursion depth (default 1)
and pipeline cache (default `VK_NULL_HANDLE`) settings. Creation failures discard
temporary Program state and permit retry; successful Programs are released by scope
or an owning pointer, with recreation using a new Program owner.

~~~cpp
const auto& group = program.GetShaderGroupSet().GetGroupData("opaque");
// group.type is ShaderTableType::Hit; group.handle owns the aligned handle bytes.
ShaderBindingTableCreateInfo tableInfo;
tableInfo.SetShaderGroupSet(program.GetShaderGroupSet())
         .SetTableCapacity(ShaderTableType::RayGeneration, 2, 0)
         .SetTableCapacity(ShaderTableType::Miss, 1, 0)
         .SetTableCapacity(ShaderTableType::Hit, 2, sizeof(record));
ShaderBindingTable table;
table.Create(tableInfo);
table.SetShaderTableBinding(ShaderTableType::RayGeneration, 0, "main")
     .SetShaderTableBinding(ShaderTableType::RayGeneration, 1, "main")
     .SetShaderTableBinding(ShaderTableType::Miss, 0, "background")
     .SetShaderTableBinding(ShaderTableType::Hit, 0, "opaque", record);
table.SetShaderTableBinding(ShaderTableType::Hit, 0, "alpha", record);
table.SetShaderTableBinding(ShaderTableType::Hit, 1, "volume", bytes, byteCount);
table.SetShaderTableBinding(ShaderTableType::Hit, 1, "volume_only");
table.Commit();
const auto raygenRegion = table.GetShaderTableRegion(ShaderTableType::RayGeneration, 1);
~~~

GetGroupData is the only group-handle query and reports unknown names. Each GroupData
owns its handle bytes, padded to shaderGroupHandleAlignment. GroupSet copies own
independent storage; Reset clears only that copy. CreateInfo and the created SBT each
store their own GroupSet copy, so record construction remains valid after the source
GroupSet is reset or its pipeline is destroyed. GPU execution still requires the
corresponding live pipeline.

SetTableCapacity configures each region's record count and maximum extra payload size
independently. Create allocates a fixed-size buffer and Host mirror, accepts only
an empty target and publishes only after preparation succeeds. Duplicate creation
preserves the existing records and allocation; failure leaves an empty target that
can retry. Changing capacity requires a new SBT owner with a new CreateInfo, which
has no Reset method. SBT exposes IsValid and has no public Destroy; its noexcept
destructor releases the Buffer and Host metadata without waiting for GPU work.
Independent SBT instances support concurrent use, while conflicting operations on
one instance require caller exclusion. See [SBT ownership](resource_lifetimes.md#sbt-ownership).
SetShaderTableBinding takes the table type explicitly and rejects mismatched group
types, out-of-range bindings and oversized payloads. `binding` is the record position
within that table, so different tables can use the same binding. Payload overloads
accept no data, a typed const reference, or a byte pointer and length. A null byte
pointer is valid only for an empty payload. Payloads start shaderGroupHandleSize bytes
after the record's start;
record strides use shaderGroupHandleAlignment, with raygen additionally aligned to
shaderGroupBaseAlignment, and must fit maxShaderGroupStride. Replacing a record clears
its previous bytes and never resizes the buffer. Commit uploads the full Host mirror
through `Buffer::UploadToDeviceInline`. GetShaderTableRegion returns one raygen record selected
by its optional record offset; other types require zero offset and return the full
region, or a zero region when empty. Acceleration structure SBT record offsets retain
their meaning as offsets into the hit table; group names do not change them.

Use the typed commands and a trace command. Ray tracing submissions require an actual
compute-capable queue family. Payloads, hit attributes and shader record structures
are not reflected.

## Named resources

~~~cpp
void SetBuffer(std::string_view name, const Buffer& buffer,
    VkDeviceSize offset = 0, VkDeviceSize range = VK_WHOLE_SIZE, uint32_t arrayElement = 0);
void SetImage(std::string_view name, const ImageView& view,
    VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, uint32_t arrayElement = 0);
void SetCombinedImageSampler(std::string_view name, const ImageView& view, const Sampler& sampler,
    VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, uint32_t arrayElement = 0);
void SetSampler(std::string_view name, const Sampler& sampler, uint32_t arrayElement = 0);
void SetBufferView(std::string_view name, const BufferView& view, uint32_t arrayElement = 0);
void SetAccelerationStructure(std::string_view name, const TopLevelAccelStruct& acceleration,
    uint32_t arrayElement = 0);
void Clear();
~~~

Repeated settings and aliases resolving to one binding/array element use the last
value. Every typed resource binding call must provide all reflected bindings and fixed
array elements. Calls never fill gaps with resources from earlier calls. Unknown or
ambiguous names, type mismatches, missing elements, invalid storage
image layouts, buffer bounds and array bounds raise exceptions. Storage images
require GENERAL. Runtime descriptor arrays and dynamic buffer descriptors are
unsupported on this path.

Required CreateInfo and resource inputs use references. Setters borrow the referenced
resources; ownership and lifetime requirements are unchanged. Raw byte arrays,
pointer/count sequences, optional pNext chains and allocation callbacks retain their
pointer interfaces.

Resources can be rebound without rebinding a pipeline. After changing a program at
the same bind point,
explicitly bind the new program's resources before drawing or dispatching. Programs
without descriptors need no resource command. User-provided raw Command callbacks
remain responsible for legal draw/dispatch state.

Snapshots copy resource references and parameters, not GPU contents. Later edits to
ShaderResources do not affect queued commands. Keep programs and referenced resources
alive and stable until GPU completion. The caller manages image transitions, resource
barriers and synchronization between submissions or queues.

Each FrameSlot owns independent descriptor pools. Cache hits compare descriptor
contents as well as hashes. Changed snapshots receive separate sets, and pools reset
only after frame completion. Explicit/manual descriptor and pipeline paths remain.

## Reflection and validation

Descriptor layouts, sets, allocation caching and `ShaderResources` are declared in
`my_vulkan/resource/descriptor.h`. The named-resource and explicit-binding APIs
remain separate classes within this module.
`ShaderEntryReflection` and `ShaderReflector` are declared together in
`my_vulkan/pipeline/private/shader_reflect.h`; third-party reflection headers remain
confined to its implementation.

`PipelineLayout` holds the Vulkan pipeline layout, descriptor set layouts, push
constant ranges and resource lookup metadata. Programs obtain it through
`MyDevice::GetOrCreatePipelineLayout`, using their finalized layout description.
For reflection, use `info.SetReflection(reflection).Finalize()`; manual descriptions
also remain available. The wrapper owns its metadata and borrows the Device-cached
native handle. Clear it with assignment to `{}`; it has no public Create/Destroy.
See [pipeline layout ownership](resource_lifetimes.md#pipeline-layout-ownership)
for cache lifetime and external synchronization requirements.

Query a resource with `auto [set, binding] = program.GetLayout().GetSetBinding(name)`.
The result is a `std::pair<uint32_t, uint32_t>` returned by value. Unknown or
ambiguous names throw; manually created layouts have no resource names. Programs
do not forward name queries, and `PipelineLayout` does not expose its name map or
ambiguity set.

ShaderReflector retains descriptors, inputs, outputs and push constants. Inputs and
outputs are vectors of `ShaderEntryReflection::InterfaceVariable`, each holding a
name, location and `VkFormat`. Variables sharing a location remain separate records;
default graphics layout generation sorts by location and checks for duplicates.
`ShaderReflector::ReflectEntry(stage)` returns a const reference to cached data without
repeating reflection. References and entry-name pointers remain valid until the next
successful `Create()` or `Destroy()`; failed recreation preserves existing data.
Cross-stage descriptors merge by
set/binding, validate types/counts, retain aliases and report ambiguous names. Programs
reflect the unique entry of each requested stage. Duplicate stages are rejected when
loading a module; identical entry names in different stages remain supported.

CPU tests compile temporary GLSL and use scoped Vulkan call substitutes. Coverage
includes merging/errors, packed vertices, sparse MRT, optional depth, explicit layouts,
all resource setter types, arrays, snapshots, program switches, ordered commands,
cache collisions and frame recycle ordering. Ray tracing mocks capture actual Vulkan
stages/groups and cover shader deduplication, first-addition order, optional hit stages,
name/role validation, named handles, SBT payload/stride constraints, copies/Reset,
failed creation cleanup and rebuilding. Assembly fixtures cover duplicate-stage
rejection, non-main names, cross-stage identical names, all five graphics
addition methods, invalid stage combinations, shared module handles, remapped ray
tracing groups, selected-entry interfaces and exclusion of unused resources.

CTest runs the tracked shader binding suite in `learn_vulkan_tests` by default.
The separate `rhi_host_tests` executable is also available
with `-DLEARN_VULKAN_BUILD_DEVICE=OFF`. Set `-DBUILD_TESTING=OFF` to omit both
test executables.

~~~powershell
cmake --preset vcpkg -A x64
cmake --build out/build/vcpkg --config Debug --parallel 8
ctest --test-dir out/build/vcpkg -C Debug --output-on-failure --no-tests=error
~~~

GPU testing is opt-in and requires a Vulkan 1.3 graphics/compute queue,
synchronization2 and buffer device address support. Tests enable Khronos
validation when installed. They dispatch a compute shader with the entry point
`increment`, check buffer readback over five frames and two frame slots, and read
a pixel from an offscreen color/depth draw. No window or swapchain is required.
The ray tracing smoke test interleaves compute and ray generation over five
frames and two slots, checking shader record payloads, bindings and recycling.
It reports a skip when the ray tracing extensions or features are unavailable.
Configure with `-DLEARN_VULKAN_GPU_TESTS=ON` to register the additional
`learn_vulkan_gpu_tests` CTest run. For an existing build, run
`cmake -E env LEARN_VULKAN_GPU_TESTS=1 ctest --test-dir out/build/vcpkg -C Debug -R '^learn_vulkan_tests$' -V`.
